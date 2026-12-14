# SQL rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half.
"""Part B Task 6: Reconcile SQLite, pandas, and DuckDB results; benchmark q07 and q08."""
import os
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def _frames_match(df_sql, df_other, tol=0.01 + 1e-9):
    if list(df_sql.columns) != list(df_other.columns) or len(df_sql) != len(df_other):
        return False
    a = df_sql.reset_index(drop=True)
    b = df_other.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) or pd.api.types.is_numeric_dtype(b[col]):
            va = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isclose(va, vb, atol=tol, rtol=0, equal_nan=True)):
                return False
        else:
            if not a[col].astype(str).equals(b[col].astype(str)):
                return False
    return True


def _load_clean_frames():
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    subs["tenure_months"] = subs["tenure_months"].astype(int)
    subs["monthly_charges_inr"] = subs["monthly_charges_inr"].astype(float)
    subs["support_calls_30d"] = subs["support_calls_30d"].astype(int)
    subs["autopay_num"] = (subs["autopay"] == "Yes").astype(int)
    subs["churned"] = subs["churned"].astype(int)
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    return plans, subs, tickets, usage


def _pandas_q02(plans, subs):
    merged = subs.merge(plans, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churn_sum"] / out["subscribers"]).round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def _pandas_q03(plans, subs):
    counts = subs.groupby("plan_id", as_index=False).agg(subscribers=("subscriber_id", "count"))
    out = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def _pandas_q05(tickets):
    bill = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    rtr = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(bill) + len(rtr),
        "n_union": len(bill | rtr),
        "n_intersect": len(bill & rtr),
        "n_billing_only": len(bill - rtr),
    }])


def _pandas_q07(subs):
    s = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = s.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = s.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = s.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    return (
        s.loc[s["row_num"] <= 3, ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )


def _pandas_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    u["usage_oct_gb"] = u["data_gb"]
    u["usage_sep_gb"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["usage_3m_avg_gb"] = (
        u.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    oct_df = u.loc[u["month"] == "2026-10"].copy()
    oct_df["usage_change_pct"] = ((oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) * 100.0 / oct_df["usage_sep_gb"]).round(2)
    return (
        oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def _extract_named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def main():
    os.makedirs("outputs", exist_ok=True)
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    plans, subs, tickets, usage = _load_clean_frames()
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    queries = _extract_named_queries()

    try:
        # Unpaged q01 count
        unpaged_count = pd.read_sql_query(
            """
            SELECT subscriber_id, name, city, monthly_charges_inr
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            """,
            con,
        ).shape[0]
        with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
            f.write(f"{unpaged_count}\n")

        sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
        sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
        sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
        sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
        sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

        pd_q02 = _pandas_q02(plans, subs)
        pd_q03 = _pandas_q03(plans, subs)
        pd_q05 = _pandas_q05(tickets)

        t0 = time.perf_counter()
        pd_q07 = _pandas_q07(subs)
        t_pd_q07 = time.perf_counter() - t0

        t0 = time.perf_counter()
        pd_q08 = _pandas_q08(usage)
        t_pd_q08 = time.perf_counter() - t0

        subscribers = subs  # alias for DuckDB SQL compatibility
        monthly_usage = usage
        duck_q07_sql = queries["q07_top_per_city"]
        duck_q08_sql = queries["q08_usage_trend"]

        t0 = time.perf_counter()
        duck_q07 = duckdb.sql(duck_q07_sql).df()
        t_duck_q07 = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = duckdb.sql(duck_q08_sql).df()
        t_duck_q08 = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = pd.read_sql_query(queries["q07_top_per_city"], con)
        t_sql_q07 = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = pd.read_sql_query(queries["q08_usage_trend"], con)
        t_sql_q08 = time.perf_counter() - t0

        recon = [
            {"query": "q02", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": _frames_match(sql_q02, pd_q02)},
            {"query": "q03", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": _frames_match(sql_q03, pd_q03)},
            {"query": "q05", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pd_q05), "match": _frames_match(sql_q05, pd_q05)},
            {"query": "q07", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": _frames_match(sql_q07, pd_q07)},
            {"query": "q08", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": _frames_match(sql_q08, pd_q08)},
            {"query": "q07", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(duck_q07), "match": _frames_match(sql_q07, duck_q07)},
        ]
        pd.DataFrame(recon).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

        timings = [
            {"engine": "sqlite", "query": "q07", "seconds": round(t_sql_q07, 6)},
            {"engine": "sqlite", "query": "q08", "seconds": round(t_sql_q08, 6)},
            {"engine": "pandas", "query": "q07", "seconds": round(t_pd_q07, 6)},
            {"engine": "pandas", "query": "q08", "seconds": round(t_pd_q08, 6)},
            {"engine": "duckdb", "query": "q07", "seconds": round(t_duck_q07, 6)},
            {"engine": "duckdb", "query": "q08", "seconds": round(t_duck_q08, 6)},
        ]
        pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
        print("Reconciliation all match:", all(r["match"] for r in recon))
    finally:
        con.close()


if __name__ == "__main__":
    main()
