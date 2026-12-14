"""Part A Tasks 3, 14, 15: Audit raw subscribers, clean all three datasets, and evaluate imputation."""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import run_validation

MISSING_TOKENS = {"", "NA", "null", "None"}


def _is_missing_series(s):
    return s.astype(str).str.strip().isin(MISSING_TOKENS)


def audit_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    """Audit raw subscriber export without modifying values and write outputs/audit_report.csv."""
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv(plans_path, dtype=str, keep_default_na=False)["plan_id"])

    exact_dups = int(df.duplicated(keep="first").sum())
    df_no_exact = df.drop_duplicates(keep="first")
    key_dups_after_exact = int(df_no_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    miss_tenure = _is_missing_series(df["tenure_months"])
    miss_charges = _is_missing_series(df["monthly_charges_inr"])
    miss_calls = _is_missing_series(df["support_calls_30d"])
    miss_plan = _is_missing_series(df["plan_id"])

    tenure_num = pd.to_numeric(df["tenure_months"].where(~miss_tenure), errors="coerce")
    charges_num = pd.to_numeric(df["monthly_charges_inr"].where(~miss_charges), errors="coerce")
    total_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    tenure_oor = int(((tenure_num < 1) | (tenure_num > 72)).fillna(False).sum())
    charges_nonpos = int((charges_num <= 0).fillna(False).sum())

    valid_for_billing = (
        tenure_num.notna()
        & (tenure_num >= 1)
        & (tenure_num <= 72)
        & charges_num.notna()
        & (charges_num > 0)
        & total_num.notna()
    )
    billing_mismatch = int(
        (valid_for_billing & (np.abs(total_num - tenure_num * charges_num) > 1e-6)).sum()
    )

    unparseable_signup = int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum())
    unknown_plan = int((~miss_plan & ~df["plan_id"].isin(valid_plans)).sum())

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(miss_tenure.sum())),
        ("missing_monthly_charges_inr", int(miss_charges.sum())),
        ("missing_support_calls_30d", int(miss_calls.sum())),
        ("missing_plan_id", int(miss_plan.sum())),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        ("tenure_out_of_range", tenure_oor),
        ("monthly_charges_not_positive", charges_nonpos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_signup),
        ("unknown_plan_id", unknown_plan),
    ]
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)
    return dict(checks)


def _collapse_spaces(series):
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def _normalize_contract(val):
    s = str(val).lower().replace(" ", "-")
    if s == "mnth-to-month":
        return "month-to-month"
    return s


def _clean_subscribers_df(raw_df, valid_plans):
    """Apply cleaning rules i-x deterministically on a copy of raw_df."""
    df = raw_df.copy()
    log_counts = {}
    rejected_rows = []

    # i. Trim and collapse repeated inner spaces
    for col in df.columns:
        df[col] = _collapse_spaces(df[col])

    # ii. Convert placeholder strings to NaN except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # iii. Standardize text fields
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].astype(str).str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].apply(_normalize_contract)
    df["city"] = df["city"].str.title()

    # iv. Deduplicate exact rows, then keep latest last_updated (tie-breaker: later row in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    log_counts["exact_duplicates_dropped"] = before_exact - len(df)

    df["_orig_order"] = np.arange(len(df))
    before_key = len(df)
    df = (
        df.sort_values(["subscriber_id", "last_updated", "_orig_order"], ascending=[True, True, True])
        .drop_duplicates(subset=["subscriber_id"], keep="last")
        .sort_values("_orig_order")
        .drop(columns=["_orig_order"])
        .copy()
    )
    log_counts["stale_key_duplicates_dropped"] = before_key - len(df)

    # v. Reject missing or unknown plan_id
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(valid_plans))
    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected_rows.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected_rows.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})

    reject_mask = missing_plan_mask | unknown_plan_mask
    log_counts["rejected_subscribers"] = int(reject_mask.sum())
    df = df.loc[~reject_mask].copy()

    # vi. Convert numeric columns and mask impossible tenure/charges
    for col in ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # vii. Impute tenure, support_calls, and plan-median monthly_charges
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    log_counts["imputed_tenure_months"] = int(df["tenure_months_imputed"].sum())
    log_counts["imputed_monthly_charges_inr"] = int(df["monthly_charges_inr_imputed"].sum())
    log_counts["imputed_support_calls_30d"] = int(df["support_calls_30d_imputed"].sum())

    # viii. Parse signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")
    log_counts["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())

    # ix. Evaluate billing mismatch only when neither tenure nor charges were imputed
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = neither_imputed & (
        np.abs(df["total_billed_inr"] - df["tenure_months"] * df["monthly_charges_inr"]) > 1e-6
    )
    log_counts["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())

    # x. Cast integer columns, sort by subscriber_id, select exact 19 columns
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].round().astype(int)

    out_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
        "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
        "billing_mismatch", "signup_date_invalid",
    ]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[out_cols]
    return df, rejected_rows, log_counts


def run_clean_pipeline():
    """Execute full cleaning across subscribers, tickets, and monthly_usage twice to verify SHA-256."""
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)["plan_id"])
    raw_usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    def _single_run():
        clean_subs, rejected_rows, log_counts = _clean_subscribers_df(raw_df, valid_plans)
        clean_subs.to_csv("data/clean/subscribers.csv", index=False)
        sha = hashlib.sha256(open("data/clean/subscribers.csv", "rb").read()).hexdigest()

        valid_subs = set(clean_subs["subscriber_id"])

        tickets_raw, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
        t_df = pd.DataFrame(tickets_raw)
        orphan_t_mask = ~t_df["subscriber_id"].isin(valid_subs)
        for tid in t_df.loc[orphan_t_mask, "ticket_id"]:
            rejected_rows.append({"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"})
        clean_tickets = t_df.loc[~orphan_t_mask].copy()
        clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
        clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)
        ticket_cols = [
            "ticket_id", "subscriber_id", "created_at", "category", "channel",
            "priority", "city", "agent_id", "resolution_hours", "text",
        ]
        clean_tickets[ticket_cols].to_csv("data/clean/tickets.csv", index=False)

        orphan_u_mask = ~raw_usage["subscriber_id"].isin(valid_subs)
        for _, r in raw_usage.loc[orphan_u_mask].iterrows():
            rejected_rows.append({
                "entity": "monthly_usage",
                "record_id": f"{r['subscriber_id']}|{r['month']}",
                "reason": "orphan_subscriber",
            })
        clean_usage = raw_usage.loc[~orphan_u_mask].copy()
        clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

        log_counts["subscribers_out"] = len(clean_subs)
        log_counts["tickets_out"] = len(clean_tickets)
        log_counts["usage_rows_out"] = len(clean_usage)
        log_counts["rejected_tickets"] = int(orphan_t_mask.sum())
        log_counts["rejected_usage_rows"] = int(orphan_u_mask.sum())
        return clean_subs, rejected_rows, log_counts, sha

    _, _, _, sha1 = _single_run()
    clean_subs, rejected_rows, log_counts, sha2 = _single_run()

    log_counts["sha256_run1"] = sha1
    log_counts["sha256_run2"] = sha2
    assert sha1 == sha2, "Cleaning pipeline is not repeatable!"

    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )
    ordered_log = {
        "exact_duplicates_dropped": log_counts["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": log_counts["stale_key_duplicates_dropped"],
        "rejected_subscribers": log_counts["rejected_subscribers"],
        "imputed_tenure_months": log_counts["imputed_tenure_months"],
        "imputed_monthly_charges_inr": log_counts["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": log_counts["imputed_support_calls_30d"],
        "billing_mismatch_flagged": log_counts["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": log_counts["signup_date_invalid_flagged"],
        "subscribers_out": log_counts["subscribers_out"],
        "tickets_out": log_counts["tickets_out"],
        "usage_rows_out": log_counts["usage_rows_out"],
        "rejected_tickets": log_counts["rejected_tickets"],
        "rejected_usage_rows": log_counts["rejected_usage_rows"],
        "sha256_run1": log_counts["sha256_run1"],
        "sha256_run2": log_counts["sha256_run2"],
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(ordered_log, f, indent=2)
    return clean_subs, ordered_log


def measure_imputation_cost(clean_subs):
    """Compare MAE of global_mean, global_median, and plan_median on 200 masked subscribers."""
    eligible = clean_subs.loc[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    masked_idx = set(rng.sample(range(n), 200))

    train = eligible.loc[~eligible.index.isin(masked_idx)]
    test = eligible.loc[eligible.index.isin(masked_idx)]
    actual = test["monthly_charges_inr"]

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median()
    p_pred = test["plan_id"].map(p_medians)

    results = [
        {"strategy": "global_mean", "mae_inr": round(float(np.abs(actual - g_mean).mean()), 4)},
        {"strategy": "global_median", "mae_inr": round(float(np.abs(actual - g_median).mean()), 4)},
        {"strategy": "plan_median", "mae_inr": round(float(np.abs(actual - p_pred).mean()), 4)},
    ]
    pd.DataFrame(results).to_csv("outputs/imputation_experiment.csv", index=False)
    return results


if __name__ == "__main__":
    audit_subscribers()
    clean_subs, log = run_clean_pipeline()
    measure_imputation_cost(clean_subs)
    run_validation()
    print(f"Cleaned {log['subscribers_out']} subscribers, {log['tickets_out']} tickets, {log['usage_rows_out']} usage rows.")
