"""Part C Tasks 1-4: Descriptive stats, outliers, sampling, CLT, hypothesis tests, CIs, error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets():
    df = pd.read_csv("data/clean/tickets.csv")
    closed = df[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed


def compute_descriptives_and_outliers(closed):
    vals = closed["resolution_hours"]
    n = len(vals)
    mean_v = float(vals.mean())
    median_v = float(vals.median())
    std_s = float(vals.std(ddof=1))
    std_p = float(vals.std(ddof=0))
    skew_v = float(vals.skew())
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": float(n)},
        {"metric": "mean", "value": round(mean_v, 4)},
        {"metric": "median", "value": round(median_v, 4)},
        {"metric": "std_sample", "value": round(std_s, 4)},
        {"metric": "std_population", "value": round(std_p, 4)},
        {"metric": "skew", "value": round(skew_v, 4)},
        {"metric": "q1", "value": round(q1, 4)},
        {"metric": "q3", "value": round(q3, 4)},
    ]
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals.to_numpy() - mean_v) / std_p)
    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int((vals > q3 + 1.0 * iqr).sum())},
        {"method": "iqr", "parameter": 1.5, "count": int((vals > q3 + 1.5 * iqr).sum())},
        {"method": "iqr", "parameter": 3.0, "count": int((vals > q3 + 3.0 * iqr).sum())},
        {"method": "z_score", "parameter": 3.0, "count": int((z_scores > 3.0).sum())},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)
    return mean_v, std_p, skew_v


def compute_sampling_and_clt(closed, pop_mean, pop_std, pop_skew):
    pop_city_shares = closed["city"].value_counts(normalize=True)

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, sample_df in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(pop_city_shares.index, fill_value=0.0)
        tvd = float(0.5 * np.abs(s_shares - pop_city_shares).sum())
        mean_err = float(abs(sample_df["resolution_hours"].mean() - pop_mean))
        sampling_rows.append({
            "method": name,
            "n": len(sample_df),
            "mean_error": round(mean_err, 6),
            "city_tvd": round(tvd, 6),
        })
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(sample_means.std(ddof=1))
    theo_se = float(pop_std / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(pop_skew, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)


def run_hypothesis_tests(closed):
    vals = closed["resolution_hours"].to_numpy()
    n = len(vals)

    # T1: one-sample t-test vs 24h
    t1_stat = float((vals.mean() - 24.0) / (vals.std(ddof=1) / np.sqrt(n)))
    t1_df = n - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df=t1_df))

    # T2: weekday vs weekend (Welch SE with n1 + n2 - 2 df per specification)
    dt = pd.to_datetime(closed["created_at"])
    is_weekend = dt.dt.day_of_week >= 5
    wd = closed.loc[~is_weekend, "resolution_hours"].to_numpy()
    we = closed.loc[is_weekend, "resolution_hours"].to_numpy()
    n1, n2 = len(wd), len(we)
    t2_stat = float((wd.mean() - we.mean()) / np.sqrt(wd.var(ddof=1) / n1 + we.var(ddof=1) / n2))
    t2_df = n1 + n2 - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df=t2_df))

    # T3: paired t-test on 30 agents (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n_ag = len(diffs)
    t3_stat = float(diffs.mean() / (diffs.std(ddof=1) / np.sqrt(n_ag)))
    t3_df = n_ag - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df=t3_df))

    # T4: one-way ANOVA across 4 metro cities
    metro_df = closed[closed["city"].isin(METROS)].copy()
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f_stat, f_p = stats.f_oneway(*groups)

    # T5: chi-square test of independence (4 metro cities vs channel)
    ctab = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, chi2_p, chi2_df, _ = stats.chi2_contingency(ctab)

    rows = [
        ("T1", "One-sample t-test: mean resolution hours vs 24h", round(t1_stat, 4), t1_df, t1_p),
        ("T2", "Two-sample t-test: weekday vs weekend resolution hours", round(t2_stat, 4), t2_df, t2_p),
        ("T3", "Paired t-test: agent hours_before minus hours_after", round(t3_stat, 4), t3_df, t3_p),
        ("T4", "One-way ANOVA: resolution hours across 4 metro cities", round(float(f_stat), 4), len(METROS) - 1, float(f_p)),
        ("T5", "Chi-square test: metro city vs support channel", round(float(chi2_stat), 4), int(chi2_df), float(chi2_p)),
    ]
    out = [
        {
            "test_id": tid,
            "description": desc,
            "statistic": stat,
            "df": df_val,
            "p_value": p_val,
            "decision": "reject_H0" if p_val < 0.05 else "fail_to_reject_H0",
        }
        for tid, desc, stat, df_val, p_val in rows
    ]
    pd.DataFrame(out).to_csv("outputs/hypothesis_tests.csv", index=False)


def compute_intervals_and_error_rates(closed):
    ci_rows = []
    for city in METROS:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        n = len(vals)
        m = float(vals.mean())
        se = float(vals.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_rows.append({
            "city": city,
            "n": n,
            "mean": round(m, 4),
            "ci_low": round(m - t_crit * se, 4),
            "ci_high": round(m + t_crit * se, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    base_vals = closed["resolution_hours"].to_numpy()
    base_mean = base_vals.mean()
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []
    for true_mean, sample_size in scenarios:
        shifted = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            t_stat = abs(sample.mean() - 24.0) / (sample.std(ddof=1) / np.sqrt(sample_size))
            if t_stat > t_crit:
                rejections += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    pop_mean, pop_std, pop_skew = compute_descriptives_and_outliers(closed)
    compute_sampling_and_clt(closed, pop_mean, pop_std, pop_skew)
    run_hypothesis_tests(closed)
    compute_intervals_and_error_rates(closed)
    print(f"Completed Part C statistics on {len(closed)} closed tickets.")


if __name__ == "__main__":
    main()
