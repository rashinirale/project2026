"""Part E5: Churn-risk-aware ticket priority queue and lift evaluation."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    extractions = pd.read_csv("outputs/extraction_results.csv")
    accepted = extractions[extractions["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    df = (
        accepted.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
        .merge(features, on="subscriber_id", how="inner")
    )
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["risk_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_q = (
        df.sort_values(["urgency_rank", "created_at", "ticket_id"], ascending=[True, True, True])
        .head(25)
        .reset_index(drop=True)
    )
    risk_q = (
        df.sort_values(["urgency_rank", "risk_rank", "created_at", "ticket_id"], ascending=[True, True, True, True])
        .head(25)
        .reset_index(drop=True)
    )

    risk_q[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    base_churn_rate = float(features["churned"].mean())
    urg_distinct = urgency_q.drop_duplicates("subscriber_id")
    risk_distinct = risk_q.drop_duplicates("subscriber_id")
    urg_churn_rate = float(urg_distinct["churned"].mean())
    risk_churn_rate = float(risk_distinct["churned"].mean())

    eval_out = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_distinct)),
        "urgency_only_churn_rate": round(urg_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_distinct)),
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(risk_churn_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_q["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)
    print(f"Queue evaluation: risk_aware_churn_rate={eval_out['risk_aware_churn_rate']}, lift={eval_out['risk_aware_lift']}x")


if __name__ == "__main__":
    main()
