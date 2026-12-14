"""Part E1 Tasks 3-4: Validated ticket extraction with feedback retries and quality audit."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts=2):
    """Extract structured ticket fields with up to `max_attempts` retries on invalid replies."""
    feedback = ""
    total_prompt_chars = 0
    last_failure_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: JSON parse error ({exc})."
            continue

        problems = check(parsed)
        if problems:
            last_failure_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    tradeoff_rows = []
    results_2 = None
    for max_att in (1, 2, 3):
        records = [
            extract(tid, txt, max_attempts=max_att)
            for tid, txt in zip(tickets["ticket_id"], cleaned_texts)
        ]
        accepted = sum(1 for r in records if r["status"] == "accepted")
        rejected = len(records) - accepted
        mean_att = round(sum(r["attempts"] for r in records) / len(records), 4)
        p_chars = sum(r["prompt_chars"] for r in records)
        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_att,
            "prompt_chars": p_chars,
        })
        if max_att == 2:
            results_2 = records

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res_df = pd.DataFrame([
        {k: r[k] for k in ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]}
        for r in results_2
    ])
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    merged = res_df.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc_df = merged[merged["status"] == "accepted"].copy()
    expected_issue = acc_df["category"].map(CATEGORY_TO_ISSUE)
    agreement = float((acc_df["issue_type"] == expected_issue).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(acc_df)), "issue_type_agreement": round(agreement, 4)}, f, indent=2)

    print(f"Extraction complete: max_attempts=2 accepted {len(acc_df)}/{len(res_df)}, agreement={agreement:.4f}")


if __name__ == "__main__":
    main()
