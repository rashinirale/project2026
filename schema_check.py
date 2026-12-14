"""Part A Task 4: Schema validation for raw and cleaned subscriber records."""
from collections import Counter
import csv
import math
import os

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    """Parse an integer string without crashing on malformed text."""
    if isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def safe_float(val):
    """Parse a finite float string without crashing on malformed text."""
    if isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _is_missing(val):
    if val is None:
        return True
    return str(val).strip() in MISSING_TOKENS


def validate_record(record, schema):
    """Validate one record dict against `schema`, returning list of (field, rule) violations."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        if _is_missing(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type", "str")
        if expected_type == "int":
            val = safe_int(raw_val)
            if val is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            val = safe_float(raw_val)
            if val is None:
                violations.append((field, "type"))
                continue
        else:
            val = str(raw_val)

        if "min" in rules and val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def _validate_csv(path, schema):
    counts = Counter()
    rows_with_any = 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            errs = validate_record(row, schema)
            if errs:
                rows_with_any += 1
                for field, rule in errs:
                    counts[(field, rule)] += 1
    return counts, rows_with_any


def run_validation():
    """Validate raw and clean subscriber CSVs and write outputs/validation_report.csv."""
    os.makedirs("outputs", exist_ok=True)
    report_rows = []
    stages = [("raw", "data/raw_subscribers.csv")]
    if os.path.exists("data/clean/subscribers.csv"):
        stages.append(("clean", "data/clean/subscribers.csv"))

    for stage, path in stages:
        counts, rows_with_any = _validate_csv(path, SCHEMA)
        for (field, rule), n in sorted(counts.items()):
            report_rows.append({"stage": stage, "field": field, "rule": rule, "violations": n})
        report_rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})

    with open("outputs/validation_report.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(report_rows)
    return report_rows


if __name__ == "__main__":
    rows = run_validation()
    print(f"Wrote validation_report.csv ({len(rows)} rows).")
