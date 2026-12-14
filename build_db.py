"""Part B Tasks 1 & 2: Build data/care.db, load clean data, and prove relational constraints."""
import csv
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"


def get_connection(db_path=DB_PATH):
    """Open SQLite connection with foreign_keys enforced."""
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_database(db_path=DB_PATH):
    """Create schema from schema.sql, populate tables, and write outputs/db_counts.csv."""
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    with open("schema.sql", encoding="utf-8") as f:
        schema_sql = f.read()

    con = get_connection(db_path)
    try:
        con.executescript(schema_sql)
        con.execute("PRAGMA foreign_keys = ON")

        plans = pd.read_csv("data/plans.csv")
        plans.to_sql("plans", con, if_exists="append", index=False)

        agents = pd.read_csv("data/agents.csv")
        agents.to_sql("agents", con, if_exists="append", index=False)

        subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
        subs_rows = []
        for _, r in subs.iterrows():
            subs_rows.append((
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                int(r["support_calls_30d"]),
                1 if r["autopay"] == "Yes" else 0,
                r["signup_date"] if r["signup_date"] != "" else None,
                r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
                int(r["retention_offer_declined"]),
                int(r["churned"]),
            ))
        con.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            subs_rows,
        )

        tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
        ticket_rows = []
        for _, r in tickets.iterrows():
            ticket_rows.append((
                r["ticket_id"],
                r["subscriber_id"],
                r["created_at"],
                r["category"],
                r["channel"],
                r["priority"],
                r["city"],
                r["agent_id"],
                float(r["resolution_hours"]) if r["resolution_hours"] != "" else None,
                r["text"],
            ))
        con.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ticket_rows,
        )

        usage = pd.read_csv("data/clean/monthly_usage.csv")
        usage.to_sql("monthly_usage", con, if_exists="append", index=False)
        con.commit()

        tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
        counts = []
        for t in tables:
            n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            counts.append({"table": t, "rows": n})
        pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
        return counts
    finally:
        con.close()


def run_constraint_tests(db_path=DB_PATH):
    """Attempt five illegal inserts plus one defaults verification, rolling back every test."""
    con = get_connection(db_path)
    results = []
    try:
        existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]

        def _try_insert(name, sql, params):
            con.execute("SAVEPOINT test_sp")
            try:
                con.execute(sql, params)
                results.append({"test": name, "raised": False, "message": "NO_ERROR"})
            except sqlite3.IntegrityError as exc:
                results.append({"test": name, "raised": True, "message": str(exc)})
            finally:
                con.execute("ROLLBACK TO test_sp")
                con.execute("RELEASE test_sp")

        base_sub_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        _try_insert(
            "fk_unknown_plan",
            base_sub_sql,
            ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 499.0, 0, 1, "2025-01-01", None, 0, 0),
        )
        _try_insert(
            "pk_duplicate",
            base_sub_sql,
            ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0),
        )
        _try_insert(
            "unique_phone",
            base_sub_sql,
            ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0),
        )
        _try_insert(
            "not_null_name",
            base_sub_sql,
            ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 1, "2025-01-01", None, 0, 0),
        )
        _try_insert(
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("T9999", "S9999", "2026-09-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "Test ticket"),
        )

        # Sixth row: verify DEFAULT values for country and support_calls_30d
        con.execute("SAVEPOINT defaults_sp")
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S9994", "Default Check", "9000000004", "Delhi", "P01", "month-to-month", 6, 299.0, 0, "2025-01-01", None, 0, 0),
        )
        country_val, calls_val = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
        ).fetchone()
        con.execute("ROLLBACK TO defaults_sp")
        con.execute("RELEASE defaults_sp")
        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={country_val};support_calls_30d={calls_val}",
        })

        with open("outputs/constraint_tests.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
            writer.writeheader()
            writer.writerows(results)
        return results
    finally:
        con.close()


if __name__ == "__main__":
    counts = load_database()
    tests = run_constraint_tests()
    print("Loaded tables:", counts)
    print("Constraint checks:", len(tests))
