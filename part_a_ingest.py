"""Part A Task 2: Ingest tickets from the paginated, rate-limited MockTicketAPI."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def _get_page_with_retries(api, page, per_page, headers, sleep, stats):
    """Fetch a single page with exponential backoff on 429 and Timeout; fail fast on 400/401."""
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after {consecutive_failures} consecutive timeouts")
            wait_s = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait_s
            sleep(wait_s)
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"API request failed with HTTP {resp.status_code}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after {consecutive_failures} consecutive 429 responses")
            retry_after = resp.headers.get("Retry-After")
            try:
                wait_s = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
            except (TypeError, ValueError):
                wait_s = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait_s
            sleep(wait_s)
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP status {resp.status_code}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all ticket pages from `api`, handling retries and deduplicating by ticket_id."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    raw_rows = []
    page = 1
    while True:
        payload = _get_page_with_retries(api, page, per_page, headers, sleep, stats)
        if not payload:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(payload)
        page += 1

    seen_ids = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Probe unauthorized behavior once through the exact same request handler without retrying.
    auth_api = MockTicketAPI()
    auth_stats = {
        "api_calls": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    auth_status = None
    try:
        _get_page_with_retries(auth_api, page=1, per_page=50, headers={}, sleep=lambda s: None, stats=auth_stats)
    except RuntimeError as exc:
        if "401" in str(exc):
            auth_status = 401
        else:
            raise

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_api.calls > 1,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Ingested {report['unique_tickets']} unique tickets ({report['api_calls']} calls).")


if __name__ == "__main__":
    main()
