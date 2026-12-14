"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re

import pandas as pd

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """Evaluate input text in exact priority order and return the guard decision."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter allowing up to `max_calls` in (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [ts for ts in self.allowed_timestamps if ts > cutoff]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, r in tests.iterrows():
        got = guard(r["text"])
        guard_rows.append({
            "test_id": r["test_id"],
            "expected": r["expected"],
            "got": got,
            "pass": got == r["expected"],
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print(f"Guard checks passed: {sum(r['pass'] for r in guard_rows)}/{len(guard_rows)}")


if __name__ == "__main__":
    main()
