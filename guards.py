"""Offline request guards and a sliding-window rate limiter."""

import re
from collections import deque
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
GUARD_FILE = ROOT / "data" / "guard_tests.csv"
BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_CHARACTER = re.compile(r"(.)\1{7,}", flags=re.DOTALL)


def guard(text):
    if text is None or not str(text).strip():
        return "empty"
    text = str(text)
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_CHARACTER.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        while self.allowed_timestamps and self.allowed_timestamps[0] <= cutoff:
            self.allowed_timestamps.popleft()
        if len(self.allowed_timestamps) >= self.max_calls:
            return False
        self.allowed_timestamps.append(timestamp)
        return True


def write_outputs():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    guard_tests = pd.read_csv(GUARD_FILE, keep_default_na=False)
    guard_rows = []
    for row in guard_tests.itertuples(index=False):
        got = guard(row.text)
        guard_rows.append(
            {
                "test_id": row.test_id,
                "expected": row.expected,
                "got": got,
                "pass": got == row.expected,
            }
        )
    pd.DataFrame(
        guard_rows,
        columns=["test_id", "expected", "got", "pass"],
    ).to_csv(OUTPUTS / "guard_results.csv", index=False)

    timestamps = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70)
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate_rows = [
        {
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        }
        for index, timestamp in enumerate(timestamps)
    ]
    pd.DataFrame(
        rate_rows,
        columns=["index", "timestamp", "allowed"],
    ).to_csv(OUTPUTS / "rate_limit_results.csv", index=False)
    return guard_rows, rate_rows


if __name__ == "__main__":
    guard_rows, rate_rows = write_outputs()
    print(
        f"Guard tests passed: {sum(row['pass'] for row in guard_rows)}/"
        f"{len(guard_rows)}; rate-limit rows: {len(rate_rows)}"
    )
