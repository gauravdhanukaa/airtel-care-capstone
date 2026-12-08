"""Fetch and de-duplicate the ticket feed from the offline ticket API."""

import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch pages until an empty page is returned and return rows plus run stats."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    rows = []
    api_calls = 0
    pages_with_data = 0
    rate_limited = 0
    timeouts = 0
    simulated_wait_seconds = 0
    page = 1

    while True:
        consecutive_failures = 0
        backoff_seconds = 1

        while True:
            api_calls += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures > 5:
                    raise RuntimeError(
                        "Timeout failure limit exceeded after 5 consecutive failures "
                        "on page %d" % page
                    )
                sleep(backoff_seconds)
                simulated_wait_seconds += backoff_seconds
                backoff_seconds *= 2
                continue

            status = response.status_code
            if status in (400, 401):
                raise RuntimeError("Ticket API returned HTTP %d" % status)
            if status == 429:
                rate_limited += 1
                consecutive_failures += 1
                if consecutive_failures > 5:
                    raise RuntimeError(
                        "HTTP 429 failure limit exceeded after 5 consecutive failures "
                        "on page %d" % page
                    )
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = backoff_seconds
                    backoff_seconds *= 2
                sleep(wait_seconds)
                simulated_wait_seconds += wait_seconds
                continue
            if status != 200:
                raise RuntimeError("Ticket API returned HTTP %d" % status)

            page_rows = response.json()
            break

        if not page_rows:
            break

        pages_with_data += 1
        rows.extend(page_rows)
        page += 1

    seen = set()
    unique_rows = []
    duplicates_removed = 0
    for row in rows:
        ticket_id = row["ticket_id"]
        if ticket_id in seen:
            duplicates_removed += 1
            continue
        seen.add(ticket_id)
        unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }
    return unique_rows, stats


def record_auth_failure():
    """Make one unauthenticated request and report whether it was retried."""
    api = MockTicketAPI()
    try:
        response = api.get(page=1, per_page=50)
        if response.status_code in (400, 401):
            raise RuntimeError("Ticket API returned HTTP %d" % response.status_code)
    except RuntimeError as exc:
        status = int(str(exc).rsplit(" ", 1)[-1])
        return status, False
    return None, False


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    status, retried = record_auth_failure()
    stats["auth_failure_status"] = status
    stats["auth_failure_retried"] = retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
