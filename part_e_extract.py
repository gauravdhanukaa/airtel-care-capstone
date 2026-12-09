"""Extract validated ticket fields using the offline mock language model."""

import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TICKET_FILE = ROOT / "data" / "clean" / "tickets.csv"
MAX_ATTEMPT_OPTIONS = (1, 2, 3)


def extract(ticket_id, text, max_attempts):
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    feedback = ""
    prompt_chars = 0
    failure_reason = ""
    failure_detail = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            failure_reason = "parse"
            failure_detail = str(error)
        else:
            problems = check(result)
            if not problems:
                return {
                    "ticket_id": ticket_id,
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "result": result,
                    "prompt_chars": prompt_chars,
                }
            failure_reason = "validation"
            failure_detail = "; ".join(problems)

        feedback = (
            "Your previous response was invalid: "
            f"{failure_reason} failure: {failure_detail}"
        )

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


def load_sample():
    tickets = pd.read_csv(TICKET_FILE, dtype={"ticket_id": str})
    return (
        tickets.sort_values("ticket_id", kind="stable")
        .head(300)
        .copy()
    )


def write_outputs():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    sample = load_sample()
    tradeoff_rows = []
    results_by_attempt_count = {}

    for max_attempts in MAX_ATTEMPT_OPTIONS:
        results = [
            extract(row.ticket_id, row.text, max_attempts)
            for row in sample.itertuples(index=False)
        ]
        results_by_attempt_count[max_attempts] = results
        accepted = sum(result["status"] == "accepted" for result in results)
        calls = sum(result["attempts"] for result in results)
        tradeoff_rows.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted,
                "rejected": len(results) - accepted,
                "mean_attempts": round(calls / len(sample), 4),
                "prompt_chars": sum(result["prompt_chars"] for result in results),
            }
        )

    pd.DataFrame(
        tradeoff_rows,
        columns=[
            "max_attempts",
            "accepted",
            "rejected",
            "mean_attempts",
            "prompt_chars",
        ],
    ).to_csv(OUTPUTS / "extraction_tradeoff.csv", index=False)

    results = results_by_attempt_count[2]
    extracted_rows = []
    for result in results:
        fields = result["result"] or {}
        extracted_rows.append(
            {
                "ticket_id": result["ticket_id"],
                "status": result["status"],
                "attempts": result["attempts"],
                "failure_reason": result["failure_reason"],
                "issue_type": fields.get("issue_type", ""),
                "urgency": fields.get("urgency", ""),
            }
        )
    pd.DataFrame(
        extracted_rows,
        columns=[
            "ticket_id",
            "status",
            "attempts",
            "failure_reason",
            "issue_type",
            "urgency",
        ],
    ).to_csv(OUTPUTS / "extraction_results.csv", index=False)

    before = sum(len(text) for text in sample["text"])
    after = sum(len(clean_for_prompt(text)) for text in sample["text"])
    with (OUTPUTS / "prompt_cleaning.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "chars_before": before,
                "chars_after": after,
                "reduction_pct": round((before - after) / before * 100, 2),
            },
            file,
            indent=2,
        )
        file.write("\n")

    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    categories = sample.set_index("ticket_id")["category"].to_dict()
    accepted_results = [
        result
        for result in results
        if result["status"] == "accepted"
    ]
    matching = sum(
        result["result"]["issue_type"]
        == category_map.get(categories[result["ticket_id"]])
        for result in accepted_results
    )
    with (OUTPUTS / "extraction_quality.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "accepted": len(accepted_results),
                "issue_type_agreement": (
                    matching / len(accepted_results) if accepted_results else 0.0
                ),
            },
            file,
            indent=2,
        )
        file.write("\n")

    return tradeoff_rows


if __name__ == "__main__":
    for row in write_outputs():
        print(row)
