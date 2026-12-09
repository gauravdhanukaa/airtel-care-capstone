"""Shared contract and prompt helpers for validated ticket extraction."""

import json
import math
import re


CONTRACT = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": "string or null"},
    "product": {"type": "string or null"},
    "issue_type": {
        "type": "string",
        "allowed_values": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed_values": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number or null"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    sections = [
        "Write only valid JSON following this contract.",
        "CONTRACT:\n" + json.dumps(CONTRACT, indent=2),
    ]
    if feedback:
        sections.append(feedback)
    sections.append("MESSAGE: " + clean_for_prompt(text))
    return "\n".join(sections)


def parse(raw):
    try:
        result = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("reply is not valid JSON") from error
    if not isinstance(result, dict):
        raise ValueError("reply must be a JSON object")
    return result


def check(result):
    if not isinstance(result, dict):
        return ["reply must be a JSON object"]

    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected_type = rule["type"]
        if expected_type == "string":
            valid_type = isinstance(value, str)
        elif expected_type == "string or null":
            valid_type = value is None or isinstance(value, str)
        elif expected_type == "boolean":
            valid_type = isinstance(value, bool)
        elif expected_type == "number or null":
            valid_type = (
                value is None
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                )
            )
        else:
            raise ValueError(f"Unsupported contract type: {expected_type}")

        if not valid_type:
            problems.append(f"wrong type for {key}: expected {expected_type}")
            continue

        if "allowed_values" in rule and value not in rule["allowed_values"]:
            problems.append(
                f"invalid value for {key}: expected one of "
                f"{', '.join(rule['allowed_values'])}"
            )
        if key == "reasoning" and isinstance(value, str):
            sentences = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", value.strip())
                if sentence
            ]
            if not value.strip() or len(sentences) != 1:
                problems.append("reasoning must be one sentence")

    return problems
