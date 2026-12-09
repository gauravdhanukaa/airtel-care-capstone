"""Build urgency-only and churn-risk-aware queues from Part D and E1 outputs."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TICKET_FILE = ROOT / "data" / "clean" / "tickets.csv"
EXTRACTION_FILE = OUTPUTS / "extraction_results.csv"
SCORE_FILE = OUTPUTS / "churn_scores.csv"
FEATURE_FILE = OUTPUTS / "subscriber_features.csv"
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def build_queues():
    extractions = pd.read_csv(EXTRACTION_FILE, keep_default_na=False)
    accepted = extractions.loc[extractions["status"] == "accepted"].copy()
    tickets = pd.read_csv(
        TICKET_FILE,
        dtype={"ticket_id": str, "subscriber_id": str},
    )[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv(
        SCORE_FILE,
        dtype={"subscriber_id": str},
    )
    merged = (
        accepted.merge(tickets, on="ticket_id", how="inner", validate="one_to_one")
        .merge(scores, on="subscriber_id", how="inner", validate="many_to_one")
    )

    records = merged.to_dict(orient="records")
    urgency_only = sorted(
        records,
        key=lambda row: (
            URGENCY_ORDER[row["urgency"]],
            row["created_at"],
            row["ticket_id"],
        ),
    )[:QUEUE_SIZE]
    risk_aware = sorted(
        records,
        key=lambda row: (
            URGENCY_ORDER[row["urgency"]],
            RISK_ORDER[row["risk_band"]],
            row["created_at"],
            row["ticket_id"],
        ),
    )[:QUEUE_SIZE]
    return merged, urgency_only, risk_aware


def distinct_subscriber_churn_rate(queue, churn_by_subscriber):
    subscriber_ids = {row["subscriber_id"] for row in queue}
    if not subscriber_ids:
        return 0.0, 0
    rate = sum(churn_by_subscriber[subscriber_id] for subscriber_id in subscriber_ids)
    return rate / len(subscriber_ids), len(subscriber_ids)


def write_outputs():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _, urgency_only, risk_aware = build_queues()
    feature_rows = pd.read_csv(
        FEATURE_FILE,
        dtype={"subscriber_id": str},
    )
    churn_by_subscriber = feature_rows.set_index("subscriber_id")["churned"].astype(int)
    base_churn_rate = float(churn_by_subscriber.mean())
    urgency_rate, urgency_distinct = distinct_subscriber_churn_rate(
        urgency_only, churn_by_subscriber
    )
    risk_rate, risk_distinct = distinct_subscriber_churn_rate(
        risk_aware, churn_by_subscriber
    )

    queue_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    pd.DataFrame(risk_aware, columns=queue_columns).to_csv(
        OUTPUTS / "priority_queue.csv", index=False
    )
    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_distinct,
        "urgency_only_churn_rate": round(urgency_rate, 4),
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": sum(
            row["risk_band"] == "Low" for row in urgency_only
        ),
    }
    with (OUTPUTS / "queue_evaluation.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(evaluation, file, indent=2)
        file.write("\n")

    return urgency_only, risk_aware, evaluation


if __name__ == "__main__":
    urgency_only, risk_aware, evaluation = write_outputs()
    print(
        f"Queues: {len(urgency_only)} urgency-only / {len(risk_aware)} risk-aware; "
        f"evaluation: {evaluation}"
    )
