"""Audit and clean the subscriber, ticket and usage exports for Part A."""

import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record


MISSING = {"", "NA", "null", "None"}
SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def normalized_text(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def missing_value(value):
    if value is None:
        return True
    return normalized_text(value) in MISSING


def clean_subscribers():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    plan_ids = set(plans["plan_id"].astype(str).str.strip())

    df = raw.copy()
    for column in df.columns:
        df[column] = df[column].map(normalized_text)

    audit = pd.DataFrame(
        [
            ("rows", len(df)),
            ("exact_duplicate_rows", int(raw.duplicated().sum())),
            ("key_duplicate_rows_after_exact", int(raw.drop_duplicates().duplicated("subscriber_id").sum())),
            ("missing_tenure_months", int(df["tenure_months"].map(missing_value).sum())),
            ("missing_monthly_charges_inr", int(df["monthly_charges_inr"].map(missing_value).sum())),
            ("missing_support_calls_30d", int(df["support_calls_30d"].map(missing_value).sum())),
            ("missing_plan_id", int(df["plan_id"].map(missing_value).sum())),
            ("contract_distinct_raw", int(raw["contract"].nunique(dropna=False))),
            ("city_distinct_raw", int(raw["city"].nunique(dropna=False))),
            (
                "tenure_out_of_range",
                int(df["tenure_months"].map(
                    lambda x: False if missing_value(x) or not re.fullmatch(r"-?\d+", x)
                    else not (1 <= int(x) <= 72)
                ).sum()),
            ),
            (
                "monthly_charges_not_positive",
                int(df["monthly_charges_inr"].map(
                    lambda x: (
                        False if missing_value(x)
                        else (lambda n: n is not None and n <= 0)(
                            (lambda y: float(y) if y not in MISSING else None)(
                                re.sub(r"\s+", "", x)
                            )
                        )
                    )
                ).sum()),
            ),
            (
                "billing_total_mismatch",
                int(df.apply(billing_audit_mismatch, axis=1, plan_ids=plan_ids).sum()),
            ),
            (
                "unparseable_signup_date",
                int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum()),
            ),
            (
                "unknown_plan_id",
                int(df["plan_id"].map(
                    lambda x: bool(normalized_text(x) not in MISSING and normalized_text(x) not in plan_ids)
                ).sum()),
            ),
        ],
        columns=["check", "value"],
    )
    audit.to_csv("outputs/audit_report.csv", index=False)

    raw_issues = count_validation_issues(raw.to_dict("records"), "raw")

    for column in df.columns:
        if column != "cancellation_reason":
            df[column] = df[column].map(lambda x: "" if missing_value(x) else x)

    df["name"] = df["name"].map(lambda x: normalized_text(x).title())
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:])
    df["contract"] = df["contract"].map(normalize_contract)
    df["city"] = df["city"].map(lambda x: normalized_text(x).title())

    df = df.drop_duplicates()
    exact_dropped = int(len(raw) - len(df))
    df["_source_position"] = range(len(df))
    stale_count = int(df.duplicated("subscriber_id", keep="first").sum())
    df = (
        df.sort_values(["subscriber_id", "last_updated", "_source_position"], ascending=[True, True, True])
          .drop_duplicates("subscriber_id", keep="last")
          .drop(columns="_source_position")
    )

    rejected_subscribers = []
    keep_mask = []
    for _, row in df.iterrows():
        plan_id = row["plan_id"]
        if missing_value(plan_id):
            rejected_subscribers.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
            keep_mask.append(False)
        elif plan_id not in plan_ids:
            rejected_subscribers.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df.loc[keep_mask].copy()

    df["tenure_months_imputed"] = df["tenure_months"].map(missing_value)
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].map(missing_value)
    df["support_calls_30d_imputed"] = df["support_calls_30d"].map(missing_value)

    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        numeric = pd.to_numeric(df[column], errors="coerce")
        df[column] = numeric

    df.loc[(df["tenure_months"].notna()) & ~df["tenure_months"].between(1, 72), "tenure_months"] = pd.NA
    df.loc[df["tenure_months_imputed"], "tenure_months"] = pd.NA
    df.loc[df["tenure_months"].isna(), "tenure_months_imputed"] = True
    df.loc[(df["monthly_charges_inr"].notna()) & (df["monthly_charges_inr"] <= 0), "monthly_charges_inr"] = pd.NA
    df.loc[df["monthly_charges_inr_imputed"], "monthly_charges_inr"] = pd.NA
    df.loc[df["monthly_charges_inr"].isna(), "monthly_charges_inr_imputed"] = True
    df.loc[df["support_calls_30d_imputed"], "support_calls_30d"] = pd.NA

    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    plan_medians = df.dropna(subset=["monthly_charges_inr"]).groupby("plan_id")["monthly_charges_inr"].median()
    df["monthly_charges_inr"] = df.apply(
        lambda row: plan_medians[row["plan_id"]] if pd.isna(row["monthly_charges_inr"]) else row["monthly_charges_inr"],
        axis=1,
    )

    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    neither_imputed = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = neither_imputed & total.ne(expected)

    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)
    df["tenure_months_imputed"] = df["tenure_months_imputed"].astype(bool)
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr_imputed"].astype(bool)
    df["support_calls_30d_imputed"] = df["support_calls_30d_imputed"].astype(bool)
    df["billing_mismatch"] = df["billing_mismatch"].astype(bool)
    df["signup_date_invalid"] = df["signup_date_invalid"].astype(bool)

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df.to_csv("data/clean/subscribers.csv", columns=SUBSCRIBER_COLUMNS, index=False)

    clean_issues = count_validation_issues(
        df[["subscriber_id", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay"]].astype(str).to_dict("records"),
        "clean",
    )
    validation_rows = raw_issues + clean_issues
    pd.DataFrame(validation_rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False
    )

    return df, rejected_subscribers, exact_dropped, stale_count


def billing_audit_mismatch(row, plan_ids=None):
    def parse_int(value):
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return None

    def parse_float(value):
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None

    tenure = parse_int(row["tenure_months"])
    charges = parse_float(row["monthly_charges_inr"])
    total = parse_float(row["total_billed_inr"])
    if tenure is not None and 1 <= tenure <= 72 and charges is not None and charges > 0:
        return total is not None and total != tenure * charges
    return False


def normalize_contract(value):
    text = normalized_text(value).lower()
    text = text.replace(" ", "-")
    if text == "mnth-to-month":
        text = "month-to-month"
    return text


def count_validation_issues(records, stage):
    counter = {}
    rows_with_violation = set()
    for position, record in enumerate(records):
        for field, rule in validate_record(record, SCHEMA):
            counter[(field, rule)] = counter.get((field, rule), 0) + 1
            rows_with_violation.add(position)

    rows = [
        (stage, field, rule, violations)
        for (field, rule), violations in sorted(counter.items())
    ]
    rows.append((stage, "ALL", "rows_with_any_violation", len(rows_with_violation)))
    return rows


def imputation_experiment(clean_df, raw):
    ids = clean_df.loc[
        ~clean_df["monthly_charges_inr_imputed"], "subscriber_id"
    ].tolist()

    charge_by_id = clean_df.set_index("subscriber_id")["monthly_charges_inr"]
    indices = random.Random(7).sample(range(len(ids)), 200)
    hidden_ids = [ids[index] for index in indices]
    hidden = set(hidden_ids)
    remaining = [subscriber_id for subscriber_id in ids if subscriber_id not in hidden]

    truth = {subscriber_id: charge_by_id[subscriber_id] for subscriber_id in hidden_ids}
    remaining_charges = charge_by_id.loc[remaining]
    global_mean = remaining_charges.mean()
    global_median = remaining_charges.median()
    plan_medians = clean_df.set_index("subscriber_id").loc[remaining].groupby(
        clean_df.set_index("subscriber_id").loc[remaining]["plan_id"]
    )["monthly_charges_inr"].median()

    clean_indexed = clean_df.set_index("subscriber_id")
    mae = {}
    mae["global_mean"] = sum(abs(truth[s] - global_mean) for s in hidden_ids) / 200
    mae["global_median"] = sum(abs(truth[s] - global_median) for s in hidden_ids) / 200
    mae["plan_median"] = sum(
        abs(truth[s] - plan_medians[clean_indexed.loc[s, "plan_id"]]) for s in hidden_ids
    ) / 200

    pd.DataFrame(
        [(strategy, value) for strategy, value in mae.items()],
        columns=["strategy", "mae_inr"],
    ).to_csv("outputs/imputation_experiment.csv", index=False)


def clean_tickets(clean_subscribers):
    unique_rows, stats = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    rows = pd.DataFrame(unique_rows)
    rows = rows.drop_duplicates("ticket_id", keep="first")
    valid_ids = set(clean_subscribers["subscriber_id"])
    rejected = []
    kept = rows[rows["subscriber_id"].isin(valid_ids)].copy()
    rejected.extend(
        ("ticket", ticket_id, "orphan_subscriber")
        for ticket_id in rows.loc[~rows["subscriber_id"].isin(valid_ids), "ticket_id"]
    )
    kept["created_at"] = pd.to_datetime(kept["created_at"], errors="coerce")
    kept = kept.sort_values("ticket_id").reset_index(drop=True)
    if "resolution_hours" in kept:
        kept["resolution_hours"] = pd.to_numeric(kept["resolution_hours"], errors="coerce")
    ticket_columns = [
        "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
        "city", "agent_id", "resolution_hours", "text",
    ]
    kept.to_csv("data/clean/tickets.csv", columns=ticket_columns, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    return kept, rejected, stats


def clean_usage(clean_subscribers):
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    valid_ids = set(clean_subscribers["subscriber_id"])
    rejected = [
        ("monthly_usage", str(row["subscriber_id"]) + "|" + str(row["month"]), "orphan_subscriber")
        for _, row in usage.iterrows()
        if row["subscriber_id"] not in valid_ids
    ]
    kept = usage[usage["subscriber_id"].isin(valid_ids)].copy()
    kept = kept.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    kept.to_csv("data/clean/monthly_usage.csv", index=False)
    return kept, rejected


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    clean_df, rejected_subscribers, exact_dropped, stale_count = clean_subscribers()

    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    imputation_experiment(clean_df, raw)

    tickets, rejected_tickets, ingest_stats = clean_tickets(clean_df)
    usage, rejected_usage = clean_usage(clean_df)

    rejected_rows = rejected_subscribers + rejected_tickets + rejected_usage
    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    clean_log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_count,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": len(clean_df),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
    }

    hash_one = sha256("data/clean/subscribers.csv")
    clean_df, _, _, _ = clean_subscribers()
    hash_two = sha256("data/clean/subscribers.csv")
    clean_log["sha256_run1"] = hash_one
    clean_log["sha256_run2"] = hash_two
    with open("outputs/clean_log.json", "w", encoding="utf-8") as handle:
        json.dump(clean_log, handle, indent=2)


if __name__ == "__main__":
    main()
