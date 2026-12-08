"""Reconcile Part B SQL outputs and write the subscriber feature table."""

import re
import shutil
import sqlite3
import time
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TOLERANCE = 0.01 + 1e-9
TIMING_RUNS = 20
FEATURE_COLUMNS = [
    "subscriber_id",
    "line",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
]


def named_queries():
    text = (ROOT / "queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    queries = {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }
    required = {
        "q01_filter",
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
        "q09_features",
    }
    missing = required.difference(queries)
    if missing:
        raise ValueError(f"Missing named queries: {', '.join(sorted(missing))}")
    return queries


def read_frame(relative_path):
    return pd.read_csv(ROOT / relative_path)


def pandas_q02(subscribers):
    result = (
        subscribers.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churned=("churned", "sum"),
        )
    )
    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = (
        100.0 * result["churned"] / result["subscribers"]
    ).round(2)
    return result[
        ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]
    ].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subscribers):
    counts = subscribers.groupby("plan_id").size().rename("subscribers")
    result = plans[["plan_id", "plan_name"]].merge(
        counts, on="plan_id", how="left"
    )
    result["subscribers"] = result["subscribers"].fillna(0).astype(int)
    return result.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(
        tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique()
    )
    router = set(
        tickets.loc[tickets["category"] == "router", "subscriber_id"].unique()
    )
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing) + len(router),
                "n_union": len(billing | router),
                "n_intersect": len(billing & router),
                "n_billing_only": len(billing - router),
            }
        ]
    )


def pandas_q07(subscribers):
    result = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()
    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    )
    result["row_num"] = result.groupby("city").cumcount() + 1
    result["rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    result["dense_rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    result["city_avg_charges_inr"] = result.groupby("city")[
        "monthly_charges_inr"
    ].transform("mean")
    result = result.loc[result["row_num"] <= 3]
    return result.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    rows = []
    ordered = usage.sort_values(["subscriber_id", "month"])
    for subscriber_id, group in ordered.groupby("subscriber_id"):
        group = group.reset_index(drop=True)
        october_positions = group.index[group["month"] == "2026-10"]
        if len(october_positions) != 1:
            raise ValueError(
                f"Expected one October usage row for {subscriber_id}, "
                f"found {len(october_positions)}"
            )
        october_index = int(october_positions[0])
        if october_index < 2:
            raise ValueError(
                f"Insufficient prior usage rows for {subscriber_id}"
            )
        october = float(group.loc[october_index, "data_gb"])
        september = float(group.loc[october_index - 1, "data_gb"])
        if group.loc[october_index - 1, "month"] != "2026-09":
            raise ValueError(f"Missing September usage for {subscriber_id}")
        average = group.loc[october_index - 2 : october_index, "data_gb"].mean()
        change = (
            None
            if september == 0
            else round(100.0 * (october - september) / september, 2)
        )
        rows.append(
            (
                subscriber_id,
                october,
                september,
                change,
                round(float(average), 2),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ],
    ).sort_values("subscriber_id").reset_index(drop=True)


def compare_frames(query_name, engine, actual, expected):
    same_shape = actual.shape == expected.shape
    same_columns = actual.columns.tolist() == expected.columns.tolist()
    max_abs_diff = 0.0
    values_match = same_shape and same_columns

    if values_match:
        actual = actual.reset_index(drop=True)
        expected = expected.reset_index(drop=True)
        for column in actual.columns:
            left = actual[column]
            right = expected[column]
            both_missing = left.isna() & right.isna()
            if (
                pd.api.types.is_numeric_dtype(left)
                and pd.api.types.is_numeric_dtype(right)
            ):
                difference = (left - right).abs()
                comparable = difference[~both_missing]
                if not comparable.empty:
                    column_max = float(comparable.max())
                    max_abs_diff = max(max_abs_diff, column_max)
                values_match = values_match and bool(
                    ((difference <= TOLERANCE) | both_missing).all()
                )
            else:
                equal = (left.astype("string") == right.astype("string")) | both_missing
                values_match = values_match and bool(equal.all())

    return {
        "query_name": query_name,
        "comparison_engine": engine,
        "rows_compared": len(actual),
        "columns_compared": len(actual.columns),
        "max_abs_diff": max_abs_diff,
        "tolerance": TOLERANCE,
        "within_tolerance": values_match,
    }


def time_query(engine_name, execute):
    start = time.perf_counter()
    for _ in range(TIMING_RUNS):
        execute()
    total_seconds = time.perf_counter() - start
    return {
        "query_name": "q07_top_per_city",
        "engine": engine_name,
        "iterations": TIMING_RUNS,
        "total_seconds": total_seconds,
        "mean_milliseconds": total_seconds * 1000 / TIMING_RUNS,
    }


def create_unpaged_q01(connection, sql):
    unpaged_sql, replacements = re.subn(
        r"\s+LIMIT\s+10\s+OFFSET\s+5\s*$",
        "",
        sql.rstrip(";"),
        flags=re.I,
    )
    if replacements != 1:
        raise ValueError("Could not remove q01's LIMIT/OFFSET for unpaged output")
    result = pd.read_sql_query(unpaged_sql, connection)
    if result.shape != (31, 4):
        raise ValueError(f"Expected 31 unpaged q01 rows, got {result.shape}")
    result.to_csv(OUTPUTS / "sql_q01_unpaged.csv", index=False)
    return result


def copy_feature_output():
    source = OUTPUTS / "sql_q09_features.csv"
    target = OUTPUTS / "subscriber_features.csv"
    features = pd.read_csv(source)
    if features.shape != (2388, 15):
        raise ValueError(f"Unexpected q09 feature-table shape: {features.shape}")
    if features.columns.tolist() != FEATURE_COLUMNS:
        raise ValueError("q09 feature columns or their order do not match")
    if features["subscriber_id"].tolist() != sorted(features["subscriber_id"]):
        raise ValueError("q09 feature rows are not ordered by subscriber_id")
    shutil.copyfile(source, target)
    return features


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    queries = named_queries()
    subscribers = read_frame("data/clean/subscribers.csv")
    plans = read_frame("data/plans.csv")
    tickets = read_frame("data/clean/tickets.csv")
    usage = read_frame("data/clean/monthly_usage.csv")

    with sqlite3.connect(ROOT / "data" / "care.db") as sqlite_connection:
        sqlite_connection.execute("PRAGMA foreign_keys = ON")
        unpaged_q01 = create_unpaged_q01(
            sqlite_connection, queries["q01_filter"]
        )
        sqlite_outputs = {
            "q02_plan_summary": pd.read_csv(
                OUTPUTS / "sql_q02_plan_summary.csv"
            ),
            "q03_plan_leftjoin": pd.read_csv(
                OUTPUTS / "sql_q03_plan_leftjoin.csv"
            ),
            "q05_set_operations": pd.read_csv(
                OUTPUTS / "sql_q05_set_operations.csv"
            ),
            "q07_top_per_city": pd.read_csv(
                OUTPUTS / "sql_q07_top_per_city.csv"
            ),
            "q08_usage_trend": pd.read_csv(
                OUTPUTS / "sql_q08_usage_trend.csv"
            ),
        }

        pandas_outputs = {
            "q02_plan_summary": pandas_q02(subscribers),
            "q03_plan_leftjoin": pandas_q03(plans, subscribers),
            "q05_set_operations": pandas_q05(tickets),
            "q07_top_per_city": pandas_q07(subscribers),
            "q08_usage_trend": pandas_q08(usage),
        }
        comparisons = [
            compare_frames(
                name,
                "pandas",
                sqlite_outputs[name],
                pandas_outputs[name],
            )
            for name in pandas_outputs
        ]

        duckdb_connection = duckdb.connect()
        duckdb_connection.register(
            "subscribers",
            subscribers[["city", "subscriber_id", "monthly_charges_inr"]],
        )
        duckdb_output = duckdb_connection.execute(
            queries["q07_top_per_city"]
        ).fetchdf()
        comparisons.append(
            compare_frames(
                "q07_top_per_city",
                "duckdb",
                sqlite_outputs["q07_top_per_city"],
                duckdb_output,
            )
        )

        timing_rows = [
            time_query(
                "sqlite",
                lambda: pd.read_sql_query(
                    queries["q07_top_per_city"], sqlite_connection
                ),
            ),
            time_query(
                "duckdb",
                lambda: duckdb_connection.execute(
                    queries["q07_top_per_city"]
                ).fetchdf(),
            ),
        ]
        duckdb_connection.close()
        foreign_key_violations = sqlite_connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
        if foreign_key_violations:
            raise RuntimeError(
                f"Foreign-key violations found: {foreign_key_violations}"
            )

    pd.DataFrame(comparisons).to_csv(
        OUTPUTS / "reconciliation.csv", index=False
    )
    pd.DataFrame(timing_rows).to_csv(
        OUTPUTS / "engine_timing.csv", index=False
    )
    features = copy_feature_output()

    failed = [
        row["query_name"] + " (" + row["comparison_engine"] + ")"
        for row in comparisons
        if not row["within_tolerance"]
    ]
    if failed:
        raise RuntimeError(
            "Part B reconciliation failed: " + ", ".join(failed)
        )

    print(f"q01 unpaged rows: {len(unpaged_q01)}")
    print(f"Feature table: {features.shape[0]} rows, {features.shape[1]} columns")
    print(f"Reconciliation checks passed: {len(comparisons)}")
    for row in timing_rows:
        print(
            f"q07 {row['engine']}: {row['mean_milliseconds']:.3f} ms mean "
            f"over {row['iterations']} runs"
        )


if __name__ == "__main__":
    main()
