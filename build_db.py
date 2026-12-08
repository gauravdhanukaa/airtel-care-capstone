"""Build the Part B SQLite database from the cleaned Part A data."""

import csv
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "data" / "care.db"
OUTPUTS = ROOT / "outputs"

TABLES = (
    "plans",
    "subscribers",
    "agents",
    "tickets",
    "monthly_usage",
)

SUBSCRIBER_COLUMNS = (
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
)


def read_csv(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def number(value, field):
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from error


def integer(value, field):
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid integer value for {field}: {value!r}") from error


def binary(value, field):
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes"}:
        return 1
    if normalized in {"0", "false", "no"}:
        return 0
    raise ValueError(f"Invalid binary value for {field}: {value!r}")


def insert_rows(connection, table, columns, rows):
    names = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    connection.executemany(
        f"INSERT INTO {table} ({names}) VALUES ({placeholders})",
        rows,
    )


def load_plans(connection):
    rows = read_csv("data/plans.csv")
    insert_rows(
        connection,
        "plans",
        ("plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"),
        [
            (
                row["plan_id"],
                row["plan_name"],
                row["line"],
                number(row["monthly_price_inr"], "monthly_price_inr"),
                number(row["data_cap_gb"], "data_cap_gb"),
            )
            for row in rows
        ],
    )


def load_agents(connection):
    rows = read_csv("data/agents.csv")
    insert_rows(
        connection,
        "agents",
        ("agent_id", "agent_name", "city", "hours_before", "hours_after"),
        [
            (
                row["agent_id"],
                row["agent_name"],
                row["city"],
                number(row["hours_before"], "hours_before"),
                number(row["hours_after"], "hours_after"),
            )
            for row in rows
        ],
    )


def load_subscribers(connection):
    rows = read_csv("data/clean/subscribers.csv")
    values = []
    for row in rows:
        values.append(
            (
                row["subscriber_id"],
                row["name"],
                row["phone"],
                row["city"],
                row["plan_id"],
                row["contract"],
                integer(row["tenure_months"], "tenure_months"),
                number(row["monthly_charges_inr"], "monthly_charges_inr"),
                integer(row["support_calls_30d"], "support_calls_30d"),
                binary(row["autopay"], "autopay"),
                row["signup_date"] or None,
                row["cancellation_reason"] or None,
                binary(row["retention_offer_declined"], "retention_offer_declined"),
                binary(row["churned"], "churned"),
                binary(row["tenure_months_imputed"], "tenure_months_imputed"),
                binary(row["monthly_charges_inr_imputed"], "monthly_charges_inr_imputed"),
                binary(row["support_calls_30d_imputed"], "support_calls_30d_imputed"),
                binary(row["billing_mismatch"], "billing_mismatch"),
                binary(row["signup_date_invalid"], "signup_date_invalid"),
            )
        )
    insert_rows(connection, "subscribers", SUBSCRIBER_COLUMNS, values)


def load_tickets(connection):
    rows = read_csv("data/clean/tickets.csv")
    insert_rows(
        connection,
        "tickets",
        (
            "ticket_id",
            "subscriber_id",
            "created_at",
            "category",
            "channel",
            "priority",
            "city",
            "agent_id",
            "resolution_hours",
            "text",
        ),
        [
            (
                row["ticket_id"],
                row["subscriber_id"],
                row["created_at"],
                row["category"],
                row["channel"],
                row["priority"],
                row["city"],
                row["agent_id"],
                number(row["resolution_hours"], "resolution_hours")
                if row["resolution_hours"]
                else None,
                row["text"],
            )
            for row in rows
        ],
    )


def load_monthly_usage(connection):
    rows = read_csv("data/clean/monthly_usage.csv")
    insert_rows(
        connection,
        "monthly_usage",
        ("subscriber_id", "month", "data_gb"),
        [
            (
                row["subscriber_id"],
                row["month"],
                number(row["data_gb"], "data_gb"),
            )
            for row in rows
        ],
    )


def write_table_counts(connection):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / "db_counts.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("table_name", "row_count"))
        for table in TABLES:
            count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            writer.writerow((table, count))


def subscriber_insert(connection, subscriber_id, phone, plan_id="P01", autopay=0):
    columns = (
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "autopay",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    )
    values = (
        subscriber_id,
        "Constraint Test",
        phone,
        "Test City",
        plan_id,
        "month-to-month",
        1,
        1.0,
        autopay,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    names = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    connection.execute(
        f"INSERT INTO subscribers ({names}) VALUES ({placeholders})",
        values,
    )


def run_expected_failure(connection, name, expected_error, statement, parameters=()):
    connection.execute("SAVEPOINT constraint_test")
    try:
        connection.execute(statement, parameters)
    except sqlite3.IntegrityError as error:
        actual = str(error)
        passed = expected_error.lower() in actual.lower()
        result = f"rejected: {actual}"
    else:
        passed = False
        result = "insert succeeded unexpectedly"
    finally:
        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")
    return (name, f"IntegrityError containing {expected_error}", result, passed)


def run_defaults_test(connection):
    connection.execute("SAVEPOINT constraint_test")
    try:
        subscriber_insert(connection, "S_TEST_DEFAULTS", "0000000001")
        support_calls, country = connection.execute(
            "SELECT support_calls_30d, country FROM subscribers "
            "WHERE subscriber_id = 'S_TEST_DEFAULTS'"
        ).fetchone()
        passed = support_calls == 0 and country == "India"
        result = f"inserted: support_calls_30d={support_calls}; country={country}"
    finally:
        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")
    return (
        "defaults_country_and_support_calls",
        "successful insert with support_calls_30d=0 and country=India",
        result,
        passed,
    )


def run_constraint_tests(connection):
    existing_phone = connection.execute(
        "SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1"
    ).fetchone()[0]
    tests = [
        run_expected_failure(
            connection,
            "plan_name_not_null",
            "NOT NULL constraint failed: plans.plan_name",
            "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) "
            "VALUES ('P_TEST_NULL', NULL, 'mobile', 1, 1)",
        ),
        run_expected_failure(
            connection,
            "plan_name_unique",
            "UNIQUE constraint failed: plans.plan_name",
            "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) "
            "SELECT 'P_TEST_UNIQUE', plan_name, line, monthly_price_inr, data_cap_gb "
            "FROM plans WHERE plan_id = 'P01'",
        ),
    ]

    connection.execute("SAVEPOINT constraint_test")
    try:
        subscriber_insert(connection, "S_TEST_PHONE", existing_phone)
    except sqlite3.IntegrityError as error:
        result = f"rejected: {error}"
        passed = "UNIQUE constraint failed: subscribers.phone" in str(error)
    else:
        result = "insert succeeded unexpectedly"
        passed = False
    finally:
        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")
    tests.append(
        (
            "subscriber_phone_unique",
            "IntegrityError containing UNIQUE constraint failed: subscribers.phone",
            result,
            passed,
        )
    )

    tests.append(
        run_expected_failure(
            connection,
            "subscriber_plan_foreign_key",
            "FOREIGN KEY constraint failed",
            "INSERT INTO subscribers "
            "(subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
            "monthly_charges_inr, autopay, retention_offer_declined, churned, "
            "tenure_months_imputed, monthly_charges_inr_imputed, "
            "support_calls_30d_imputed, billing_mismatch, signup_date_invalid) "
            "VALUES ('S_TEST_FK', 'Constraint Test', '0000000002', 'Test City', "
            "'P_UNKNOWN', 'month-to-month', 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)",
        )
    )

    tests.append(
        run_expected_failure(
            connection,
            "subscriber_autopay_check",
            "CHECK constraint failed",
            "INSERT INTO subscribers "
            "(subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
            "monthly_charges_inr, autopay, retention_offer_declined, churned, "
            "tenure_months_imputed, monthly_charges_inr_imputed, "
            "support_calls_30d_imputed, billing_mismatch, signup_date_invalid) "
            "VALUES ('S_TEST_CHECK', 'Constraint Test', '0000000003', 'Test City', "
            "'P01', 'month-to-month', 1, 1, 2, 0, 0, 0, 0, 0, 0, 0)",
        )
    )
    tests.append(run_defaults_test(connection))
    return tests


def write_constraint_tests(results):
    with (OUTPUTS / "constraint_tests.csv").open(
        "w", encoding="utf-8", newline=""
    ) as target:
        writer = csv.writer(target)
        writer.writerow(("test_name", "expected", "actual", "passed"))
        writer.writerows(results)


def main():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        for table in reversed(TABLES):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        schema = (ROOT / "schema.sql").read_text(encoding="utf-8")
        connection.executescript(schema)

        load_plans(connection)
        load_agents(connection)
        load_subscribers(connection)
        load_tickets(connection)
        load_monthly_usage(connection)
        connection.commit()

        write_table_counts(connection)
        connection.execute("BEGIN")
        test_results = run_constraint_tests(connection)
        connection.rollback()
        write_constraint_tests(test_results)

    failed = [result[0] for result in test_results if not result[3]]
    if failed:
        raise RuntimeError(f"Database constraint tests failed: {', '.join(failed)}")
    for row in read_csv("outputs/db_counts.csv"):
        print(f"{row['table_name']}: {row['row_count']}")
    print(f"Constraint tests passed: {len(test_results)}")


if __name__ == "__main__":
    main()
