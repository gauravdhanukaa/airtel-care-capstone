"""Compute Part C statistics, samples, tests, and interval/error-rate outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_inputs():
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")
    agents = pd.read_csv(ROOT / "data" / "agents.csv")
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="raise")
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    if len(closed) != 3492:
        raise ValueError(f"Expected 3,492 closed tickets, found {len(closed)}")
    return tickets, closed, agents


def write_descriptives(closed):
    values = closed["resolution_hours"]
    result = {
        "n": int(values.count()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std_sample": float(values.std(ddof=1)),
        "std_population": float(values.std(ddof=0)),
        "skew": float(values.skew()),
        "q1": float(values.quantile(0.25)),
        "q3": float(values.quantile(0.75)),
    }
    pd.DataFrame(
        {
            "metric": list(result),
            "value": pd.Series(list(result.values()), dtype=object),
        }
    ).to_csv(OUTPUTS / "descriptives.csv", index=False)
    return result


def write_outliers(closed, descriptives):
    values = closed["resolution_hours"]
    q1 = descriptives["q1"]
    q3 = descriptives["q3"]
    iqr = q3 - q1
    rows = [
        {
            "method": "IQR",
            "parameter": multiplier,
            "count": int((values > q3 + multiplier * iqr).sum()),
        }
        for multiplier in (1.0, 1.5, 3.0)
    ]
    z_scores = (values - values.mean()) / values.std(ddof=0)
    rows.append(
        {
            "method": "z_score",
            "parameter": 3,
            "count": int((z_scores.abs() > 3).sum()),
        }
    )
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv(
        OUTPUTS / "outliers.csv", index=False
    )
    return rows


def city_tvd(sample, population):
    cities = set(population["city"]) | set(sample["city"])
    population_share = population["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True)
    return 0.5 * sum(
        abs(
            float(sample_share.get(city, 0.0))
            - float(population_share.get(city, 0.0))
        )
        for city in cities
    )


def write_sampling(closed):
    values = closed["resolution_hours"]
    population_mean = float(values.mean())
    samples = {
        "srs": closed.sample(400, random_state=7),
        "stratified": closed.groupby("city", group_keys=False).sample(
            frac=400 / len(closed), random_state=7
        ),
        "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [
        {
            "method": method,
            "n": len(sample),
            "mean_error": abs(
                float(sample["resolution_hours"].mean()) - population_mean
            ),
            "city_tvd": city_tvd(sample, closed),
        }
        for method, sample in samples.items()
    ]
    pd.DataFrame(
        rows, columns=["method", "n", "mean_error", "city_tvd"]
    ).to_csv(OUTPUTS / "sampling.csv", index=False)
    return rows


def write_clt(closed):
    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    means = np.array(
        [
            rng.choice(values, size=50, replace=True).mean()
            for _ in range(500)
        ]
    )
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(50))
    result = {
        "empirical_sd_of_means": float(np.std(means, ddof=1)),
        "theoretical_se": theoretical_se,
        "ratio": float(np.std(means, ddof=1) / theoretical_se),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }
    with (OUTPUTS / "clt.json").open("w", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    return result


def t_test_row(test_id, description, statistic, degrees_freedom, p_value):
    return {
        "test_id": test_id,
        "description": description,
        "statistic": float(statistic),
        "df": int(degrees_freedom),
        "p_value": float(p_value),
        "decision": (
            "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"
        ),
    }


def write_hypothesis_tests(closed, agents):
    values = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    sample_std = float(np.std(values, ddof=1))
    t1_statistic = (mean - 24.0) / (sample_std / np.sqrt(n))
    t1_df = n - 1
    t1_p = 2 * stats.t.sf(abs(t1_statistic), t1_df)

    weekdays = closed.loc[
        closed["created_at"].dt.day_of_week < 5, "resolution_hours"
    ].to_numpy(dtype=float)
    weekends = closed.loc[
        closed["created_at"].dt.day_of_week >= 5, "resolution_hours"
    ].to_numpy(dtype=float)
    t2_df = len(weekdays) + len(weekends) - 2
    t2_statistic = (
        (np.mean(weekdays) - np.mean(weekends))
        / np.sqrt(
            np.var(weekdays, ddof=1) / len(weekdays)
            + np.var(weekends, ddof=1) / len(weekends)
        )
    )
    t2_p = 2 * stats.t.sf(abs(t2_statistic), t2_df)

    paired_differences = (
        agents["hours_before"].to_numpy(dtype=float)
        - agents["hours_after"].to_numpy(dtype=float)
    )
    t3_df = len(paired_differences) - 1
    t3_statistic = (
        np.mean(paired_differences)
        / (np.std(paired_differences, ddof=1) / np.sqrt(len(paired_differences)))
    )
    t3_p = 2 * stats.t.sf(abs(t3_statistic), t3_df)

    metro = closed.loc[closed["city"].isin(METRO_CITIES)]
    metro_groups = [
        metro.loc[metro["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]
    t4_statistic, t4_p = stats.f_oneway(*metro_groups)

    contingency = pd.crosstab(metro["city"], metro["channel"]).reindex(
        index=METRO_CITIES, fill_value=0
    )
    t5_statistic, t5_p, t5_df, _ = stats.chi2_contingency(
        contingency, correction=False
    )

    rows = [
        t_test_row(
            "T1",
            "One-sample test: closed-ticket mean resolution time equals 24 hours",
            t1_statistic,
            t1_df,
            t1_p,
        ),
        t_test_row(
            "T2",
            "Two-sample test: weekday and weekend mean resolution times are equal",
            t2_statistic,
            t2_df,
            t2_p,
        ),
        t_test_row(
            "T3",
            "Paired test: mean agent hours_before minus hours_after equals zero",
            t3_statistic,
            t3_df,
            t3_p,
        ),
        t_test_row(
            "T4",
            "One-way ANOVA: metro-city mean resolution times are equal",
            t4_statistic,
            3,
            t4_p,
        ),
        t_test_row(
            "T5",
            "Chi-square test: metro-city channel mix is independent of city",
            t5_statistic,
            t5_df,
            t5_p,
        ),
    ]
    pd.DataFrame(
        rows,
        columns=[
            "test_id",
            "description",
            "statistic",
            "df",
            "p_value",
            "decision",
        ],
    ).to_csv(OUTPUTS / "hypothesis_tests.csv", index=False)
    return rows


def write_confidence_intervals(closed):
    rows = []
    for city in METRO_CITIES:
        values = closed.loc[
            closed["city"] == city, "resolution_hours"
        ].to_numpy(dtype=float)
        n = len(values)
        mean = float(np.mean(values))
        standard_error = float(np.std(values, ddof=1) / np.sqrt(n))
        critical_value = stats.t.ppf(0.975, n - 1)
        margin = critical_value * standard_error
        rows.append(
            {
                "city": city,
                "n": n,
                "mean": mean,
                "ci_low": mean - margin,
                "ci_high": mean + margin,
            }
        )
    pd.DataFrame(
        rows, columns=["city", "n", "mean", "ci_low", "ci_high"]
    ).to_csv(OUTPUTS / "confidence_intervals.csv", index=False)
    return rows


def write_error_rates(closed):
    base_values = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_values))
    rows = []
    for true_mean, sample_size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        population = base_values - base_mean + true_mean
        rng = np.random.default_rng(11)
        critical_value = stats.t.ppf(0.975, sample_size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(population, size=sample_size, replace=True)
            statistic = (
                (np.mean(sample) - 24.0)
                / (np.std(sample, ddof=1) / np.sqrt(sample_size))
            )
            if abs(statistic) > critical_value:
                rejected += 1
        rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": rejected / 2000,
            }
        )
    pd.DataFrame(
        rows, columns=["true_mean", "sample_size", "rejection_rate"]
    ).to_csv(OUTPUTS / "error_rates.csv", index=False)
    return rows


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _, closed, agents = load_inputs()
    descriptives = write_descriptives(closed)
    outliers = write_outliers(closed, descriptives)
    sampling = write_sampling(closed)
    clt = write_clt(closed)
    hypothesis_tests = write_hypothesis_tests(closed, agents)
    intervals = write_confidence_intervals(closed)
    error_rates = write_error_rates(closed)

    print(f"Closed tickets: {descriptives['n']}")
    print(f"Outlier counts: {[row['count'] for row in outliers]}")
    print(f"Sampling rows: {[row['n'] for row in sampling]}")
    print(f"CLT theoretical SE: {clt['theoretical_se']:.4f}")
    print(
        "Hypothesis tests: "
        + ", ".join(
            f"{row['test_id']}={row['statistic']:.2f}"
            for row in hypothesis_tests
        )
    )
    print(
        "Confidence intervals: "
        + ", ".join(
            f"{row['city']}={row['ci_low']:.2f}-{row['ci_high']:.2f}"
            for row in intervals
        )
    )
    print(
        "Error rates: "
        + ", ".join(
            f"({row['true_mean']}, {row['sample_size']})="
            f"{row['rejection_rate']:.4f}"
            for row in error_rates
        )
    )


if __name__ == "__main__":
    main()
