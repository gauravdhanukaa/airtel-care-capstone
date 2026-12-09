"""Part C charts; all functions return figures and never write image files."""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    closed = closed.loc[closed["city"].isin(METRO_CITIES)]
    means = (
        closed.groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
        .dropna()
    )
    if len(means) != len(METRO_CITIES):
        raise ValueError("Closed tickets must include all four metro cities")

    top_city = means.idxmax()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(means.index, means.values, color="#4472C4")
    ax.set_title(
        f"Metro-city resolution: {top_city} highest at {means[top_city]:.2f} h"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean closed-ticket resolution (hours)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values = tickets["resolution_hours"].dropna().astype(float)
    if values.empty:
        raise ValueError("At least one closed ticket is required")

    median = float(values.median())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=30, color="#70AD47", edgecolor="white")
    ax.set_title(
        f"Closed-ticket resolution: median {median:.2f} h (n={len(values)})"
    )
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric features are required")
    correlation = numeric.corr()
    absolute_values = np.array(correlation.abs().to_numpy(), copy=True)
    np.fill_diagonal(absolute_values, np.nan)
    row_index, column_index = np.unravel_index(
        np.nanargmax(absolute_values), absolute_values.shape
    )
    strongest = correlation.iloc[row_index, column_index]
    feature_a = correlation.columns[row_index]
    feature_b = correlation.columns[column_index]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title(
        f"Strongest numeric-feature correlation: {feature_a} / {feature_b} "
        f"(r={strongest:.2f})"
    )
    fig.tight_layout()
    return fig
