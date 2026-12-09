"""Train, evaluate, and score Part D churn models from Part B features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FEATURE_FILE = OUTPUTS / "subscriber_features.csv"
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_FEATURES = ["line", "contract"]
CANDIDATE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAK_FEATURES = ["retention_offer_declined", "cancellation_reason"]
COUNT_FEATURES = ["tickets_90d", "high_priority_tickets"]
RANDOM_STATE = 42
ALPHA = 0.05
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800
CONTACT_COST_INR = 500


def save_json(path, values):
    with path.open("w", encoding="utf-8") as target:
        json.dump(values, target, indent=2)
        target.write("\n")


def load_and_encode():
    frame = pd.read_csv(FEATURE_FILE)
    if frame.shape != (2388, 15):
        raise ValueError(f"Expected a 2,388 by 15 feature table, got {frame.shape}")
    if frame["subscriber_id"].isna().any():
        raise ValueError("subscriber_id must not be missing")

    frame[COUNT_FEATURES] = frame[COUNT_FEATURES].fillna(0)
    features = pd.get_dummies(
        frame[CANDIDATE_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
    ).astype(float)
    if features.shape[1] != 12:
        raise ValueError(f"Expected 12 encoded features, got {features.shape[1]}")
    target = frame["churned"].astype(int)

    leak_features = pd.DataFrame(index=frame.index)
    leak_features["retention_offer_declined"] = frame[
        "retention_offer_declined"
    ].astype(float)
    leak_features["cancellation_reason"] = (
        frame["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(float)
    )
    return frame, features, leak_features, target


def split_features(features, target):
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    return x_train, x_test, y_train, y_test


def make_logistic_pipeline(class_weight=None):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight=class_weight,
        ),
    )


def write_split_baseline(x_train, x_test, y_train, y_test):
    baseline = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int))),
        "lazy_recall": float(
            recall_score(y_test, np.zeros(len(y_test), dtype=int), zero_division=0)
        ),
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUTS / "split_and_baseline.json", baseline)
    return baseline


def write_leakage_scan(frame, target):
    scan = frame[NUMERIC_FEATURES].copy()
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(
        scan["avg_resolution_hours"].median()
    )
    scan["retention_offer_declined"] = frame[
        "retention_offer_declined"
    ].astype(float)
    scan["cancellation_reason"] = (
        frame["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(float)
    )

    rows = []
    for feature in NUMERIC_FEATURES + LEAK_FEATURES:
        auc = roc_auc_score(target, scan[feature].astype(float))
        direction_free_auc = max(float(auc), 1.0 - float(auc))
        rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": direction_free_auc >= 0.90,
            }
        )
    pd.DataFrame(
        rows, columns=["feature", "single_feature_auc", "flagged"]
    ).to_csv(OUTPUTS / "leakage_scan.csv", index=False)
    return rows


def coefficient_summary(pipeline):
    coefficients = np.abs(pipeline[-1].coef_[0])
    largest_index = int(np.argmax(coefficients))
    other_coefficients = np.delete(coefficients, largest_index)
    return (
        float(coefficients[largest_index]),
        float(np.median(other_coefficients)),
    )


def write_leakage_model_comparison(
    x_train, x_test, y_train, y_test, clean_pipeline, leak_features
):
    x_train_leaks = pd.concat(
        [x_train, leak_features.loc[x_train.index]], axis=1
    )
    x_test_leaks = pd.concat(
        [x_test, leak_features.loc[x_test.index]], axis=1
    )
    leak_pipeline = make_logistic_pipeline()
    leak_pipeline.fit(x_train_leaks, y_train)

    rows = []
    for variant, pipeline, test_features in (
        ("clean", clean_pipeline, x_test),
        ("with_leaks", leak_pipeline, x_test_leaks),
    ):
        probability = pipeline.predict_proba(test_features)[:, 1]
        largest, median_other = coefficient_summary(pipeline)
        rows.append(
            {
                "variant": variant,
                "test_auc": roc_auc_score(y_test, probability),
                "largest_abs_coefficient": largest,
                "median_abs_other_coefficients": median_other,
            }
        )
    pd.DataFrame(
        rows,
        columns=[
            "variant",
            "test_auc",
            "largest_abs_coefficient",
            "median_abs_other_coefficients",
        ],
    ).to_csv(OUTPUTS / "leakage_model_comparison.csv", index=False)
    return rows


def model_families():
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]
    models.extend(
        (
            f"knn_k{k}",
            KNeighborsClassifier(n_neighbors=k, metric="euclidean"),
        )
        for k in (3, 5, 7, 9, 11)
    )
    models.append(
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1))
    )
    models.extend(
        [
            (
                "dt_entropy",
                DecisionTreeClassifier(
                    criterion="entropy", random_state=RANDOM_STATE
                ),
            ),
            (
                "dt_gini",
                DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
            ),
            (
                "dt_entropy_d4",
                DecisionTreeClassifier(
                    criterion="entropy", max_depth=4, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    models.extend(
        (
            f"rf_{n_estimators}",
            RandomForestClassifier(
                n_estimators=n_estimators, random_state=RANDOM_STATE
            ),
        )
        for n_estimators in (10, 20, 50, 100)
    )
    models.extend(
        (
            f"gb_lr{learning_rate}",
            GradientBoostingClassifier(
                learning_rate=learning_rate,
                max_depth=3,
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        )
        for learning_rate in (0.1, 0.5)
    )
    return models


def write_model_comparison(x_train, y_train):
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
    }
    rows = []
    for name, model in model_families():
        result = cross_validate(
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                model,
            ),
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            error_score="raise",
        )
        auc_mean = float(np.mean(result["test_roc_auc"]))
        auc_std = float(np.std(result["test_roc_auc"], ddof=1))
        rows.append(
            {
                "model": name,
                "cv_f1_mean": float(np.mean(result["test_f1"])),
                "cv_f1_std": float(np.std(result["test_f1"], ddof=1)),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2 * auc_std,
                "cv_auc_high": auc_mean + 2 * auc_std,
                "cv_accuracy_mean": float(np.mean(result["test_accuracy"])),
                "train_accuracy_mean": float(
                    np.mean(result["train_accuracy"])
                ),
                "fit_seconds_mean": float(np.mean(result["fit_time"])),
            }
        )
    columns = [
        "model",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_auc_mean",
        "cv_auc_std",
        "cv_auc_low",
        "cv_auc_high",
        "cv_accuracy_mean",
        "train_accuracy_mean",
        "fit_seconds_mean",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(
        OUTPUTS / "model_comparison.csv", index=False
    )
    return rows


def classification_metrics(strategy, y_true, probability):
    predictions = (probability >= 0.5).astype(int)
    return {
        "strategy": strategy,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
    }


def write_imbalance_comparison(
    x_train, x_test, y_train, y_test, baseline_pipeline
):
    rows = [
        classification_metrics(
            "none", y_test, baseline_pipeline.predict_proba(x_test)[:, 1]
        )
    ]

    balanced_pipeline = make_logistic_pipeline(class_weight="balanced")
    balanced_pipeline.fit(x_train, y_train)
    rows.append(
        classification_metrics(
            "class_weight_balanced",
            y_test,
            balanced_pipeline.predict_proba(x_test)[:, 1],
        )
    )

    imputer = SimpleImputer(strategy="median")
    scaled_train = imputer.fit_transform(x_train)
    scaled_test = imputer.transform(x_test)
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(scaled_train)
    scaled_test = scaler.transform(scaled_test)
    resampled_x, resampled_y = SMOTE(random_state=RANDOM_STATE).fit_resample(
        scaled_train, y_train
    )
    smote_model = LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    )
    smote_model.fit(resampled_x, resampled_y)
    smote_probability = smote_model.predict_proba(scaled_test)[:, 1]
    rows.append(
        classification_metrics("smote", y_test, smote_probability)
    )

    pd.DataFrame(
        rows,
        columns=[
            "strategy",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ],
    ).to_csv(OUTPUTS / "imbalance_comparison.csv", index=False)
    return rows, int(len(resampled_y)), int(np.sum(resampled_y))


def threshold_metrics(y_true, probability, threshold):
    predictions = (probability >= threshold).astype(int)
    true_positive = int(np.sum((y_true == 1) & (predictions == 1)))
    false_positive = int(np.sum((y_true == 0) & (predictions == 1)))
    false_negative = int(np.sum((y_true == 1) & (predictions == 0)))
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    net_value = (
        true_positive * RETENTION_RATE * RETAINED_VALUE_INR
        - (true_positive + false_positive) * CONTACT_COST_INR
    )
    return {
        "threshold": float(threshold),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "net_value_inr": float(net_value),
    }


def write_threshold_outputs(y_test, probability):
    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)
    rows = [
        threshold_metrics(y_test.to_numpy(), probability, threshold)
        for threshold in thresholds
    ]
    pd.DataFrame(
        rows,
        columns=[
            "threshold",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "net_value_inr",
        ],
    ).to_csv(OUTPUTS / "threshold_table.csv", index=False)

    net_choice = max(
        rows, key=lambda row: (row["net_value_inr"], -row["threshold"])
    )
    f1_choice = max(rows, key=lambda row: (row["f1"], -row["threshold"]))
    doubled_cost_choice = max(
        rows,
        key=lambda row: (
            true_positive_value(row) - (row["tp"] + row["fp"]) * CONTACT_COST_INR * 2,
            -row["threshold"],
        ),
    )
    chosen = {
        "threshold": net_choice["threshold"],
        "net_value_inr": net_choice["net_value_inr"],
        "f1_optimal_threshold": f1_choice["threshold"],
        "net_value_at_f1_optimal_inr": f1_choice["net_value_inr"],
        "doubled_contact_cost_threshold": doubled_cost_choice["threshold"],
        "net_value_at_doubled_contact_cost_inr": (
            true_positive_value(doubled_cost_choice)
            - (doubled_cost_choice["tp"] + doubled_cost_choice["fp"])
            * CONTACT_COST_INR
            * 2
        ),
    }
    save_json(OUTPUTS / "chosen_threshold.json", chosen)
    return rows, chosen


def true_positive_value(row):
    return row["tp"] * RETENTION_RATE * RETAINED_VALUE_INR


def write_coefficients(pipeline, feature_names):
    model = pipeline[-1]
    rows = [
        {"feature": feature, "coefficient": float(coefficient)}
        for feature, coefficient in zip(feature_names, model.coef_[0])
    ]
    pd.DataFrame(rows, columns=["feature", "coefficient"]).to_csv(
        OUTPUTS / "lr_coefficients.csv", index=False
    )
    return rows


def write_oof_scores(features, target, threshold):
    pipeline = make_logistic_pipeline()
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    probabilities = cross_val_predict(
        pipeline,
        features,
        target,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    bands = np.where(
        probabilities >= threshold,
        "High",
        np.where(probabilities >= threshold / 2, "Medium", "Low"),
    )
    scores = pd.DataFrame(
        {
            "subscriber_id": pd.read_csv(FEATURE_FILE)["subscriber_id"],
            "churn_probability": np.round(probabilities, 4),
            "risk_band": bands,
        }
    )
    scores.to_csv(OUTPUTS / "churn_scores.csv", index=False)

    rows_per_band = {
        band: int((bands == band).sum())
        for band in ("High", "Medium", "Low")
    }
    churn_rate_per_band = {
        band: float(target.iloc[np.flatnonzero(bands == band)].mean())
        for band in ("High", "Medium", "Low")
    }
    summary = {
        "oof_roc_auc": float(roc_auc_score(target, probabilities)),
        "threshold": float(threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    save_json(OUTPUTS / "churn_scores_summary.json", summary)
    return scores, summary


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    frame, features, leak_features, target = load_and_encode()
    x_train, x_test, y_train, y_test = split_features(features, target)
    baseline_summary = write_split_baseline(
        x_train, x_test, y_train, y_test
    )
    leakage_scan = write_leakage_scan(frame, target)

    clean_pipeline = make_logistic_pipeline()
    clean_pipeline.fit(x_train, y_train)
    leakage_models = write_leakage_model_comparison(
        x_train,
        x_test,
        y_train,
        y_test,
        clean_pipeline,
        leak_features,
    )

    model_comparison = write_model_comparison(x_train, y_train)
    imbalance_rows, smote_rows, smote_churners = write_imbalance_comparison(
        x_train, x_test, y_train, y_test, clean_pipeline
    )
    baseline_summary["smote_train_rows"] = smote_rows
    baseline_summary["smote_train_churners"] = smote_churners
    save_json(OUTPUTS / "split_and_baseline.json", baseline_summary)

    test_probability = clean_pipeline.predict_proba(x_test)[:, 1]
    threshold_rows, chosen_threshold = write_threshold_outputs(
        y_test, test_probability
    )
    coefficients = write_coefficients(clean_pipeline, features.columns)
    scores, score_summary = write_oof_scores(
        features, target, chosen_threshold["threshold"]
    )

    print(
        f"Split: {baseline_summary['train_rows']} train / "
        f"{baseline_summary['test_rows']} test; "
        f"{baseline_summary['train_churners']} / "
        f"{baseline_summary['test_churners']} churners"
    )
    print(
        "Leakage AUCs: "
        + ", ".join(
            f"{row['feature']}={row['single_feature_auc']:.3f}"
            for row in leakage_scan
            if row["flagged"]
        )
    )
    print(
        f"Model comparison rows: {len(model_comparison)}; "
        f"clean/leaky AUC: {leakage_models[0]['test_auc']:.3f}/"
        f"{leakage_models[1]['test_auc']:.3f}"
    )
    print(
        f"SMOTE training set: {smote_rows} rows, {smote_churners} churners"
    )
    print(
        f"Threshold: {chosen_threshold['threshold']:.2f}; "
        f"net INR {chosen_threshold['net_value_inr']:.0f}; "
        f"F1 threshold {chosen_threshold['f1_optimal_threshold']:.2f}"
    )
    print(
        f"OOF scores: {len(scores)} rows, AUC "
        f"{score_summary['oof_roc_auc']:.3f}; "
        f"threshold rows: {len(threshold_rows)}; "
        f"coefficient rows: {len(coefficients)}; "
        f"imbalance rows: {len(imbalance_rows)}"
    )


if __name__ == "__main__":
    main()
