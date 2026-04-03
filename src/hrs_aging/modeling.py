from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import FEATURE_GROUPS, ExperimentConfig
from .data import DatasetSplits


@dataclass
class TrainedModelResult:
    name: str
    pipeline: Pipeline
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    selected_threshold: float
    validation_tuned_metrics: dict[str, float]
    test_tuned_metrics: dict[str, float]
    validation_probabilities: np.ndarray
    test_probabilities: np.ndarray


def build_preprocessor(config: ExperimentConfig) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, config.numeric_columns),
            ("categorical", categorical_transformer, config.categorical_columns),
            ("binary", binary_transformer, config.binary_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_estimators(random_state: int) -> dict[str, object]:
    estimators: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            max_iter=400,
            solver="liblinear",
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=random_state,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
        ),
        "mlp_dnn": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=True,
            n_iter_no_change=8,
            validation_fraction=0.1,
            random_state=random_state,
        ),
    }

    return estimators


def evaluate_predictions(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true_array = np.asarray(y_true)
    y_pred = (probabilities >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true_array, probabilities)),
        "average_precision": float(average_precision_score(y_true_array, probabilities)),
        "brier_score": float(brier_score_loss(y_true_array, probabilities)),
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, y_pred)),
        "precision": float(precision_score(y_true_array, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
    }


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    metric_name: str = "balanced_accuracy",
) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics = evaluate_predictions(y_true, probabilities, threshold=0.5)
    best_score = best_metrics[metric_name]

    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = evaluate_predictions(y_true, probabilities, threshold=float(threshold))
        score = metrics[metric_name]
        if score > best_score:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_score = score

    return best_threshold, best_metrics


def fit_models(splits: DatasetSplits, config: ExperimentConfig) -> dict[str, TrainedModelResult]:
    X_train = splits.train_df[config.feature_columns]
    y_train = splits.train_df[config.positive_label]
    X_val = splits.val_df[config.feature_columns]
    y_val = splits.val_df[config.positive_label]
    X_test = splits.test_df[config.feature_columns]
    y_test = splits.test_df[config.positive_label]

    estimators = build_estimators(config.random_state)
    results: dict[str, TrainedModelResult] = {}

    for model_name in config.model_names:
        if model_name not in estimators:
            continue

        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(config)),
                ("model", estimators[model_name]),
            ]
        )
        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(X_val)[:, 1]
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        selected_threshold, validation_tuned_metrics = select_threshold(
            y_true=y_val,
            probabilities=validation_probabilities,
            metric_name=config.threshold_selection_metric,
        )
        test_tuned_metrics = evaluate_predictions(
            y_true=y_test,
            probabilities=test_probabilities,
            threshold=selected_threshold,
        )

        results[model_name] = TrainedModelResult(
            name=model_name,
            pipeline=pipeline,
            validation_metrics=evaluate_predictions(y_val, validation_probabilities),
            test_metrics=evaluate_predictions(y_test, test_probabilities),
            selected_threshold=selected_threshold,
            validation_tuned_metrics=validation_tuned_metrics,
            test_tuned_metrics=test_tuned_metrics,
            validation_probabilities=validation_probabilities,
            test_probabilities=test_probabilities,
        )

    return results


def results_to_metrics_frame(results: dict[str, TrainedModelResult]) -> pd.DataFrame:
    rows = []
    for model_name, result in results.items():
        metric_sets = (
            ("validation", "default_0.5", 0.5, result.validation_metrics),
            ("test", "default_0.5", 0.5, result.test_metrics),
            ("validation", "tuned_on_validation", result.selected_threshold, result.validation_tuned_metrics),
            ("test", "tuned_on_validation", result.selected_threshold, result.test_tuned_metrics),
        )
        for split_name, threshold_mode, threshold_value, metrics in metric_sets:
            row = {
                "model": model_name,
                "split": split_name,
                "threshold_mode": threshold_mode,
                "threshold": threshold_value,
            }
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def get_feature_importance(result: TrainedModelResult) -> pd.DataFrame | None:
    pipeline = result.pipeline
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importance = np.abs(np.asarray(model.coef_)).ravel()
    else:
        return None

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return importance_df


def build_baseline_values(train_df: pd.DataFrame, config: ExperimentConfig) -> dict[str, object]:
    baseline_values: dict[str, object] = {}
    for column in config.feature_columns:
        series = train_df[column]
        if column in config.binary_columns:
            baseline_values[column] = int(series.mode(dropna=True).iloc[0])
        elif column in ("sex", "hacohort"):
            baseline_values[column] = str(series.mode(dropna=True).iloc[0])
        else:
            baseline_values[column] = float(series.median(skipna=True))
    return baseline_values


def run_group_ablation(
    result: TrainedModelResult,
    X_reference: pd.DataFrame,
    y_reference: pd.Series,
    baseline_values: dict[str, object],
) -> pd.DataFrame:
    baseline_auroc = roc_auc_score(y_reference, result.test_probabilities[: len(y_reference)])
    rows = []

    for group_name, columns in FEATURE_GROUPS.items():
        ablated = X_reference.copy()
        for column in columns:
            if column in ablated.columns:
                ablated[column] = baseline_values[column]
        ablated_probabilities = result.pipeline.predict_proba(ablated)[:, 1]
        ablated_auroc = roc_auc_score(y_reference, ablated_probabilities)
        rows.append(
            {
                "group": group_name,
                "ablated_roc_auc": float(ablated_auroc),
                "roc_auc_drop": float(baseline_auroc - ablated_auroc),
            }
        )

    return pd.DataFrame(rows).sort_values("roc_auc_drop", ascending=False).reset_index(drop=True)


def build_risk_dispersion_table(fi_values: pd.Series, probabilities: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"fi": fi_values.to_numpy(), "predicted_risk": probabilities})
    bins = np.arange(0.0, 1.05, 0.05)
    frame["fi_band"] = pd.cut(frame["fi"], bins=bins, include_lowest=True, right=False)
    summary = (
        frame.groupby("fi_band", observed=False)["predicted_risk"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    summary["fi_band"] = summary["fi_band"].astype(str)
    return summary


def build_subgroup_metrics_frame(
    results: dict[str, TrainedModelResult],
    subgroup_values: pd.Series,
    y_true: pd.Series,
) -> pd.DataFrame:
    rows = []
    subgroup_series = subgroup_values.reset_index(drop=True)
    y_series = y_true.reset_index(drop=True)

    for model_name, result in results.items():
        metric_sets = (
            ("default_0.5", 0.5, result.test_probabilities),
            ("tuned_on_validation", result.selected_threshold, result.test_probabilities),
        )
        for subgroup in sorted(subgroup_series.dropna().unique()):
            mask = subgroup_series == subgroup
            subgroup_y = y_series[mask]
            if subgroup_y.empty or subgroup_y.nunique() < 2:
                continue
            for threshold_mode, threshold_value, probabilities in metric_sets:
                subgroup_probabilities = probabilities[mask.to_numpy()]
                metrics = evaluate_predictions(
                    y_true=subgroup_y,
                    probabilities=subgroup_probabilities,
                    threshold=threshold_value,
                )
                row = {
                    "model": model_name,
                    "subgroup": subgroup,
                    "threshold_mode": threshold_mode,
                    "threshold": threshold_value,
                    "rows": int(mask.sum()),
                    "positive_rate": float(subgroup_y.mean()),
                }
                row.update(metrics)
                rows.append(row)

    return pd.DataFrame(rows)
