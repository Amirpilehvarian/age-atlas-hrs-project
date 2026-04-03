from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import ExperimentConfig
from .modeling import TrainedModelResult


def save_model_pipeline(result: TrainedModelResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipeline, path, compress=3)


def load_model_pipeline(path: Path):
    return joblib.load(path)


def build_baseline_profiles(train_df: pd.DataFrame, config: ExperimentConfig) -> dict[str, dict[str, object]]:
    profiles: dict[str, dict[str, object]] = {}

    for label, subset in (
        ("all", train_df),
        ("female", train_df[train_df["sex"] == "female"]),
        ("male", train_df[train_df["sex"] == "male"]),
    ):
        reference_df = subset if not subset.empty else train_df
        profiles[label] = {}
        for column in config.feature_columns:
            series = reference_df[column]
            if column in config.binary_columns:
                profiles[label][column] = int(series.mode(dropna=True).iloc[0])
            elif column in config.categorical_columns:
                profiles[label][column] = str(series.mode(dropna=True).iloc[0])
            else:
                profiles[label][column] = float(series.median(skipna=True))

    return profiles


def build_numeric_ranges(train_df: pd.DataFrame, config: ExperimentConfig) -> dict[str, dict[str, float]]:
    ranges: dict[str, dict[str, float]] = {}
    for column in config.numeric_columns:
        series = train_df[column].dropna()
        if series.empty:
            continue
        ranges[column] = {
            "min": float(series.min()),
            "p05": float(series.quantile(0.05)),
            "median": float(series.quantile(0.50)),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
        }
    return ranges
