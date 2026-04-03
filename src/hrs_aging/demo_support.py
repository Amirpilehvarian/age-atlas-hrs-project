from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import load_model_pipeline
from .config import FEATURE_GROUPS


TARGET_RESULTS_DIRS = {
    "rapid_worsening": "results/rapid_worsening_final",
    "transition_to_frailty": "results/transition_to_frailty_final",
}

TARGET_TITLES = {
    "rapid_worsening": "Rapid Frailty Worsening",
    "transition_to_frailty": "Transition to Frailty",
}

TARGET_DESCRIPTIONS = {
    "rapid_worsening": "Predicts whether frailty index will rise by at least 0.03 at the next HRS wave.",
    "transition_to_frailty": "Predicts whether a currently non-frail adult will cross into frailty by the next HRS wave.",
}

FEATURE_LABELS = {
    "age": "Age",
    "height": "Height",
    "weight": "Weight",
    "bmi": "Body Mass Index",
    "fi": "Current Frailty Index",
    "fi_prev": "Frailty Index, Prior Wave",
    "fi_prev_prev": "Frailty Index, Two Waves Back",
    "hibpe": "Hypertension history",
    "diabe": "Diabetes history",
    "hearte": "Heart disease history",
    "stroke": "Stroke history",
    "arthre": "Arthritis history",
    "lunge": "Lung disease history",
    "walksa": "Difficulty walking several blocks",
    "chaira": "Difficulty getting up from a chair",
    "climsa": "Difficulty climbing stairs",
    "armsa": "Difficulty lifting arms",
    "lifta": "Difficulty lifting objects",
    "dressa": "Difficulty dressing",
    "batha": "Difficulty bathing",
    "shopa": "Difficulty shopping",
    "moneya": "Difficulty managing money",
    "shlt": "Poor self-rated health",
    "hosp": "Recent hospitalization",
    "outpt": "Outpatient care use",
    "homcar": "Home care use",
    "nrshom": "Nursing home stay",
    "spcfac": "Special facility use",
    "nhmliv": "Lives in nursing home",
}

DISPLAY_GROUPS = {
    "health_conditions": ["shlt", "hibpe", "diabe", "hearte", "stroke", "arthre", "lunge"],
    "mobility_function": ["walksa", "chaira", "climsa", "armsa", "lifta", "dressa", "batha", "shopa", "moneya"],
    "care_context": ["hosp", "outpt", "homcar", "nrshom", "spcfac", "nhmliv"],
}

GROUP_LABELS = {
    "demographics_body": "Demographics + Body",
    "frailty_history": "Frailty History",
    "chronic_disease": "Chronic Disease",
    "mobility": "Mobility",
    "adl_iadl": "Daily Function",
    "self_rated_and_care": "Self-Rated Health + Care",
}


@dataclass
class DemoBundle:
    target_mode: str
    title: str
    description: str
    results_dir: Path
    pipeline: object
    summary: dict
    config: dict
    metrics: pd.DataFrame
    split_summary: dict
    test_predictions: pd.DataFrame
    ablation: pd.DataFrame
    subgroup_metrics: pd.DataFrame
    baseline_profiles: dict[str, dict[str, object]]
    numeric_ranges: dict[str, dict[str, float]]

    @property
    def selected_threshold(self) -> float:
        return float(self.summary["selected_threshold"])

    @property
    def feature_columns(self) -> list[str]:
        return list(self.config["feature_columns"])

    @property
    def event_rate(self) -> float:
        return float(self.split_summary["test"]["positive_rate"])


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_demo_bundle(root: Path, target_mode: str) -> DemoBundle:
    results_dir = root / TARGET_RESULTS_DIRS[target_mode]
    return DemoBundle(
        target_mode=target_mode,
        title=TARGET_TITLES[target_mode],
        description=TARGET_DESCRIPTIONS[target_mode],
        results_dir=results_dir,
        pipeline=load_model_pipeline(results_dir / "best_model.joblib"),
        summary=_load_json(results_dir / "summary.json"),
        config=_load_json(results_dir / "config.json"),
        metrics=pd.read_csv(results_dir / "metrics.csv"),
        split_summary=_load_json(results_dir / "split_summary.json"),
        test_predictions=pd.read_csv(results_dir / "test_predictions.csv"),
        ablation=pd.read_csv(results_dir / "best_model_group_ablation.csv"),
        subgroup_metrics=pd.read_csv(results_dir / "sex_subgroup_metrics.csv"),
        baseline_profiles=_load_json(results_dir / "baseline_profiles.json"),
        numeric_ranges=_load_json(results_dir / "numeric_ranges.json"),
    )


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def build_profile_frame(bundle: DemoBundle, profile: dict[str, object]) -> pd.DataFrame:
    row = {}
    for column in bundle.feature_columns:
        if column in profile:
            row[column] = profile[column]
        else:
            row[column] = bundle.baseline_profiles["all"][column]
    return pd.DataFrame([row], columns=bundle.feature_columns)


def predict_risk(bundle: DemoBundle, profile: dict[str, object]) -> float:
    frame = build_profile_frame(bundle, profile)
    probability = bundle.pipeline.predict_proba(frame)[:, 1][0]
    return float(probability)


def classify_risk(probability: float, threshold: float) -> tuple[str, str]:
    if probability < threshold * 0.75:
        return "Low", "risk-low"
    if probability < threshold:
        return "Watch", "risk-watch"
    if probability < min(0.99, threshold * 1.35):
        return "Elevated", "risk-elevated"
    return "High", "risk-high"


def make_reference_profile(bundle: DemoBundle, sex: str) -> dict[str, object]:
    if sex in bundle.baseline_profiles:
        return dict(bundle.baseline_profiles[sex])
    return dict(bundle.baseline_profiles["all"])


def compute_group_impacts(bundle: DemoBundle, profile: dict[str, object], sex: str) -> pd.DataFrame:
    reference_profile = make_reference_profile(bundle, sex)
    base_probability = predict_risk(bundle, profile)
    rows = []

    for group_name, columns in FEATURE_GROUPS.items():
        adjusted = dict(profile)
        for column in columns:
            if column in adjusted:
                adjusted[column] = reference_profile[column]
        adjusted_probability = predict_risk(bundle, adjusted)
        rows.append(
            {
                "group": group_name,
                "label": GROUP_LABELS.get(group_name, group_name.replace("_", " ").title()),
                "impact": float(base_probability - adjusted_probability),
            }
        )

    impact_df = pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)
    return impact_df


def get_metric_row(bundle: DemoBundle, model_name: str = "mlp_dnn", split: str = "test", threshold_mode: str = "tuned_on_validation") -> pd.Series:
    row = bundle.metrics[
        (bundle.metrics["model"] == model_name)
        & (bundle.metrics["split"] == split)
        & (bundle.metrics["threshold_mode"] == threshold_mode)
    ]
    return row.iloc[0]


def human_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def format_percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def top_baseline_table(bundle: DemoBundle) -> pd.DataFrame:
    table = bundle.metrics[
        (bundle.metrics["split"] == "test") & (bundle.metrics["threshold_mode"] == "tuned_on_validation")
    ][["model", "roc_auc", "average_precision", "balanced_accuracy", "f1"]].copy()
    return table.sort_values("roc_auc", ascending=False).reset_index(drop=True)


def profile_to_task_features(
    bundle: DemoBundle,
    sex: str,
    age: float,
    height_cm: float,
    weight_kg: float,
    fi: float,
    fi_prev: float,
    fi_prev_prev: float,
    selected_binary: dict[str, int],
    previous_weight_kg: float | None = None,
) -> dict[str, object]:
    profile = make_reference_profile(bundle, sex)
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)

    profile.update(
        {
            "sex": sex,
            "age": float(age),
            "height": float(height_m),
            "weight": float(weight_kg),
            "bmi": float(bmi),
            "fi": float(fi),
            "fi_prev": float(fi_prev),
            "fi_prev_prev": float(fi_prev_prev),
            "age_prev": float(max(bundle.config.get("min_age", 50), age - 2.0)),
            "age_prev_prev": float(max(bundle.config.get("min_age", 50), age - 4.0)),
            "weight_prev": float(previous_weight_kg if previous_weight_kg is not None else weight_kg),
        }
    )

    for key, value in selected_binary.items():
        profile[key] = int(value)

    return profile
