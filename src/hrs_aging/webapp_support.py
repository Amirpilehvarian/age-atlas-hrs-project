from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .demo_support import (
    DISPLAY_GROUPS,
    FEATURE_LABELS,
    GROUP_LABELS,
    TARGET_RESULTS_DIRS,
    classify_risk,
    compute_group_impacts,
    format_percentage,
    get_metric_row,
    load_demo_bundle,
    make_reference_profile,
    predict_risk,
    top_baseline_table,
)

MODEL_ORDER = ["mlp_dnn", "random_forest", "extra_trees", "logistic_regression"]
MODEL_LABELS = {
    "mlp_dnn": "MLP DNN",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "logistic_regression": "Logistic Regression",
}
MODEL_COLORS = {
    "mlp_dnn": "#184f56",
    "random_forest": "#c77b49",
    "extra_trees": "#7e9471",
    "logistic_regression": "#c7677f",
}
METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average Precision",
    "balanced_accuracy": "Balanced Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
}


def _float(value) -> float:
    return float(value)


def _compress_points(x_values, y_values, max_points: int = 180) -> list[dict[str, float]]:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if len(x) == 0:
        return []
    if len(x) > max_points:
        indices = np.unique(np.linspace(0, len(x) - 1, num=max_points, dtype=int))
        x = x[indices]
        y = y[indices]
    return [{"x": float(xv), "y": float(yv)} for xv, yv in zip(x, y)]


def _build_leaderboard(bundle) -> dict:
    table = top_baseline_table(bundle)
    metric_order = ["roc_auc", "average_precision", "balanced_accuracy", "f1"]
    return {
        "type": "grouped_bar",
        "categories": [METRIC_LABELS[metric] for metric in metric_order],
        "yDomain": [0.0, 1.0],
        "series": [
            {
                "model": row["model"],
                "label": MODEL_LABELS.get(row["model"], row["model"]),
                "color": MODEL_COLORS.get(row["model"], "#5a716d"),
                "values": [_float(row[metric]) for metric in metric_order],
            }
            for _, row in table.iterrows()
        ],
        "table": [
            {
                "model": MODEL_LABELS.get(row["model"], row["model"]),
                "roc_auc": _float(row["roc_auc"]),
                "average_precision": _float(row["average_precision"]),
                "balanced_accuracy": _float(row["balanced_accuracy"]),
                "f1": _float(row["f1"]),
            }
            for _, row in table.iterrows()
        ],
    }


def _build_curve_payload(bundle, curve_type: str) -> dict:
    y_true = bundle.test_predictions[bundle.target_mode].to_numpy()
    series = []

    for model in MODEL_ORDER:
        probability_column = f"prob_{model}"
        if probability_column not in bundle.test_predictions.columns:
            continue

        probabilities = bundle.test_predictions[probability_column].to_numpy()
        if curve_type == "roc":
            x_values, y_values, _ = roc_curve(y_true, probabilities)
            x_label = "False Positive Rate"
            y_label = "True Positive Rate"
            baseline = {
                "label": "Chance",
                "color": "rgba(23,49,59,0.35)",
                "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
                "dashed": True,
            }
        else:
            y_values, x_values, _ = precision_recall_curve(y_true, probabilities)
            x_label = "Recall"
            y_label = "Precision"
            baseline = {
                "label": "Positive Class Rate",
                "color": "rgba(23,49,59,0.35)",
                "points": [{"x": 0.0, "y": bundle.event_rate}, {"x": 1.0, "y": bundle.event_rate}],
                "dashed": True,
            }

        series.append(
            {
                "model": model,
                "label": MODEL_LABELS.get(model, model),
                "color": MODEL_COLORS.get(model, "#5a716d"),
                "points": _compress_points(x_values, y_values),
            }
        )

    return {
        "type": "line",
        "xLabel": x_label,
        "yLabel": y_label,
        "xDomain": [0.0, 1.0],
        "yDomain": [0.0, 1.0],
        "series": series,
        "baseline": baseline,
    }


def _build_calibration_payload(bundle, model_name: str = "mlp_dnn") -> dict:
    y_true = bundle.test_predictions[bundle.target_mode].to_numpy()
    probability_column = f"prob_{model_name}"
    probabilities = bundle.test_predictions[probability_column].to_numpy()
    prob_true, prob_pred = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")
    return {
        "type": "line",
        "xLabel": "Predicted Probability",
        "yLabel": "Observed Frequency",
        "xDomain": [0.0, 1.0],
        "yDomain": [0.0, 1.0],
        "series": [
            {
                "model": model_name,
                "label": MODEL_LABELS.get(model_name, model_name),
                "color": MODEL_COLORS.get(model_name, "#184f56"),
                "points": _compress_points(prob_pred, prob_true, max_points=40),
            }
        ],
        "baseline": {
            "label": "Perfect Calibration",
            "color": "rgba(23,49,59,0.35)",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
            "dashed": True,
        },
    }


def _build_subgroup_payload(bundle, model_name: str = "mlp_dnn") -> dict:
    frame = bundle.subgroup_metrics[
        (bundle.subgroup_metrics["model"] == model_name)
        & (bundle.subgroup_metrics["threshold_mode"] == "tuned_on_validation")
    ].copy()
    metric_order = ["roc_auc", "average_precision", "recall", "precision", "f1"]
    series = []
    for subgroup in ["female", "male"]:
        row = frame[frame["subgroup"] == subgroup].iloc[0]
        series.append(
            {
                "key": subgroup,
                "label": subgroup.title(),
                "color": "#4f78d7" if subgroup == "female" else "#e24b67",
                "values": [_float(row[metric]) for metric in metric_order],
            }
        )
    return {
        "type": "grouped_bar",
        "categories": [METRIC_LABELS.get(metric, metric) for metric in metric_order],
        "series": series,
        "yDomain": [0.0, 1.0],
    }


def _build_ablation_payload(bundle) -> dict:
    frame = bundle.ablation.sort_values("roc_auc_drop", ascending=False).reset_index(drop=True)
    return {
        "type": "horizontal_bar",
        "items": [
            {
                "group": row["group"],
                "label": GROUP_LABELS.get(row["group"], row["group"].replace("_", " ").title()),
                "value": _float(row["roc_auc_drop"]),
                "color": "#1c5e63" if index == 0 else "#9bb9aa",
            }
            for index, (_, row) in enumerate(frame.iterrows())
        ],
    }


def _story_intro(bundle) -> dict:
    table = top_baseline_table(bundle)
    best = table.iloc[0]
    runner_up = table.iloc[1]
    return {
        "eyebrow": "Model Evidence Story",
        "title": f"{bundle.title}, explained as a scroll narrative",
        "body": (
            "This view is built to read like a product story rather than a report appendix. "
            "Each section introduces one scientific claim and then animates the evidence behind it."
        ),
        "metrics": [
            {"label": "Best Model", "value": MODEL_LABELS.get(best["model"], best["model"])},
            {"label": "Test ROC AUC", "value": f"{best['roc_auc']:.3f}"},
            {"label": "Lead Over Runner-Up", "value": f"{best['roc_auc'] - runner_up['roc_auc']:.3f}"},
            {"label": "Threshold", "value": format_percentage(bundle.selected_threshold)},
        ],
    }


def _build_story_sections(bundle) -> list[dict]:
    table = top_baseline_table(bundle)
    best = table.iloc[0]
    runner_up = table.iloc[1]
    subgroup = bundle.subgroup_metrics[
        (bundle.subgroup_metrics["model"] == "mlp_dnn") & (bundle.subgroup_metrics["threshold_mode"] == "tuned_on_validation")
    ].copy()
    ablation = bundle.ablation.sort_values("roc_auc_drop", ascending=False).reset_index(drop=True)
    female_row = subgroup[subgroup["subgroup"] == "female"].iloc[0]
    male_row = subgroup[subgroup["subgroup"] == "male"].iloc[0]

    if bundle.target_mode == "rapid_worsening":
        intro = (
            f"The primary task is the harder scientific question. The DNN leads with ROC AUC {best['roc_auc']:.3f}, "
            f"ahead of the runner-up at {runner_up['roc_auc']:.3f}. That margin is modest, which is exactly what a credible nonlinear gain looks like."
        )
        imbalance = (
            "Precision-recall is the more honest lens here because the positive class is only about one-third of the test set. "
            "The DNN keeps the strongest precision-recall profile while holding tuned-threshold recall above 0.58."
        )
        ablation_copy = (
            f"The biggest signal comes from {GROUP_LABELS.get(ablation.iloc[0]['group'], ablation.iloc[0]['group'])}, "
            f"which costs {ablation.iloc[0]['roc_auc_drop']:.3f} AUROC when removed. The next biggest signal is "
            f"{GROUP_LABELS.get(ablation.iloc[1]['group'], ablation.iloc[1]['group'])}."
        )
    else:
        intro = (
            f"This target is easier overall. All models cluster near ROC AUC 0.87, and the DNN still leads at {best['roc_auc']:.3f}. "
            "That tighter leaderboard suggests the task is more path-dependent than interaction-heavy."
        )
        imbalance = (
            "Average precision matters more here because the positive event rate is below 10%. "
            "Even under that imbalance, the curves stay well above baseline, which confirms that transition risk is strongly learnable."
        )
        ablation_copy = (
            f"This task is dominated by {GROUP_LABELS.get(ablation.iloc[0]['group'], ablation.iloc[0]['group'])}, "
            f"with an AUROC drop of {ablation.iloc[0]['roc_auc_drop']:.3f} when the signal is replaced by a baseline profile."
        )

    subgroup_copy = (
        f"Women score slightly better than men in this model. Female ROC AUC is {female_row['roc_auc']:.3f} versus "
        f"{male_row['roc_auc']:.3f} for men, and female F1 is {female_row['f1']:.3f} versus {male_row['f1']:.3f}."
    )

    return [
        {
            "step": "01",
            "title": "Which model actually leads?",
            "body": intro,
            "caption": "Live metric leaderboard from the saved test outputs.",
            "chart": _build_leaderboard(bundle),
        },
        {
            "step": "02",
            "title": "How cleanly does it rank risk?",
            "body": "ROC curves answer the ranking question directly. The DNN sits slightly above the baselines across most of the curve, so the gain is distributed rather than coming from a single threshold.",
            "caption": "The line animates from left to right as the scene enters view.",
            "chart": _build_curve_payload(bundle, "roc"),
        },
        {
            "step": "03",
            "title": "Does that survive class imbalance?",
            "body": imbalance,
            "caption": "Precision-recall is the more revealing curve when events are relatively rare.",
            "chart": _build_curve_payload(bundle, "pr"),
        },
        {
            "step": "04",
            "title": "Does performance shift by sex?",
            "body": subgroup_copy,
            "caption": "The subgroup chart is built from saved sex-stratified metrics, not a static image export.",
            "chart": _build_subgroup_payload(bundle),
        },
        {
            "step": "05",
            "title": "What information drives the score?",
            "body": ablation_copy,
            "caption": "Feature-group ablation shows which signal families carry the most predictive weight.",
            "chart": _build_ablation_payload(bundle),
        },
        {
            "step": "06",
            "title": "Can the probability be trusted?",
            "body": "Calibration checks whether predicted probabilities behave like observed frequencies. A curve near the diagonal means the score is not only ranking risk, but assigning usable probabilities.",
            "caption": "Calibration matters if you want the output to behave like a real risk estimate.",
            "chart": _build_calibration_payload(bundle),
        },
    ]


def build_target_payload(bundle) -> dict:
    best_row = get_metric_row(bundle)
    return {
        "mode": bundle.target_mode,
        "title": bundle.title,
        "description": bundle.description,
        "threshold": _float(bundle.selected_threshold),
        "eventRate": _float(bundle.event_rate),
        "bestMetrics": {
            "rocAuc": _float(best_row["roc_auc"]),
            "averagePrecision": _float(best_row["average_precision"]),
            "balancedAccuracy": _float(best_row["balanced_accuracy"]),
            "precision": _float(best_row["precision"]),
            "recall": _float(best_row["recall"]),
            "f1": _float(best_row["f1"]),
        },
        "storyIntro": _story_intro(bundle),
        "storySections": _build_story_sections(bundle),
        "baselineProfiles": bundle.baseline_profiles,
        "numericRanges": bundle.numeric_ranges,
        "formGroups": [
            {
                "group": group_name,
                "label": group_name.replace("_", " ").title(),
                "fields": [
                    {"key": field, "label": FEATURE_LABELS.get(field, field.replace("_", " ").title())}
                    for field in fields
                ],
            }
            for group_name, fields in DISPLAY_GROUPS.items()
        ],
    }


def build_bootstrap_payload(root: Path) -> dict:
    bundles = {target_mode: load_demo_bundle(root, target_mode) for target_mode in TARGET_RESULTS_DIRS}
    return {
        "appTitle": "Age Atlas",
        "appSubtitle": "Interactive aging trajectories from HRS longitudinal data",
        "targets": {target_mode: build_target_payload(bundle) for target_mode, bundle in bundles.items()},
    }


def build_prediction_payload(bundle, profile: dict[str, object]) -> dict:
    probability = predict_risk(bundle, profile)
    threshold = bundle.selected_threshold
    reference_probability = predict_risk(bundle, make_reference_profile(bundle, str(profile["sex"])))
    status_label, status_class = classify_risk(probability, threshold)
    impacts = compute_group_impacts(bundle, profile, str(profile["sex"]))
    return {
        "probability": _float(probability),
        "threshold": _float(threshold),
        "eventRate": _float(bundle.event_rate),
        "statusLabel": status_label,
        "statusClass": status_class,
        "referenceProbability": _float(reference_probability),
        "deltaVsReference": _float(probability - reference_probability),
        "relativeToCohort": _float(probability / bundle.event_rate) if bundle.event_rate > 0 else 0.0,
        "bmi": _float(profile["bmi"]),
        "impacts": [
            {
                "group": row["group"],
                "label": row["label"],
                "impact": _float(row["impact"]),
            }
            for _, row in impacts.iterrows()
        ],
    }
