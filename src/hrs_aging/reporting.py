from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .modeling import TrainedModelResult


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def plot_model_comparison(metrics_df: pd.DataFrame, path: Path) -> None:
    test_metrics = metrics_df[
        (metrics_df["split"] == "test") & (metrics_df["threshold_mode"] == "default_0.5")
    ].copy()
    test_metrics = test_metrics.sort_values("roc_auc", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(test_metrics["model"], test_metrics["roc_auc"], color="#3567a3")
    axes[0].set_title("Test AUROC by Model")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(test_metrics["model"], test_metrics["average_precision"], color="#c75d2c")
    axes[1].set_title("Test Average Precision by Model")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(results: dict[str, TrainedModelResult], y_true: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, result in results.items():
        fpr, tpr, _ = roc_curve(y_true, result.test_probabilities)
        ax.plot(fpr, tpr, label=model_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Test Set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curves(results: dict[str, TrainedModelResult], y_true: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, result in results.items():
        precision, recall, _ = precision_recall_curve(y_true, result.test_probabilities)
        ax.plot(recall, precision, label=model_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves on Test Set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(result: TrainedModelResult, y_true: pd.Series, path: Path) -> None:
    prob_true, prob_pred = calibration_curve(y_true, result.test_probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=result.name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(f"Calibration Curve: {result.name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(ablation_df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = ablation_df.sort_values("roc_auc_drop", ascending=True)
    ax.barh(plot_df["group"], plot_df["roc_auc_drop"], color="#4f8f76")
    ax.set_xlabel("AUROC Drop After Ablation")
    ax.set_title("Feature Group Ablation")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_subgroup_comparison(subgroup_df: pd.DataFrame, model_name: str, path: Path) -> None:
    plot_df = subgroup_df[
        (subgroup_df["model"] == model_name) & (subgroup_df["threshold_mode"] == "tuned_on_validation")
    ].copy()
    if plot_df.empty:
        return

    plot_df = plot_df.sort_values("subgroup")
    metrics = ["roc_auc", "average_precision", "recall", "precision", "f1"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4))

    for ax, metric in zip(axes, metrics):
        ax.bar(plot_df["subgroup"], plot_df[metric], color=["#4b7bec", "#eb3b5a"][: len(plot_df)])
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylim(0.0, 1.0)

    fig.suptitle(f"Sex-Stratified Test Metrics: {model_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
