from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from hrs_aging.artifacts import build_baseline_profiles, build_numeric_ranges, save_model_pipeline
from hrs_aging.config import ExperimentConfig
from hrs_aging.data import load_modeling_frame, make_splits
from hrs_aging.modeling import (
    build_risk_dispersion_table,
    build_subgroup_metrics_frame,
    fit_models,
    get_feature_importance,
    results_to_metrics_frame,
    run_group_ablation,
)
from hrs_aging.reporting import (
    ensure_output_dir,
    plot_ablation,
    plot_calibration,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_subgroup_comparison,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HRS frailty worsening experiment.")
    parser.add_argument("--data-path", default="HRS_Data/hrs_rand_preproc.csv")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--split-strategy", choices=["grouped_random", "temporal"], default="grouped_random")
    parser.add_argument("--target-mode", choices=["rapid_worsening", "transition_to_frailty"], default="rapid_worsening")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def build_output_dir(output_dir_arg: str | None) -> Path:
    if output_dir_arg:
        return ROOT / output_dir_arg
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT / "results" / f"run_{timestamp}"


def main() -> None:
    args = parse_args()
    output_dir = build_output_dir(args.output_dir)
    ensure_output_dir(output_dir)

    config = ExperimentConfig(
        data_path=ROOT / args.data_path,
        output_dir=output_dir,
        split_strategy=args.split_strategy,
        target_mode=args.target_mode,
        positive_label=args.target_mode,
        sample_rows=args.sample_rows,
        random_state=args.random_state,
    )

    df = load_modeling_frame(config)
    splits = make_splits(df, config)
    split_summary = splits.summary(config.positive_label)

    results = fit_models(splits, config)
    if not results:
        raise RuntimeError("No models were trained. Check the configured model list and environment.")

    test_predictions_df = splits.test_df[["id", "sex", "fi", config.positive_label]].copy()
    for model_name, result in results.items():
        test_predictions_df[f"prob_{model_name}"] = result.test_probabilities
    test_predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    metrics_df = results_to_metrics_frame(results)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    save_json(split_summary, output_dir / "split_summary.json")
    save_json(config.to_dict(), output_dir / "config.json")

    best_model_name = (
        metrics_df[
            (metrics_df["split"] == "validation") & (metrics_df["threshold_mode"] == "default_0.5")
        ]
        .sort_values("roc_auc", ascending=False)
        .iloc[0]["model"]
    )
    best_result = results[best_model_name]

    for model_name, result in results.items():
        importance_df = get_feature_importance(result)
        if importance_df is not None:
            importance_df.head(30).to_csv(output_dir / f"feature_importance_{model_name}.csv", index=False)

    baseline_profiles = build_baseline_profiles(splits.train_df, config)
    baseline_values = baseline_profiles["all"]
    ablation_df = run_group_ablation(
        result=best_result,
        X_reference=splits.test_df[config.feature_columns],
        y_reference=splits.test_df[config.positive_label],
        baseline_values=baseline_values,
    )
    ablation_df.to_csv(output_dir / "best_model_group_ablation.csv", index=False)

    risk_dispersion_df = build_risk_dispersion_table(
        fi_values=splits.test_df["fi"],
        probabilities=best_result.test_probabilities,
    )
    risk_dispersion_df.to_csv(output_dir / "risk_dispersion_by_fi_band.csv", index=False)

    subgroup_metrics_df = build_subgroup_metrics_frame(
        results=results,
        subgroup_values=splits.test_df["sex"],
        y_true=splits.test_df[config.positive_label],
    )
    subgroup_metrics_df.to_csv(output_dir / "sex_subgroup_metrics.csv", index=False)

    save_model_pipeline(best_result, output_dir / "best_model.joblib")
    save_json(baseline_profiles, output_dir / "baseline_profiles.json")
    save_json(build_numeric_ranges(splits.train_df, config), output_dir / "numeric_ranges.json")

    plot_model_comparison(metrics_df, output_dir / "model_comparison.png")
    plot_roc_curves(results, splits.test_df[config.positive_label], output_dir / "roc_curves.png")
    plot_precision_recall_curves(results, splits.test_df[config.positive_label], output_dir / "pr_curves.png")
    plot_calibration(best_result, splits.test_df[config.positive_label], output_dir / "best_model_calibration.png")
    plot_ablation(ablation_df, output_dir / "best_model_ablation.png")
    plot_subgroup_comparison(subgroup_metrics_df, best_model_name, output_dir / "sex_subgroup_comparison.png")

    summary_payload = {
        "target_mode": config.target_mode,
        "best_model": best_model_name,
        "selected_threshold": best_result.selected_threshold,
        "validation_metrics": best_result.validation_metrics,
        "test_metrics": best_result.test_metrics,
        "validation_tuned_metrics": best_result.validation_tuned_metrics,
        "test_tuned_metrics": best_result.test_tuned_metrics,
    }
    save_json(summary_payload, output_dir / "summary.json")

    print("Run complete")
    print(f"Output directory: {output_dir}")
    print(f"Best validation model: {best_model_name}")
    print(f"Selected threshold: {best_result.selected_threshold:.3f}")
    print("Test metrics at threshold 0.5")
    print(pd.DataFrame([summary_payload["test_metrics"]], index=[best_model_name]).to_string())
    print("Test metrics at tuned threshold")
    print(pd.DataFrame([summary_payload["test_tuned_metrics"]], index=[best_model_name]).to_string())


if __name__ == "__main__":
    main()
