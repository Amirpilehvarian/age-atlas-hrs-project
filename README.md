# HRS Aging Trajectory Project

This project predicts near-term frailty worsening in older adults using the Health and Retirement Study (HRS) and compares classical models against a deep-neural-network-style multilayer perceptron (MLP).

## Main question

Can two people with the same current frailty index still have different short-term aging risk because their deficit profiles differ?

## Target

The main target is:

`rapid_worsening = 1 if fi_next - fi >= 0.03 else 0`

The modeling cohort uses:

- `age >= 50`
- non-missing `fi_next`

## Models

- Logistic regression
- Random forest
- Extra trees
- Multilayer perceptron (`MLPClassifier`) as the DNN-flavored model

## Project layout

- [HRS_Data](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/HRS_Data): preprocessed HRS files
- [Proposal](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/Proposal): proposal source and PDF
- [src/hrs_aging](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/src/hrs_aging): reusable training code
- [scripts/run_experiment.py](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/scripts/run_experiment.py): runnable experiment entry point
- [results](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/results): generated metrics, figures, and summaries

## Data note

The public project repo excludes the HRS analysis tables in `HRS_Data/*.csv`. Those files are not redistributed through GitHub. The repository keeps the full code, report, proposal, final result artifacts, and web app, but anyone reproducing the project needs their own authorized copy of the HRS-derived input data in the expected local paths.

## Run

From the project root:

```bash
python3 scripts/run_experiment.py --target-mode rapid_worsening --output-dir results/rapid_worsening_final
```

For a faster smoke test:

```bash
python3 scripts/run_experiment.py --target-mode rapid_worsening --output-dir results/smoke_test --sample-rows 30000
```

For the secondary task:

```bash
python3 scripts/run_experiment.py --target-mode transition_to_frailty --output-dir results/transition_to_frailty_final
```

## Outputs

Each run writes:

- `metrics.csv`
- `split_summary.json`
- `config.json`
- `risk_dispersion_by_fi_band.csv`
- `best_model_group_ablation.csv`
- `sex_subgroup_metrics.csv`
- `feature_importance_<model>.csv`
- figures for model comparison, ROC, PR, calibration, and ablation

## Final deliverables

- Final primary-task results: [results/rapid_worsening_final](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/results/rapid_worsening_final)
- Final secondary-task results: [results/transition_to_frailty_final](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/results/transition_to_frailty_final)
- Final report source: [Report/hrs_project_report.tex](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/Report/hrs_project_report.tex)
- Final compiled report: [Report/hrs_project_report.pdf](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/Report/hrs_project_report.pdf)

## Web App

The primary demo is now a standalone Flask web app with a custom frontend at [webapp/app.py](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/webapp/app.py).

Launch it from the project root with:

```bash
python3 scripts/run_webapp.py
```

Then open `http://127.0.0.1:8000`.

The web app loads the serialized best-model artifacts from:

- [results/rapid_worsening_final](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/results/rapid_worsening_final)
- [results/transition_to_frailty_final](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/results/transition_to_frailty_final)

It includes:

- live risk scoring for both project targets
- a scroll-driven evidence story with animated charts built from saved test predictions and metrics
- a modern risk studio with editable profile controls and live model inference
- dynamic subgroup, ablation, ROC, PR, and calibration figures rendered in the browser
- a download button for the final report PDF

## Legacy Demo

The earlier Streamlit prototype is still available at [demo/app.py](/Users/amirhosseinpilehvarian/Documents/Courses/ML_5250/Project/demo/app.py).

Launch it from the project root with:

```bash
python3 -m streamlit run demo/app.py --server.fileWatcherType none
```
