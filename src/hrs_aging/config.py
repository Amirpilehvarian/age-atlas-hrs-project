from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

CURRENT_DEFICIT_COLUMNS = [
    "nhmliv",
    "shlt",
    "hibpe",
    "diabe",
    "cancre",
    "lunge",
    "hearte",
    "stroke",
    "arthre",
    "walksa",
    "walk1a",
    "chaira",
    "climsa",
    "clim1a",
    "stoopa",
    "armsa",
    "pusha",
    "lifta",
    "dimea",
    "dressa",
    "dressh",
    "walkra",
    "walkre",
    "walkrh",
    "batha",
    "bathh",
    "eata",
    "eath",
    "beda",
    "bede",
    "bedh",
    "toilta",
    "toilth",
    "shopa",
    "phonea",
    "moneya",
    "hosp",
    "nrshom",
    "outpt",
    "homcar",
    "spcfac",
]

NUMERIC_COLUMNS = [
    "age",
    "height",
    "weight",
    "bmi",
    "fi",
    "fi_prev",
    "fi_prev_prev",
    "age_prev",
    "age_prev_prev",
    "weight_prev",
]

CATEGORICAL_COLUMNS = ["sex", "hacohort"]

FEATURE_GROUPS = {
    "demographics_body": ["age", "height", "weight", "bmi", "sex", "hacohort"],
    "frailty_history": ["fi", "fi_prev", "fi_prev_prev", "age_prev", "age_prev_prev", "weight_prev"],
    "chronic_disease": ["hibpe", "diabe", "cancre", "lunge", "hearte", "stroke", "arthre"],
    "mobility": ["walksa", "walk1a", "chaira", "climsa", "clim1a", "stoopa", "armsa", "pusha", "lifta", "dimea"],
    "adl_iadl": [
        "dressa",
        "dressh",
        "walkra",
        "walkre",
        "walkrh",
        "batha",
        "bathh",
        "eata",
        "eath",
        "beda",
        "bede",
        "bedh",
        "toilta",
        "toilth",
        "shopa",
        "phonea",
        "moneya",
    ],
    "self_rated_and_care": ["nhmliv", "shlt", "hosp", "nrshom", "outpt", "homcar", "spcfac"],
}

DEFAULT_MODELS = ("logistic_regression", "random_forest", "extra_trees", "mlp_dnn")
TARGET_MODES = ("rapid_worsening", "transition_to_frailty")


@dataclass
class ExperimentConfig:
    data_path: Path = Path("HRS_Data/hrs_rand_preproc.csv")
    output_dir: Path = Path("results/default")
    min_age: int = 50
    target_threshold: float = 0.03
    target_mode: str = "rapid_worsening"
    positive_label: str = "rapid_worsening"
    random_state: int = 42
    train_size: float = 0.70
    val_size: float = 0.15
    split_strategy: str = "grouped_random"
    temporal_train_end_year: int = 2014
    temporal_val_year: int = 2016
    temporal_test_year: int = 2018
    sample_rows: int | None = None
    model_names: tuple[str, ...] = DEFAULT_MODELS
    threshold_selection_metric: str = "balanced_accuracy"

    @property
    def binary_columns(self) -> list[str]:
        return CURRENT_DEFICIT_COLUMNS.copy()

    @property
    def numeric_columns(self) -> list[str]:
        return NUMERIC_COLUMNS.copy()

    @property
    def categorical_columns(self) -> list[str]:
        return CATEGORICAL_COLUMNS.copy()

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_columns + self.categorical_columns + self.binary_columns

    @property
    def required_columns(self) -> list[str]:
        return ["id", "year", "fi_next"] + self.feature_columns

    @property
    def test_size(self) -> float:
        return 1.0 - self.train_size - self.val_size

    @property
    def experiment_name(self) -> str:
        return self.target_mode

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["data_path"] = str(self.data_path)
        payload["output_dir"] = str(self.output_dir)
        payload["binary_columns"] = self.binary_columns
        payload["feature_columns"] = self.feature_columns
        payload["feature_groups"] = FEATURE_GROUPS
        return payload
