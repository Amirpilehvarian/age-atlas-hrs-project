from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ExperimentConfig


@dataclass
class DatasetSplits:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

    def summary(self, target_col: str) -> dict[str, dict[str, float]]:
        def describe(df: pd.DataFrame) -> dict[str, float]:
            return {
                "rows": int(len(df)),
                "unique_ids": int(df["id"].nunique()),
                "positive_rate": float(df[target_col].mean()),
                "year_min": int(df["year"].min()),
                "year_max": int(df["year"].max()),
            }

        return {
            "train": describe(self.train_df),
            "validation": describe(self.val_df),
            "test": describe(self.test_df),
        }


def load_modeling_frame(config: ExperimentConfig) -> pd.DataFrame:
    df = pd.read_csv(config.data_path, usecols=config.required_columns)
    df = df[df["age"] >= config.min_age].copy()
    df = df[df["fi_next"].notna()].copy()
    df["delta_fi"] = df["fi_next"] - df["fi"]

    if config.target_mode == "rapid_worsening":
        df[config.positive_label] = (df["delta_fi"] >= config.target_threshold).astype(int)
    elif config.target_mode == "transition_to_frailty":
        df = df[df["fi"] < 0.25].copy()
        df[config.positive_label] = (df["fi_next"] >= 0.25).astype(int)
    else:
        raise ValueError(f"Unsupported target mode: {config.target_mode}")

    df["hacohort"] = df["hacohort"].astype("Int64").astype(str)
    return df.reset_index(drop=True)


def subsample_by_group(df: pd.DataFrame, max_rows: int, random_state: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    chosen_ids = []
    row_total = 0
    unique_ids = df["id"].drop_duplicates().to_numpy()
    shuffled_ids = rng.permutation(unique_ids)

    for participant_id in shuffled_ids:
        participant_rows = int((df["id"] == participant_id).sum())
        chosen_ids.append(participant_id)
        row_total += participant_rows
        if row_total >= max_rows:
            break

    sampled = df[df["id"].isin(chosen_ids)].copy()
    return sampled.reset_index(drop=True)


def make_splits(df: pd.DataFrame, config: ExperimentConfig) -> DatasetSplits:
    if config.sample_rows is not None and config.sample_rows < len(df):
        df = subsample_by_group(df, max_rows=config.sample_rows, random_state=config.random_state)

    if config.split_strategy == "grouped_random":
        return _make_grouped_random_splits(df, config)
    if config.split_strategy == "temporal":
        return _make_temporal_splits(df, config)
    raise ValueError(f"Unsupported split strategy: {config.split_strategy}")


def _make_grouped_random_splits(df: pd.DataFrame, config: ExperimentConfig) -> DatasetSplits:
    unique_ids = df["id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(config.random_state)
    shuffled_ids = rng.permutation(unique_ids)

    train_cut = int(len(shuffled_ids) * config.train_size)
    val_cut = int(len(shuffled_ids) * (config.train_size + config.val_size))

    train_ids = set(shuffled_ids[:train_cut])
    val_ids = set(shuffled_ids[train_cut:val_cut])
    test_ids = set(shuffled_ids[val_cut:])

    train_df = df[df["id"].isin(train_ids)].copy()
    val_df = df[df["id"].isin(val_ids)].copy()
    test_df = df[df["id"].isin(test_ids)].copy()

    return DatasetSplits(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
    )


def _make_temporal_splits(df: pd.DataFrame, config: ExperimentConfig) -> DatasetSplits:
    train_df = df[df["year"] <= config.temporal_train_end_year].copy()
    val_df = df[df["year"] == config.temporal_val_year].copy()
    test_df = df[df["year"] == config.temporal_test_year].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty partition. Check the year settings.")

    return DatasetSplits(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
    )
