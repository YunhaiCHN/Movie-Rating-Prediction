"""Shared data loading, validation splitting, and alignment helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


RATING_COLUMNS = ["user_id", "item_id", "day", "rating"]
QUERY_COLUMNS = ["id", "user_id", "item_id", "day"]


@dataclass
class DataBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    users: pd.DataFrame
    items: pd.DataFrame
    sample_submission: pd.DataFrame


def load_data(data_dir: str | Path) -> DataBundle:
    """Load course CSVs and validate their schemas and identifiers."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", dtype={"id": "string", "user_id": "string", "item_id": "string"})
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": "string", "user_id": "string", "item_id": "string"})
    users = pd.read_csv(data_dir / "users.csv", dtype={"user_id": "string"})
    items = pd.read_csv(data_dir / "items.csv", dtype={"item_id": "string"})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": "string"})

    _require_columns(train, ["id", *RATING_COLUMNS], "train.csv")
    _require_columns(test, QUERY_COLUMNS, "test.csv")
    _require_columns(users, ["user_id", "gender", "age_group", "occupation"], "users.csv")
    _require_columns(items, ["item_id", "year", "genres"], "items.csv")
    _require_columns(sample, ["id", "rating"], "sample_submission.csv")
    if train["id"].duplicated().any() or test["id"].duplicated().any():
        raise ValueError("Duplicate record id found in train.csv or test.csv")
    if users["user_id"].duplicated().any() or items["item_id"].duplicated().any():
        raise ValueError("users.csv and items.csv keys must be unique")
    if not train["rating"].between(1, 5).all():
        raise ValueError("train.rating must be in [1, 5]")
    if not set(sample["id"]) == set(test["id"]):
        raise ValueError("sample_submission ids must match test ids exactly")
    return DataBundle(train, test, users, items, sample)


def _require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def make_validation_split(
    train: pd.DataFrame, validation_fraction: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return positional train/validation indices shared by all team models.

    Rating-stratified random holdout gives stable representation of the 1-5
    target classes. Keep this split fixed across every model comparison.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    indices = np.arange(len(train))
    fit_idx, val_idx = train_test_split(
        indices,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=train["rating"].to_numpy(),
    )
    return fit_idx, val_idx


def make_validation_queries(train: pd.DataFrame, val_idx: np.ndarray) -> pd.DataFrame:
    """Build a label-free query table in the original validation row order."""
    return train.iloc[val_idx][["id", "user_id", "item_id", "day"]].reset_index(drop=True)


def make_user_temporal_split(
    train: pd.DataFrame, validation_fraction: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Per-user chronological holdout mirroring the supplied train/test split.

    For each user, ratings are sorted by ``day`` with deterministic seeded
    tie-breaking (never using ``id``). The final ``round(fraction * n_u)``
    ratings of each user form the validation set.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = np.random.RandomState(random_state)
    order = pd.DataFrame({
        "idx": np.arange(len(train)),
        "user_id": train["user_id"].astype(str).to_numpy(),
        "day": pd.to_numeric(train["day"], errors="raise").to_numpy(),
        "tie": rng.random(len(train)),
    }).sort_values(["user_id", "day", "tie"], kind="mergesort")
    u_rank = order.groupby("user_id").cumcount().to_numpy()
    u_n = order.groupby("user_id")["idx"].transform("size").to_numpy()
    n_val = np.rint(validation_fraction * u_n).astype(int)
    # Always keep at least one training observation per user when n_u >= 2.
    n_val = np.where(u_n >= 2, np.clip(n_val, 1, u_n - 1), 0)
    is_val = u_rank >= (u_n - n_val)
    fit_idx = np.sort(order.loc[~is_val, "idx"].to_numpy())
    val_idx = np.sort(order.loc[is_val, "idx"].to_numpy())
    if not len(fit_idx) or not len(val_idx):
        raise ValueError("Per-user temporal split produced an empty partition")
    return fit_idx, val_idx


def make_time_validation_split(
    train: pd.DataFrame, cutoff_day: int = 365
) -> tuple[np.ndarray, np.ndarray]:
    """Rolling-origin split for a late-day robustness check.

    Rows through cutoff_day are available for fitting; later rows form the
    validation set. Keep this as a separate temporal stress test alongside the
    shared random holdout, since the supplied test set mixes early and late days.
    """
    day = pd.to_numeric(train["day"], errors="raise").to_numpy()
    fit_idx = np.flatnonzero(day <= cutoff_day)
    val_idx = np.flatnonzero(day > cutoff_day)
    if not len(fit_idx) or not len(val_idx):
        raise ValueError(f"cutoff_day={cutoff_day} must leave rows on both sides")
    return fit_idx, val_idx


def aligned_submission(
    sample_submission: pd.DataFrame, test: pd.DataFrame, prediction: np.ndarray
) -> pd.DataFrame:
    """Create a validated submission in sample_submission.csv row order."""
    prediction = np.asarray(prediction, dtype=float)
    if len(prediction) != len(test):
        raise ValueError(f"Expected {len(test)} predictions, got {len(prediction)}")
    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain NaN or infinity")
    pred_frame = pd.DataFrame({"id": test["id"].to_numpy(), "rating": np.clip(prediction, 1, 5)})
    submission = sample_submission[["id"]].merge(pred_frame, on="id", how="left", validate="one_to_one")
    if submission["rating"].isna().any() or submission.columns.tolist() != ["id", "rating"]:
        raise ValueError("Submission alignment failed")
    return submission
