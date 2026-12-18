"""Shared evaluation metrics and diagnostic summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


def rmse(y_true, y_pred, clip: bool = True) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}")
    if not np.isfinite(y_pred).all():
        raise ValueError("Predictions contain NaN or infinity")
    if clip:
        y_pred = np.clip(y_pred, 1, 5)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def user_history_counts(fit_ratings: pd.DataFrame, query: pd.DataFrame) -> pd.Series:
    """History count for each query user, based only on the fitting portion."""
    counts = fit_ratings.groupby("user_id").size()
    return query["user_id"].map(counts).fillna(0).astype(int)


def error_summary(
    fit_ratings: pd.DataFrame,
    query: pd.DataFrame,
    y_true,
    y_pred,
    users: pd.DataFrame,
    items: pd.DataFrame,
) -> pd.DataFrame:
    """RMSE by user-history bucket and whether an item was seen in fit data."""
    frame = query[["id", "user_id", "item_id"]].copy()
    frame["y_true"] = np.asarray(y_true, dtype=float)
    frame["y_pred"] = np.clip(np.asarray(y_pred, dtype=float), 1, 5)
    frame["user_history"] = user_history_counts(fit_ratings, query)
    frame["user_history_group"] = pd.cut(
        frame["user_history"], bins=[-1, 5, 20, 50, 100, np.inf],
        labels=["0-5", "6-20", "21-50", "51-100", "101+"],
    ).astype("string")
    seen_items = set(fit_ratings["item_id"])
    frame["item_seen"] = np.where(frame["item_id"].isin(seen_items), "seen", "unseen")
    frame["squared_error"] = (frame["y_true"] - frame["y_pred"]) ** 2
    out = frame.groupby(["user_history_group", "item_seen"], observed=True).agg(
        n=("squared_error", "size"), mse=("squared_error", "mean")
    ).reset_index()
    out["rmse"] = np.sqrt(out.pop("mse"))
    return out
