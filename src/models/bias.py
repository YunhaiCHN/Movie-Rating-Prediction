"""Regularized global/user/item bias baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd


class BiasModel:
    """Predict rating = global_mean + user_bias + item_bias.

    User and item effects are fitted by alternating regularized least squares.
    Unknown users or items naturally fall back to the available effects.
    """

    def __init__(self, reg_user: float = 10.0, reg_item: float = 10.0, epochs: int = 10):
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.epochs = int(epochs)
        self.global_mean: float | None = None
        self.user_bias: dict[str, float] = {}
        self.item_bias: dict[str, float] = {}

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None) -> "BiasModel":
        required = {"user_id", "item_id", "rating"}
        missing = required - set(train_ratings.columns)
        if missing:
            raise ValueError(f"train_ratings missing columns: {sorted(missing)}")
        data = train_ratings[["user_id", "item_id", "rating"]].copy()
        data["user_id"] = data["user_id"].astype(str)
        data["item_id"] = data["item_id"].astype(str)
        data["rating"] = data["rating"].astype(float)
        self.global_mean = float(data["rating"].mean())
        self.user_bias = {key: 0.0 for key in data["user_id"].unique()}
        self.item_bias = {key: 0.0 for key in data["item_id"].unique()}

        for _ in range(self.epochs):
            residual_item = data["rating"] - self.global_mean - data["item_id"].map(self.item_bias)
            user_sum = residual_item.groupby(data["user_id"]).sum()
            user_n = data.groupby("user_id").size()
            self.user_bias = (user_sum / (self.reg_user + user_n)).to_dict()

            residual_user = data["rating"] - self.global_mean - data["user_id"].map(self.user_bias)
            item_sum = residual_user.groupby(data["item_id"]).sum()
            item_n = data.groupby("item_id").size()
            self.item_bias = (item_sum / (self.reg_item + item_n)).to_dict()
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        if self.global_mean is None:
            raise RuntimeError("Call fit() before predict()")
        user_effect = query["user_id"].astype(str).map(self.user_bias).fillna(0.0).to_numpy()
        item_effect = query["item_id"].astype(str).map(self.item_bias).fillna(0.0).to_numpy()
        return self.global_mean + user_effect + item_effect
