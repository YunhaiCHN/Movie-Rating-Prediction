"""Regularized global/user/item bias baseline (vectorized)."""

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

        u_codes, u_uniques = pd.factorize(train_ratings["user_id"].astype(str), sort=False)
        i_codes, i_uniques = pd.factorize(train_ratings["item_id"].astype(str), sort=False)
        ratings = train_ratings["rating"].to_numpy(dtype=np.float64)
        n_u, n_i = len(u_uniques), len(i_uniques)

        self.global_mean = float(ratings.mean())
        rc = ratings - self.global_mean
        bu = np.zeros(n_u, dtype=np.float64)
        bi = np.zeros(n_i, dtype=np.float64)
        cu = np.bincount(u_codes, minlength=n_u).astype(np.float64)
        ci = np.bincount(i_codes, minlength=n_i).astype(np.float64)

        for _ in range(self.epochs):
            bu = np.bincount(u_codes, weights=rc - bi[i_codes], minlength=n_u) / (self.reg_user + cu)
            bi = np.bincount(i_codes, weights=rc - bu[u_codes], minlength=n_i) / (self.reg_item + ci)

        self.user_bias = dict(zip(u_uniques.tolist(), bu.tolist()))
        self.item_bias = dict(zip(i_uniques.tolist(), bi.tolist()))
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        if self.global_mean is None:
            raise RuntimeError("Call fit() before predict()")
        user_effect = query["user_id"].astype(str).map(self.user_bias).fillna(0.0).to_numpy(dtype=np.float64)
        item_effect = query["item_id"].astype(str).map(self.item_bias).fillna(0.0).to_numpy(dtype=np.float64)
        return self.global_mean + user_effect + item_effect
