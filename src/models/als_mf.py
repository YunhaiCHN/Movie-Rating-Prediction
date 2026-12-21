"""Observed-only Weighted Regularized ALS matrix factorization with biases."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg

from .bias import BiasModel


class WRALSModel:
    """Explicit-rating Weighted Regularized ALS (Zhou et al. 2008).

    Minimizes squared error strictly over observed ``(user, item)`` entries
    with count-weighted L2 regularization ``reg * n_u`` and ``reg * n_i`` plus
    jointly updated user and item biases.
    """

    def __init__(
        self,
        factors: int = 48,
        reg: float = 0.085,
        reg_bias: float = 5.0,
        epochs: int = 12,
        random_state: int = 42,
    ):
        self.factors = int(factors)
        self.reg = float(reg)
        self.reg_bias = float(reg_bias)
        self.epochs = int(epochs)
        self.random_state = int(random_state)
        self.global_mean: float | None = None
        self.user_index: dict[str, int] = {}
        self.item_index: dict[str, int] = {}

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None) -> "WRALSModel":
        bias = BiasModel(reg_user=self.reg_bias, reg_item=self.reg_bias, epochs=10).fit(train_ratings, users, items)
        self.global_mean = float(bias.global_mean)

        u_str = train_ratings["user_id"].astype(str)
        i_str = train_ratings["item_id"].astype(str)
        u_codes, u_uniques = pd.factorize(u_str, sort=False)
        i_codes, i_uniques = pd.factorize(i_str, sort=False)
        n_u, n_i = len(u_uniques), len(i_uniques)
        self.user_index = dict(zip(u_uniques.tolist(), range(n_u)))
        self.item_index = dict(zip(i_uniques.tolist(), range(n_i)))

        ratings = train_ratings["rating"].to_numpy(dtype=np.float64)
        bu = np.array([bias.user_bias.get(k, 0.0) for k in u_uniques], dtype=np.float64)
        bi = np.array([bias.item_bias.get(k, 0.0) for k in i_uniques], dtype=np.float64)

        rng = np.random.RandomState(self.random_state)
        f = self.factors
        P = rng.normal(0.0, 0.05, size=(n_u, f)).astype(np.float64)
        Q = rng.normal(0.0, 0.05, size=(n_i, f)).astype(np.float64)

        u_order = np.argsort(u_codes, kind="mergesort")
        u_items = i_codes[u_order]
        u_r = ratings[u_order]
        u_ptr = np.searchsorted(u_codes[u_order], np.arange(n_u + 1))

        i_order = np.argsort(i_codes, kind="mergesort")
        i_users = u_codes[i_order]
        i_r = ratings[i_order]
        i_ptr = np.searchsorted(i_codes[i_order], np.arange(n_i + 1))

        eye_f = np.eye(f, dtype=np.float64)
        g = self.global_mean
        reg = self.reg
        reg_b = self.reg_bias

        for _ in range(self.epochs):
            for uid in range(n_u):
                s, e = u_ptr[uid], u_ptr[uid + 1]
                if s == e:
                    continue
                its = u_items[s:e]
                n = e - s
                res = u_r[s:e] - g - bi[its]
                Qu = Q[its]
                bu[uid] = (res - Qu @ P[uid]).sum() / (reg_b + n)
                A = Qu.T @ Qu + (reg * n) * eye_f
                P[uid] = linalg.solve(A, Qu.T @ (res - bu[uid]), assume_a="pos", check_finite=False)

            for iid in range(n_i):
                s, e = i_ptr[iid], i_ptr[iid + 1]
                if s == e:
                    continue
                us = i_users[s:e]
                n = e - s
                res = i_r[s:e] - g - bu[us]
                Pi = P[us]
                bi[iid] = (res - Pi @ Q[iid]).sum() / (reg_b + n)
                A = Pi.T @ Pi + (reg * n) * eye_f
                Q[iid] = linalg.solve(A, Pi.T @ (res - bi[iid]), assume_a="pos", check_finite=False)

        self.bu = bu
        self.bi = bi
        self.p = P.astype(np.float32)
        self.q = Q.astype(np.float32)
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        if self.global_mean is None:
            raise RuntimeError("Call fit() before predict()")
        out = np.full(len(query), self.global_mean, dtype=np.float64)
        uc = query["user_id"].astype(str).map(self.user_index).fillna(-1).to_numpy(dtype=np.int32)
        ic = query["item_id"].astype(str).map(self.item_index).fillna(-1).to_numpy(dtype=np.int32)
        um = uc >= 0
        im = ic >= 0
        out[um] += self.bu[uc[um]]
        out[im] += self.bi[ic[im]]
        valid = um & im
        if valid.any():
            out[valid] += np.sum(self.p[uc[valid]].astype(np.float64) * self.q[ic[valid]].astype(np.float64), axis=1)
        return out
