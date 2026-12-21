"""Closed-form EASE^R item-item ridge autoencoder on bias residuals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg, sparse

from .bias import BiasModel


class EASEModel:
    """Embarrassingly Shallow Autoencoders (Steck 2019) adapted for explicit residuals.

    Fits a dense item-item linear model ``B`` minimizing
    ``||R - R B||_F^2 + l2_reg * ||B||_F^2`` subject to ``diag(B) = 0`` via the
    closed-form inverse ``P = (R^T R + l2_reg * I)^{-1}``.

    Because zero-imputing missing residuals shrinks predictions toward 0, the
    model optionally normalizes by observed neighbor weight mass
    ``(counts @ |B|)^norm_alpha`` and scales by a scalar ``gain`` fitted
    strictly on an internal holdout inside ``fit()`` (when ``gain="auto"``).
    """

    def __init__(
        self,
        l2_reg: float = 6000.0,
        norm_alpha: float = 0.5,
        gain: float | str = "auto",
        reg_user: float = 5.0,
        reg_item: float = 5.0,
        epochs: int = 12,
        random_state: int = 42,
    ):
        self.l2_reg = float(l2_reg)
        self.norm_alpha = float(norm_alpha)
        self.gain = gain if gain == "auto" else float(gain)
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.epochs = int(epochs)
        self.random_state = int(random_state)
        self.bias = BiasModel(reg_user=self.reg_user, reg_item=self.reg_item, epochs=self.epochs)
        self.fitted_gain: float = 1.0

    def _fit_core(self, train_ratings: pd.DataFrame, users=None, items=None):
        bias = BiasModel(reg_user=self.reg_user, reg_item=self.reg_item, epochs=self.epochs)
        bias.fit(train_ratings, users, items)
        user_index = {u: i for i, u in enumerate(bias.user_bias)}
        item_index = {v: i for i, v in enumerate(bias.item_bias)}
        u = train_ratings["user_id"].astype(str).map(user_index).to_numpy(dtype=np.int32)
        it = train_ratings["item_id"].astype(str).map(item_index).to_numpy(dtype=np.int32)
        q = train_ratings["rating"].to_numpy(dtype=np.float64) - bias.predict(train_ratings, users, items)
        shape = (len(user_index), len(item_index))
        residual = sparse.csr_matrix((q, (u, it)), shape=shape, dtype=np.float64)
        counts = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, it)), shape=shape, dtype=np.float32)

        gram = (residual.T @ residual).toarray()
        diag_idx = np.arange(shape[1])
        gram[diag_idx, diag_idx] += self.l2_reg
        inv = linalg.inv(gram, overwrite_a=True, check_finite=False)
        diag_p = np.diag(inv).copy()
        denom = np.where(np.abs(diag_p) > 1e-12, diag_p, 1.0)
        weights = (-inv / denom[None, :]).astype(np.float32)
        weights[diag_idx, diag_idx] = 0.0
        return bias, user_index, item_index, residual.astype(np.float32), counts, weights

    def _raw_correction(self, residual, counts, weights, uc, ic, valid):
        corr = np.zeros(len(uc), dtype=np.float64)
        pos = np.flatnonzero(valid)
        if not len(pos):
            return corr
        unique_u, inv_idx = np.unique(uc[pos], return_inverse=True)
        # Multiply only for users present in the query to bound memory usage.
        r_sub = residual[unique_u]
        pred_sub = r_sub @ weights
        raw = pred_sub[inv_idx, ic[pos]].astype(np.float64)
        if self.norm_alpha != 0.0:
            w_sub = counts[unique_u] @ np.abs(weights)
            w_mass = w_sub[inv_idx, ic[pos]].astype(np.float64)
            raw = raw / np.power(np.maximum(w_mass, 1e-6), self.norm_alpha)
        corr[pos] = raw
        return corr

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None) -> "EASEModel":
        if self.gain == "auto" and len(train_ratings) >= 200:
            rng = np.random.RandomState(self.random_state)
            mask = rng.random(len(train_ratings)) < 0.1
            if mask.any() and (~mask).any():
                inner_fit = train_ratings.iloc[~mask].reset_index(drop=True)
                inner_val = train_ratings.iloc[mask].reset_index(drop=True)
                b_i, ui, ii, res_i, cnt_i, w_i = self._fit_core(inner_fit, users, items)
                uc = inner_val["user_id"].astype(str).map(ui).fillna(-1).to_numpy(dtype=np.int32)
                ic = inner_val["item_id"].astype(str).map(ii).fillna(-1).to_numpy(dtype=np.int32)
                valid = (uc >= 0) & (ic >= 0)
                if valid.any():
                    raw = self._raw_correction(res_i, cnt_i, w_i, uc, ic, valid)
                    dy = inner_val["rating"].to_numpy(dtype=np.float64) - b_i.predict(inner_val, users, items)
                    raw_v = raw[valid]
                    dy_v = dy[valid]
                    denom = float(np.dot(raw_v, raw_v))
                    self.fitted_gain = float(np.clip(np.dot(raw_v, dy_v) / denom, 0.0, 12.0)) if denom > 1e-12 else 1.0
                else:
                    self.fitted_gain = 1.0
            else:
                self.fitted_gain = 1.0
        elif self.gain == "auto":
            self.fitted_gain = 1.0
        else:
            self.fitted_gain = float(self.gain)

        (
            self.bias,
            self.user_index,
            self.item_index,
            self.residual,
            self.counts,
            self.weights,
        ) = self._fit_core(train_ratings, users, items)
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        base = self.bias.predict(query, users, items)
        uc = query["user_id"].astype(str).map(self.user_index).fillna(-1).to_numpy(dtype=np.int32)
        ic = query["item_id"].astype(str).map(self.item_index).fillna(-1).to_numpy(dtype=np.int32)
        valid = (uc >= 0) & (ic >= 0)
        corr = self._raw_correction(self.residual, self.counts, self.weights, uc, ic, valid)
        return base + self.fitted_gain * corr
