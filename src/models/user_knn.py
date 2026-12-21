"""Residual-based user-user neighborhood model using sparse matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .bias import BiasModel


class UserKNNModel:
    """Sparse user-user residual collaborative filtering with shrinkage."""

    def __init__(
        self,
        k: int = 120,
        shrink: float = 30.0,
        beta: float = 0.25,
        positive_only: bool = True,
        reg_user: float = 5.0,
        reg_item: float = 5.0,
        epochs: int = 12,
    ):
        self.k = int(k)
        self.shrink = float(shrink)
        self.beta = float(beta)
        self.positive_only = bool(positive_only)
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.epochs = int(epochs)
        self.bias = BiasModel(reg_user=self.reg_user, reg_item=self.reg_item, epochs=self.epochs)

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None):
        self.bias.fit(train_ratings, users, items)
        self.user_index = {u: i for i, u in enumerate(self.bias.user_bias)}
        self.item_index = {v: i for i, v in enumerate(self.bias.item_bias)}
        u = train_ratings["user_id"].astype(str).map(self.user_index).to_numpy(dtype=np.int32)
        it = train_ratings["item_id"].astype(str).map(self.item_index).to_numpy(dtype=np.int32)
        q = train_ratings["rating"].to_numpy(dtype=np.float64) - self.bias.predict(train_ratings, users, items)
        shape = (len(self.user_index), len(self.item_index))
        residual = sparse.csr_matrix((q.astype(np.float32), (u, it)), shape=shape, dtype=np.float32)
        counts = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, it)), shape=shape, dtype=np.float32)

        gram = (residual @ residual.T).tocsr()
        co = (counts @ counts.T).tocsr()
        norm = np.sqrt(np.asarray(residual.power(2).sum(axis=1)).ravel())
        inv_norm = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
        co.data = np.where(co.data >= 2, co.data / (co.data + self.shrink), 0.0)
        sim = (sparse.diags(inv_norm) @ gram @ sparse.diags(inv_norm)).multiply(co).tocsr()
        sim.setdiag(0)
        if self.positive_only:
            sim.data = np.maximum(sim.data, 0.0)
        sim.eliminate_zeros()

        rows, cols, vals = [], [], []
        for i in range(sim.shape[0]):
            start, end = sim.indptr[i], sim.indptr[i + 1]
            ix, vv = sim.indices[start:end], sim.data[start:end]
            if len(vv):
                if len(vv) > self.k:
                    keep = np.argpartition(np.abs(vv), -self.k)[-self.k:]
                    ix, vv = ix[keep], vv[keep]
                rows.extend([i] * len(vv))
                cols.extend(ix)
                vals.extend(vv)
        self.similarity = sparse.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=sim.shape, dtype=np.float32)
        self.neighbor_score = (self.similarity @ residual).tocsr()
        self.neighbor_weight = (abs(self.similarity) @ counts).tocsr()
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        base = self.bias.predict(query, users, items)
        uc = query["user_id"].astype(str).map(self.user_index).fillna(-1).to_numpy(dtype=np.int32)
        ic = query["item_id"].astype(str).map(self.item_index).fillna(-1).to_numpy(dtype=np.int32)
        valid = (uc >= 0) & (ic >= 0)
        out = base.copy()
        pos = np.flatnonzero(valid)
        if len(pos):
            numer = np.asarray(self.neighbor_score[uc[pos], ic[pos]]).ravel().astype(np.float64)
            denom = np.asarray(self.neighbor_weight[uc[pos], ic[pos]]).ravel().astype(np.float64) + self.beta
            out[pos] += np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-8)
        return out
