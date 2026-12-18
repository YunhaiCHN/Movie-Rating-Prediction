"""Residual-based item-item neighborhood model using sparse matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .bias import BiasModel


class ItemKNNModel:
    def __init__(self, k: int = 40, shrink: float = 20.0):
        self.k = int(k)
        self.shrink = float(shrink)
        self.bias = BiasModel()

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None):
        self.bias.fit(train_ratings, users, items)
        self.user_index = {u: i for i, u in enumerate(self.bias.user_bias)}
        self.item_index = {v: i for i, v in enumerate(self.bias.item_bias)}
        u = train_ratings.user_id.astype(str).map(self.user_index).to_numpy()
        it = train_ratings.item_id.astype(str).map(self.item_index).to_numpy()
        q = train_ratings.rating.to_numpy(float) - self.bias.predict(train_ratings, users, items)
        shape = (len(self.user_index), len(self.item_index))
        residual = sparse.csr_matrix((q, (u, it)), shape=shape)
        counts = sparse.csr_matrix((np.ones(len(u)), (u, it)), shape=shape)
        gram = (residual.T @ residual).tocsr()
        co = (counts.T @ counts).tocsr()
        norm = np.sqrt(np.asarray(residual.power(2).sum(axis=0)).ravel())
        inv_norm = np.divide(1., norm, out=np.zeros_like(norm), where=norm > 0)
        co.data = np.where(co.data >= 2, co.data / (co.data + self.shrink), 0.)
        sim = (sparse.diags(inv_norm) @ gram @ sparse.diags(inv_norm)).multiply(co).tocsr()
        sim.setdiag(0); sim.eliminate_zeros()
        # Retain the strongest absolute similarities in each target-item row.
        rows, cols, vals = [], [], []
        for i in range(sim.shape[0]):
            start, end = sim.indptr[i], sim.indptr[i + 1]
            ix, vv = sim.indices[start:end], sim.data[start:end]
            if len(vv):
                keep = np.argsort(np.abs(vv))[-self.k:]
                rows.extend([i] * len(keep)); cols.extend(ix[keep]); vals.extend(vv[keep])
        self.similarity = sparse.csr_matrix((vals, (rows, cols)), shape=sim.shape, dtype=np.float32)
        self.residual = residual.astype(np.float32)
        # Precompute sparse neighborhood residual predictions and weight mass.
        self.neighbor_score = (self.residual @ self.similarity.T).tocsr()
        seen = (counts.astype(np.float32) @ abs(self.similarity).T).tocsr()
        self.neighbor_weight = seen
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        base = self.bias.predict(query, users, items)
        uc = query.user_id.astype(str).map(self.user_index).fillna(-1).to_numpy(int)
        ic = query.item_id.astype(str).map(self.item_index).fillna(-1).to_numpy(int)
        valid = (uc >= 0) & (ic >= 0)
        out = base.copy()
        pos = np.flatnonzero(valid)
        if len(pos):
            numer = np.asarray(self.neighbor_score[uc[pos], ic[pos]]).ravel()
            denom = np.asarray(self.neighbor_weight[uc[pos], ic[pos]]).ravel()
            out[pos] += np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-8)
        return out
