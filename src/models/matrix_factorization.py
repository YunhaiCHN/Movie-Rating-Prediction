"""Truncated SVD of sparse bias residuals; missing residuals are zero."""
from __future__ import annotations
import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from .bias import BiasModel


class MatrixFactorizationModel:
    def __init__(self, factors=48, n_iter=5, gain=1.0, random_state=42):
        self.factors, self.n_iter = int(factors), int(n_iter)
        self.gain, self.random_state = float(gain), int(random_state)
        self.bias = BiasModel()

    def fit(self, train_ratings, users=None, items=None):
        self.bias.fit(train_ratings, users, items)
        self.user_index = {u: i for i, u in enumerate(self.bias.user_bias)}
        self.item_index = {v: i for i, v in enumerate(self.bias.item_bias)}
        u = train_ratings.user_id.astype(str).map(self.user_index).to_numpy(int)
        it = train_ratings.item_id.astype(str).map(self.item_index).to_numpy(int)
        residual = train_ratings.rating.to_numpy(float) - self.bias.predict(train_ratings)
        matrix = sparse.csr_matrix((residual, (u, it)), shape=(len(self.user_index), len(self.item_index)), dtype=np.float32)
        rank = min(self.factors, min(matrix.shape))
        left, singular, right = randomized_svd(matrix, n_components=rank, n_iter=self.n_iter, random_state=self.random_state)
        self.p = left * np.sqrt(singular)
        self.q = right.T * np.sqrt(singular)
        return self

    def predict(self, query, users=None, items=None):
        out = self.bias.predict(query)
        u = query.user_id.astype(str).map(self.user_index).fillna(-1).to_numpy(int)
        it = query.item_id.astype(str).map(self.item_index).fillna(-1).to_numpy(int)
        valid = (u >= 0) & (it >= 0)
        out[valid] += self.gain * np.sum(self.p[u[valid]] * self.q[it[valid]], axis=1)
        return out
