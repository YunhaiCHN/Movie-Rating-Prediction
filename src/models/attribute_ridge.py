"""Vectorized content & metadata rating model using sparse features + Ridge."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder


class AttributeRidgeModel:
    """Fast vectorized Ridge regression over user/item metadata and optional IDs.

    Supports both:
    - ``include_ids=True`` (default): joint ID + demographic/genre/year/day model
      with optional demographic-by-genre interactions.
    - ``include_ids=False``: pure content-based model suitable for cold-start
      items unseen in the training ratings.
    """

    def __init__(
        self,
        alpha: float = 30.0,
        include_ids: bool = True,
        include_interactions: bool = True,
    ):
        self.alpha = float(alpha)
        self.include_ids = bool(include_ids)
        self.include_interactions = bool(include_interactions)
        self.regressor = Ridge(alpha=self.alpha, solver="lsqr", fit_intercept=False, tol=1e-5)
        self._fitted = False

    def _prepare_tables(self, users: pd.DataFrame, items: pd.DataFrame):
        u = users[["user_id", "gender", "age_group", "occupation"]].copy()
        u["user_id"] = u["user_id"].astype(str)
        u["gender"] = u["gender"].astype(str)
        u["age_group"] = u["age_group"].astype(str)
        u["occupation"] = u["occupation"].astype(str)

        i = items[["item_id", "year", "genres"]].copy()
        i["item_id"] = i["item_id"].astype(str)
        i["year_num"] = pd.to_numeric(i["year"], errors="coerce").fillna(1980.0)
        i["year_scaled"] = (i["year_num"] - 1980.0) / 30.0
        i["year_decade"] = ((i["year_num"] // 10) * 10).astype(int).astype(str)
        i["genres"] = i["genres"].fillna("unknown").astype(str)
        return u, i

    def _fit_encoders(self, merged: pd.DataFrame):
        cat_cols = ["gender", "age_group", "occupation", "year_decade"]
        if self.include_ids:
            cat_cols = ["user_id", "item_id"] + cat_cols
        self._cat_cols = cat_cols
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True) if _has_sparse_output() else OneHotEncoder(handle_unknown="ignore", sparse=True)
        self.cat_encoder.fit(merged[cat_cols].fillna("unknown").astype(str))

        all_genres = sorted({
            g for s in merged["genres"].unique() for g in str(s).split("|") if g and g != "nan"
        })
        self._genre_to_idx = {g: idx for idx, g in enumerate(all_genres)}

        if self.include_interactions:
            self._gender_vals = sorted(merged["gender"].fillna("unknown").astype(str).unique().tolist())
            self._age_vals = sorted(merged["age_group"].fillna("unknown").astype(str).unique().tolist())
            self._gender_to_idx = {v: k for k, v in enumerate(self._gender_vals)}
            self._age_to_idx = {v: k for k, v in enumerate(self._age_vals)}

    def _build_genre_matrix(self, merged: pd.DataFrame) -> sparse.csr_matrix:
        n = len(merged)
        n_g = len(self._genre_to_idx)
        rows, cols = [], []
        g_map = self._genre_to_idx
        for row_idx, s in enumerate(merged["genres"].astype(str).to_numpy()):
            for g in s.split("|"):
                j = g_map.get(g)
                if j is not None:
                    rows.append(row_idx)
                    cols.append(j)
        data = np.ones(len(rows), dtype=np.float32)
        G = sparse.csr_matrix((data, (rows, cols)), shape=(n, n_g), dtype=np.float32)
        if not self.include_interactions or n_g == 0:
            return G

        # Vectorized gender x genre and age_group x genre interaction blocks
        n_gen = len(self._gender_vals)
        n_age = len(self._age_vals)
        g_codes = merged["gender"].fillna("unknown").astype(str).map(self._gender_to_idx).fillna(-1).to_numpy(dtype=np.int32)
        a_codes = merged["age_group"].fillna("unknown").astype(str).map(self._age_to_idx).fillna(-1).to_numpy(dtype=np.int32)
        rows_arr = np.asarray(rows, dtype=np.int32)
        cols_arr = np.asarray(cols, dtype=np.int32)

        gm = g_codes[rows_arr] >= 0
        G_gender = sparse.csr_matrix(
            (np.ones(int(gm.sum()), dtype=np.float32), (rows_arr[gm], g_codes[rows_arr[gm]] * n_g + cols_arr[gm])),
            shape=(n, n_gen * n_g),
            dtype=np.float32,
        )
        am = a_codes[rows_arr] >= 0
        G_age = sparse.csr_matrix(
            (np.ones(int(am.sum()), dtype=np.float32), (rows_arr[am], a_codes[rows_arr[am]] * n_g + cols_arr[am])),
            shape=(n, n_age * n_g),
            dtype=np.float32,
        )
        return sparse.hstack([G, G_gender, G_age], format="csr", dtype=np.float32)

    def _transform(self, query: pd.DataFrame, users: pd.DataFrame, items: pd.DataFrame) -> sparse.csr_matrix:
        u_tab, i_tab = self._prepare_tables(users, items)
        q = query[["user_id", "item_id", "day"]].copy()
        q["user_id"] = q["user_id"].astype(str)
        q["item_id"] = q["item_id"].astype(str)
        q["day_num"] = pd.to_numeric(q["day"], errors="coerce").fillna(0.0)
        merged = q.merge(u_tab, on="user_id", how="left").merge(i_tab, on="item_id", how="left")
        merged["year_scaled"] = merged["year_scaled"].fillna(0.0)
        merged["year_decade"] = merged["year_decade"].fillna("unknown")
        merged["genres"] = merged["genres"].fillna("unknown")

        X_cat = self.cat_encoder.transform(merged[self._cat_cols].fillna("unknown").astype(str)).astype(np.float32)
        X_genre = self._build_genre_matrix(merged)
        year = merged["year_scaled"].to_numpy(dtype=np.float32)
        day = (merged["day_num"].to_numpy(dtype=np.float32)) / 365.0
        X_num = sparse.csr_matrix(np.column_stack([year, year * year, day, year * day]).astype(np.float32))
        return sparse.hstack([X_cat, X_genre, X_num], format="csr", dtype=np.float32)

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None) -> "AttributeRidgeModel":
        self.users, self.items = users, items
        u_tab, i_tab = self._prepare_tables(users, items)
        q = train_ratings[["user_id", "item_id", "day"]].copy()
        q["user_id"] = q["user_id"].astype(str)
        q["item_id"] = q["item_id"].astype(str)
        q["day_num"] = pd.to_numeric(q["day"], errors="coerce").fillna(0.0)
        merged = q.merge(u_tab, on="user_id", how="left").merge(i_tab, on="item_id", how="left")
        merged["year_scaled"] = merged["year_scaled"].fillna(0.0)
        merged["year_decade"] = merged["year_decade"].fillna("unknown")
        merged["genres"] = merged["genres"].fillna("unknown")

        self._fit_encoders(merged)
        X_cat = self.cat_encoder.transform(merged[self._cat_cols].fillna("unknown").astype(str)).astype(np.float32)
        X_genre = self._build_genre_matrix(merged)
        year = merged["year_scaled"].to_numpy(dtype=np.float32)
        day = (merged["day_num"].to_numpy(dtype=np.float32)) / 365.0
        X_num = sparse.csr_matrix(np.column_stack([year, year * year, day, year * day]).astype(np.float32))
        X = sparse.hstack([X_cat, X_genre, X_num], format="csr", dtype=np.float32)

        self.global_mean = float(train_ratings["rating"].mean())
        self.regressor.fit(X, train_ratings["rating"].to_numpy(dtype=np.float64) - self.global_mean)
        self._fitted = True
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict()")
        users = self.users if users is None else users
        items = self.items if items is None else items
        X = self._transform(query, users, items)
        return self.global_mean + self.regressor.predict(X)


def _has_sparse_output() -> bool:
    import inspect
    return "sparse_output" in inspect.signature(OneHotEncoder.__init__).parameters
