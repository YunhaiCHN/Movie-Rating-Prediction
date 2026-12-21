"""Leak-free blending, linear stacking, and context-aware GBDT meta-learning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def fit_simplex_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Constrained least squares on the probability simplex (calibration only)."""
    n = x.shape[1]
    result = minimize(
        lambda w: float(np.mean((x @ w - y) ** 2)),
        np.full(n, 1.0 / n),
        jac=lambda w: 2.0 * x.T @ (x @ w - y) / len(y),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError("Blend optimization failed: " + result.message)
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


class ContextStats:
    """Precomputes leak-free user, item, and temporal summary features from fit data."""

    def fit(self, fit_ratings: pd.DataFrame, items: pd.DataFrame) -> "ContextStats":
        df = fit_ratings[["user_id", "item_id", "day", "rating"]].copy()
        df["user_id"] = df["user_id"].astype(str)
        df["item_id"] = df["item_id"].astype(str)
        df["day"] = pd.to_numeric(df["day"], errors="coerce").fillna(0.0)
        df["rating"] = df["rating"].astype(np.float64)

        self.global_mean = float(df["rating"].mean())
        u_grp = df.groupby("user_id")
        self.user_count = u_grp.size().to_dict()
        self.user_mean = u_grp["rating"].mean().to_dict()
        self.user_std = u_grp["rating"].std().fillna(1.0).to_dict()
        self.user_min_day = u_grp["day"].min().to_dict()
        self.user_max_day = u_grp["day"].max().to_dict()

        i_grp = df.groupby("item_id")
        self.item_count = i_grp.size().to_dict()
        self.item_mean = i_grp["rating"].mean().to_dict()
        self.item_std = i_grp["rating"].std().fillna(1.0).to_dict()
        self.seen_items = set(self.item_count.keys())

        # Residual session stats strictly from fit_ratings
        u_b = u_grp["rating"].mean() - self.global_mean
        i_b = i_grp["rating"].mean() - self.global_mean
        df["res"] = df["rating"] - (self.global_mean + df["user_id"].map(u_b) + df["item_id"].map(i_b))
        last_day = df["user_id"].map(self.user_max_day)
        last_rows = df[df["day"] == last_day]
        ld_grp = last_rows.groupby("user_id")["res"]
        self.user_last_day_cnt = ld_grp.size().to_dict()
        self.user_last_day_res_sum = ld_grp.sum().to_dict()

        it = items[["item_id", "year"]].copy()
        it["item_id"] = it["item_id"].astype(str)
        it["year"] = pd.to_numeric(it["year"], errors="coerce").fillna(1980.0)
        self.item_year = dict(zip(it["item_id"].tolist(), it["year"].tolist()))
        return self

    def build_features(
        self,
        query: pd.DataFrame,
        base_preds: np.ndarray,
        model_names: list[str],
        knn_weight_mass: np.ndarray | None = None,
    ) -> pd.DataFrame:
        u = query["user_id"].astype(str)
        it = query["item_id"].astype(str)
        day = pd.to_numeric(query["day"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        u_cnt = u.map(self.user_count).fillna(0.0).to_numpy(dtype=np.float64)
        i_cnt = it.map(self.item_count).fillna(0.0).to_numpy(dtype=np.float64)
        u_dmax = u.map(self.user_max_day).to_numpy(dtype=np.float64)
        u_dmin = u.map(self.user_min_day).to_numpy(dtype=np.float64)
        known_u = np.isfinite(u_dmax)
        day_gap = np.where(known_u, np.maximum(day - u_dmax, 0.0), 0.0)
        u_span = np.where(known_u, np.maximum(u_dmax - u_dmin, 0.0), 0.0)
        is_same_day = (known_u & (day == u_dmax)).astype(np.float64)

        ld_cnt = u.map(self.user_last_day_cnt).fillna(0.0).to_numpy(dtype=np.float64)
        ld_sum = u.map(self.user_last_day_res_sum).fillna(0.0).to_numpy(dtype=np.float64)
        ld_shrunk = ld_sum / (ld_cnt + 10.0)

        feats = {f"pred_{name}": base_preds[:, idx] for idx, name in enumerate(model_names)}
        feats["pred_mean"] = base_preds.mean(axis=1)
        feats["pred_std"] = base_preds.std(axis=1)
        feats["pred_min"] = base_preds.min(axis=1)
        feats["pred_max"] = base_preds.max(axis=1)
        feats["pred_range"] = feats["pred_max"] - feats["pred_min"]
        feats["log_user_count"] = np.log1p(u_cnt)
        feats["log_item_count"] = np.log1p(i_cnt)
        feats["item_seen"] = (i_cnt > 0).astype(np.float64)
        feats["user_mean"] = u.map(self.user_mean).fillna(self.global_mean).to_numpy(dtype=np.float64)
        feats["user_std"] = u.map(self.user_std).fillna(1.0).to_numpy(dtype=np.float64)
        feats["item_mean"] = it.map(self.item_mean).fillna(self.global_mean).to_numpy(dtype=np.float64)
        feats["item_std"] = it.map(self.item_std).fillna(1.0).to_numpy(dtype=np.float64)
        feats["item_year"] = it.map(self.item_year).fillna(1980.0).to_numpy(dtype=np.float64)
        feats["day"] = day
        feats["day_gap"] = day_gap
        feats["log_day_gap"] = np.log1p(day_gap)
        feats["is_same_day"] = is_same_day
        feats["user_span"] = u_span
        feats["last_day_res_shrunk"] = ld_shrunk
        feats["log_last_day_cnt"] = np.log1p(ld_cnt)
        if knn_weight_mass is not None:
            feats["knn_weight_mass"] = knn_weight_mass
            feats["log_knn_weight_mass"] = np.log1p(np.maximum(knn_weight_mass, 0.0))

        # Useful pairwise model differences when present
        idx_map = {name: i for i, name in enumerate(model_names)}
        if "wr_als" in idx_map and "item_knn" in idx_map:
            feats["diff_als_iknn"] = base_preds[:, idx_map["wr_als"]] - base_preds[:, idx_map["item_knn"]]
        if "ease" in idx_map and "wr_als" in idx_map:
            feats["diff_ease_als"] = base_preds[:, idx_map["ease"]] - base_preds[:, idx_map["wr_als"]]
        if "temporal_bias" in idx_map and "bias" in idx_map:
            feats["diff_tbias_bias"] = base_preds[:, idx_map["temporal_bias"]] - base_preds[:, idx_map["bias"]]
        return pd.DataFrame(feats)


def fit_ridge_stacker(x: np.ndarray, y: np.ndarray, alpha: float = 100.0) -> Ridge:
    return Ridge(alpha=float(alpha), fit_intercept=True).fit(x, y)


def fit_gbdt_stacker(x_features: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> HistGradientBoostingRegressor:
    """Regularized residual-aware GBDT meta-learner over base predictions and context."""
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.03,
        max_iter=350,
        max_leaf_nodes=31,
        max_depth=6,
        min_samples_leaf=200,
        l2_regularization=10.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=random_state,
    )
    model.fit(x_features, y)
    return model
