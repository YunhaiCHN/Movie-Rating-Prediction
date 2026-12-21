"""Temporal & session-aware bias model (recency decay + return-gap shift)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bias import BiasModel


class TemporalBiasModel:
    """Extends BiasModel with user recency/session residual bias and return-gap shift.

    Models two empirical phenomena in chronological movie rating streams:
    1. Same-day / recent-session mood correlation: users' residuals relative to
       their long-term bias persist across ratings on the same day and decay
       exponentially with the day gap since their last training day.
    2. Within-user temporal drift: users returning on a strictly later day rate
       slightly lower on average than their earlier baseline.
    """

    def __init__(
        self,
        reg_user: float = 5.0,
        reg_item: float = 5.0,
        epochs: int = 15,
        reg_session: float = 15.0,
        decay_half_life: float = 30.0,
        ewm_half_life: float = 12.0,
        session_weight: float = 0.7,
        ewm_weight: float = 0.3,
        reg_drift: float = 20.0,
    ):
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.epochs = int(epochs)
        self.reg_session = float(reg_session)
        self.decay_half_life = float(decay_half_life)
        self.ewm_half_life = float(ewm_half_life)
        self.session_weight = float(session_weight)
        self.ewm_weight = float(ewm_weight)
        self.reg_drift = float(reg_drift)
        self.bias = BiasModel(reg_user=self.reg_user, reg_item=self.reg_item, epochs=self.epochs)
        self.user_last_day: dict[str, float] = {}
        self.user_last_session_bias: dict[str, float] = {}
        self.user_ewm_bias: dict[str, float] = {}
        self.global_later_shift: float = 0.0
        self.user_later_shift: dict[str, float] = {}
        self._fitted = False

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None) -> "TemporalBiasModel":
        self.bias.fit(train_ratings, users, items)
        u_str = train_ratings["user_id"].astype(str)
        day = pd.to_numeric(train_ratings["day"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        base = self.bias.predict(train_ratings, users, items)
        res = train_ratings["rating"].to_numpy(dtype=np.float64) - base

        df = pd.DataFrame({"user_id": u_str.to_numpy(), "day": day, "res": res})

        # 1. Last active day residual bias per user
        last_day = df.groupby("user_id")["day"].max()
        self.user_last_day = last_day.to_dict()
        last_rows = df[df["day"] == df["user_id"].map(last_day)]
        ld_stats = last_rows.groupby("user_id")["res"].agg(["sum", "count"])
        ld_bias = ld_stats["sum"] / (ld_stats["count"] + self.reg_session)
        self.user_last_session_bias = ld_bias.to_dict()

        # 2. Time-weighted exponential decay residual bias over each user's full history
        df["age"] = df["user_id"].map(last_day) - df["day"]
        w = np.power(0.5, np.maximum(df["age"].to_numpy(dtype=np.float64), 0.0) / max(self.ewm_half_life, 1e-6))
        df["w"] = w
        df["wr"] = w * df["res"].to_numpy(dtype=np.float64)
        ewm_stats = df.groupby("user_id")[["wr", "w"]].sum()
        ewm_bias = ewm_stats["wr"] / (ewm_stats["w"] + self.reg_session)
        self.user_ewm_bias = ewm_bias.to_dict()

        # 3. Within-user late-vs-early drift estimate (for returning-day predictions)
        u_min = df.groupby("user_id")["day"].min()
        span = (last_day - u_min)
        df["u_min"] = df["user_id"].map(u_min)
        df["u_span"] = df["user_id"].map(span)
        active = df[df["u_span"] >= 1.0].copy()
        if len(active):
            rel = (active["day"] - active["u_min"]) / active["u_span"]
            late = active[rel >= 0.75]
            early = active[rel < 0.75]
            g_shift = float(late["res"].mean() - early["res"].mean()) if len(late) and len(early) else 0.0
            self.global_later_shift = float(np.clip(g_shift, -0.15, 0.05))
            u_late = late.groupby("user_id")["res"].agg(["sum", "count"])
            u_shift = (u_late["sum"] + self.reg_drift * self.global_later_shift) / (u_late["count"] + self.reg_drift)
            self.user_later_shift = u_shift.to_dict()
        else:
            self.global_later_shift = 0.0
            self.user_later_shift = {}

        self._fitted = True
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict()")
        base = self.bias.predict(query, users, items)
        u_str = query["user_id"].astype(str)
        if "day" in query.columns:
            day = pd.to_numeric(query["day"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            day = np.zeros(len(query), dtype=np.float64)

        last_day = u_str.map(self.user_last_day).to_numpy(dtype=np.float64)
        known = np.isfinite(last_day)
        gap = np.where(known, np.maximum(day - last_day, 0.0), 0.0)
        decay = np.power(0.5, gap / max(self.decay_half_life, 1e-6))

        sess_b = u_str.map(self.user_last_session_bias).fillna(0.0).to_numpy(dtype=np.float64)
        ewm_b = u_str.map(self.user_ewm_bias).fillna(0.0).to_numpy(dtype=np.float64)
        combined = (self.session_weight * sess_b + self.ewm_weight * ewm_b) * decay

        # Apply mild returning-day shift only when querying strictly after user's last training day
        is_later = known & (day > last_day)
        later_shift = u_str.map(self.user_later_shift).fillna(self.global_later_shift).to_numpy(dtype=np.float64)
        drift = np.where(is_later, later_shift * (1.0 - np.exp(-gap / 7.0)), 0.0)
        return base + combined + drift
