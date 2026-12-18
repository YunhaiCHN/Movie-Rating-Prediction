"""Content and metadata rating model using sparse one-hot features + Ridge."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge


class AttributeRidgeModel:
    def __init__(self, alpha=30.0):
        self.alpha = float(alpha)
        self.vectorizer = DictVectorizer(sparse=True)
        self.regressor = Ridge(alpha=self.alpha, solver="lsqr", fit_intercept=False, tol=1e-5)

    @staticmethod
    def _features(query, users, items):
        u = users.copy(); i = items.copy()
        u["user_id"] = u.user_id.astype(str); i["item_id"] = i.item_id.astype(str)
        uf = u.set_index("user_id").to_dict("index"); inf = i.set_index("item_id").to_dict("index")
        for row in query[["user_id", "item_id", "day"]].itertuples(index=False):
            user = uf.get(str(row.user_id), {})
            item = inf.get(str(row.item_id), {})
            feat = {"user=" + str(row.user_id): 1.0, "item=" + str(row.item_id): 1.0}
            for key in ("gender", "age_group", "occupation"):
                feat["u_" + key + "=" + str(user.get(key, "unknown"))] = 1.0
            try: feat["year"] = (float(item.get("year", 1980) or 1980) - 1980) / 30
            except (TypeError, ValueError): feat["year"] = 0.0
            feat["day"] = float(row.day) / 365
            for genre in str(item.get("genres", "unknown")).split("|"):
                if genre and genre != "nan": feat["genre=" + genre] = 1.0
            yield feat

    def fit(self, train_ratings: pd.DataFrame, users=None, items=None):
        self.users, self.items = users, items
        x = self.vectorizer.fit_transform(self._features(train_ratings, users, items))
        self.global_mean = float(train_ratings.rating.mean())
        self.regressor.fit(x, train_ratings.rating.to_numpy(float) - self.global_mean)
        return self

    def predict(self, query: pd.DataFrame, users=None, items=None) -> np.ndarray:
        users = self.users if users is None else users
        items = self.items if items is None else items
        x = self.vectorizer.transform(self._features(query, users, items))
        return self.global_mean + self.regressor.predict(x)
