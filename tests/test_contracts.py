"""Unit tests for model interface, cold start, temporal split, stacking, and submission alignment."""
import unittest

import numpy as np
import pandas as pd

from scripts.run_team_pipeline import fit_weights
from src.data import aligned_submission, make_user_temporal_split
from src.models.als_mf import WRALSModel
from src.models.attribute_ridge import AttributeRidgeModel
from src.models.bias import BiasModel
from src.models.ease import EASEModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel
from src.models.temporal_bias import TemporalBiasModel
from src.models.user_knn import UserKNNModel
from src.stacking import ContextStats


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.users = pd.DataFrame({
            "user_id": ["u0", "u1", "u2"],
            "gender": ["F", "M", "F"],
            "age_group": [18, 25, 35],
            "occupation": [1, 2, 3],
        })
        self.items = pd.DataFrame({
            "item_id": ["i0", "i1", "i2"],
            "year": [1990, 1995, 2000],
            "genres": ["Comedy", "Action|Comedy", "Drama"],
        })
        self.train = pd.DataFrame([
            {"id": f"r{u}_{i}", "user_id": f"u{u}", "item_id": f"i{i}", "day": u + i, "rating": (u * 2 + i) % 5 + 1}
            for u in range(3) for i in range(3)
        ])
        self.query = pd.DataFrame({
            "id": ["a", "b", "c", "d"],
            "user_id": ["u1", "new", "u0", "new"],
            "item_id": ["i2", "i1", "new", "new"],
            "day": [3, 4, 5, 6],
        })

    def test_model_order_id_independence_and_cold_start(self):
        models = [
            BiasModel(),
            TemporalBiasModel(),
            ItemKNNModel(k=2, beta=0.1, positive_only=True),
            UserKNNModel(k=2, beta=0.1, positive_only=True),
            EASEModel(l2_reg=10.0, norm_alpha=0.5, gain=1.0),
            MatrixFactorizationModel(factors=2),
            WRALSModel(factors=2, reg=0.1, epochs=3),
            AttributeRidgeModel(include_ids=True, include_interactions=True),
            AttributeRidgeModel(include_ids=False, include_interactions=True),
        ]
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.fit(self.train, self.users, self.items)
                pred = model.predict(self.query, self.users, self.items)
                self.assertEqual(pred.shape, (4,))
                self.assertTrue(np.isfinite(pred).all())
                reversed_query = self.query.iloc[::-1].copy()
                reversed_query["id"] = ["x", "y", "z", "w"]
                np.testing.assert_allclose(model.predict(reversed_query, self.users, self.items), pred[::-1])

    def test_user_temporal_split_respects_chronology(self):
        rows = []
        for u in range(4):
            for d in range(10):
                rows.append({"id": f"{u}_{d}", "user_id": f"u{u}", "item_id": f"i{d % 3}", "day": d, "rating": (d % 5) + 1})
        df = pd.DataFrame(rows)
        fi, vi = make_user_temporal_split(df, validation_fraction=0.2, random_state=42)
        fit, val = df.iloc[fi], df.iloc[vi]
        self.assertEqual(len(set(fit["id"]) & set(val["id"])), 0)
        self.assertEqual(len(fit) + len(val), len(df))
        for u in fit["user_id"].unique():
            self.assertGreaterEqual(val.loc[val["user_id"] == u, "day"].min(), fit.loc[fit["user_id"] == u, "day"].max())

    def test_context_stats_build_features_finite(self):
        ctx = ContextStats().fit(self.train, self.items)
        preds = np.full((len(self.query), 2), 3.5)
        feats = ctx.build_features(self.query, preds, ["wr_als", "item_knn"], np.array([1.0, 0.0, 0.5, 0.0]))
        self.assertEqual(len(feats), len(self.query))
        self.assertTrue(np.isfinite(feats.to_numpy()).all())

    def test_simplex_fit(self):
        x = np.array([[1.0, 5.0], [2.0, 4.0], [4.0, 1.0], [5.0, 2.0]])
        expected = np.array([0.25, 0.75])
        weights = fit_weights(x, x @ expected)
        np.testing.assert_allclose(weights, expected, atol=1e-6)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue((weights >= 0).all())

    def test_submission_reorders_and_clips(self):
        sample = pd.DataFrame({"id": ["b", "a"], "rating": [3.0, 3.0]})
        test = pd.DataFrame({"id": ["a", "b"]})
        out = aligned_submission(sample, test, np.array([8.0, -2.0]))
        self.assertEqual(out["id"].tolist(), ["b", "a"])
        self.assertEqual(out["rating"].tolist(), [1.0, 5.0])
        with self.assertRaises(ValueError):
            aligned_submission(sample, test, np.array([np.nan, 3.0]))


if __name__ == "__main__":
    unittest.main()
