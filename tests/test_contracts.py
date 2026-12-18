"""Meaningful checks for model interface, cold start, clipping and blend constraints."""
import unittest
import numpy as np
import pandas as pd

from scripts.run_team_pipeline import fit_weights
from src.data import aligned_submission
from src.models.bias import BiasModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel
from src.models.attribute_ridge import AttributeRidgeModel


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.users = pd.DataFrame({"user_id": ["u0", "u1", "u2"], "gender": ["F", "M", "F"],
                                   "age_group": [18, 25, 35], "occupation": [1, 2, 3]})
        self.items = pd.DataFrame({"item_id": ["i0", "i1", "i2"], "year": [1990, 1995, 2000],
                                   "genres": ["Comedy", "Action|Comedy", "Drama"]})
        self.train = pd.DataFrame([
            {"id": str(u) + str(i), "user_id": "u" + str(u), "item_id": "i" + str(i),
             "day": u + i, "rating": (u * 2 + i) % 5 + 1}
            for u in range(3) for i in range(3)])
        self.query = pd.DataFrame({"id": ["a", "b", "c", "d"], "user_id": ["u1", "new", "u0", "new"],
                                   "item_id": ["i2", "i1", "new", "new"], "day": [3, 4, 5, 6]})

    def test_model_order_id_independence_and_cold_start(self):
        for model in [BiasModel(), ItemKNNModel(k=2), MatrixFactorizationModel(factors=2), AttributeRidgeModel()]:
            with self.subTest(model=type(model).__name__):
                model.fit(self.train, self.users, self.items)
                pred = model.predict(self.query, self.users, self.items)
                self.assertEqual(pred.shape, (4,))
                self.assertTrue(np.isfinite(pred).all())
                reversed_query = self.query.iloc[::-1].copy()
                reversed_query["id"] = ["x", "y", "z", "w"]
                np.testing.assert_allclose(model.predict(reversed_query, self.users, self.items), pred[::-1])

    def test_simplex_fit(self):
        x = np.array([[1., 5.], [2., 4.], [4., 1.], [5., 2.]])
        expected = np.array([.25, .75])
        weights = fit_weights(x, x @ expected)
        np.testing.assert_allclose(weights, expected, atol=1e-6)
        self.assertAlmostEqual(float(weights.sum()), 1.)
        self.assertTrue((weights >= 0).all())

    def test_submission_reorders_and_clips(self):
        sample = pd.DataFrame({"id": ["b", "a"], "rating": [3., 3.]})
        test = pd.DataFrame({"id": ["a", "b"]})
        out = aligned_submission(sample, test, np.array([8., -2.]))
        self.assertEqual(out.id.tolist(), ["b", "a"])
        self.assertEqual(out.rating.tolist(), [1., 5.])
        with self.assertRaises(ValueError):
            aligned_submission(sample, test, np.array([np.nan, 3.]))


if __name__ == "__main__":
    unittest.main()
