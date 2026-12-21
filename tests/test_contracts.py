import os
import sys
import unittest
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.utils import (
    rmse, mae, clip_preds, parse_item_genres, make_temporal_split,
    fit_bias_model, fit_item_content_prior
)


class TestContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        rows = []
        for u_idx in range(10):
            uid = f'u_{u_idx:04d}'
            n = 15 + u_idx * 2
            days = np.sort(rng.integers(0, 50, size=n))
            for k, d in enumerate(days):
                rows.append({
                    'id': f'r_{u_idx}_{k}',
                    'user_id': uid,
                    'item_id': f'm_{int(rng.integers(0, 12)):04d}',
                    'day': int(d),
                    'rating': int(rng.integers(1, 6)),
                })
        self.train = pd.DataFrame(rows)
        self.items = pd.DataFrame({
            'item_id': [f'm_{i:04d}' for i in range(15)],
            'year': np.linspace(1970, 2000, 15).astype(int),
            'genres': ['Action|Comedy' if i % 2 == 0 else 'Drama|Romance' for i in range(15)],
        })

    def test_metrics_and_clipping(self):
        y = np.array([1.0, 3.0, 5.0])
        p = np.array([0.0, 3.0, 6.0])
        pc = clip_preds(p)
        self.assertEqual(pc.tolist(), [1.0, 3.0, 5.0])
        self.assertAlmostEqual(rmse(y, pc), 0.0, places=9)
        self.assertAlmostEqual(mae(y, pc), 0.0, places=9)

    def test_temporal_split_rule(self):
        tr, val = make_temporal_split(self.train, val_frac=0.2, seed=42)
        self.assertEqual(len(tr) + len(val), len(self.train))
        self.assertEqual(set(tr['user_id']), set(val['user_id']))
        tr_max = tr.groupby('user_id')['day'].max()
        val_min = val.groupby('user_id')['day'].min()
        self.assertTrue((val_min >= tr_max).all())
        tr_cnt = tr.groupby('user_id').size()
        val_cnt = val.groupby('user_id').size()
        expected = np.round(0.2 * (tr_cnt + val_cnt)).astype(int)
        self.assertTrue((val_cnt == expected).all())

    def test_parse_genres_and_cold_item_prior(self):
        names, mat = parse_item_genres(self.items)
        self.assertEqual(names, ['Action', 'Comedy', 'Drama', 'Romance'])
        self.assertEqual(mat.shape, (15, 4))
        i2idx = {f'm_{i:04d}': i for i in range(15)}
        u2idx = {f'u_{u:04d}': u for u in range(10)}
        u_arr = self.train['user_id'].map(u2idx).values
        i_arr = self.train['item_id'].map(i2idx).values
        r_arr = self.train['rating'].values.astype(float)
        mu, b_u, _ = fit_bias_model(u_arr, i_arr, r_arr, 10, 15, reg_u=2.0, reg_i=5.0, n_iter=5)
        prior = fit_item_content_prior(u_arr, i_arr, r_arr, mu, b_u, self.items, i2idx, 15, alpha=10.0)
        self.assertEqual(prior.shape, (15,))
        self.assertTrue(np.isfinite(prior).all())

    def test_module_imports(self):
        for mod in ['src.models.bias', 'src.models.slope_one', 'src.models.item_knn',
                    'src.models.user_knn', 'src.models.ease', 'src.models.als_mf',
                    'src.models.gbdt', 'src.models.svdpp']:
            __import__(mod)


if __name__ == '__main__':
    unittest.main()
