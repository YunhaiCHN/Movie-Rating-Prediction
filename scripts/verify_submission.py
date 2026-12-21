import os
import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ, 'data')
OUT_DIR = os.path.join(PROJ, 'outputs')
CACHE_DIR = os.path.join(PROJ, 'cache')

sub_path = os.path.join(OUT_DIR, 'submission.csv')
sub = pd.read_csv(sub_path)
samp = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))
tr = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
te = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
it = pd.read_csv(os.path.join(DATA_DIR, 'items.csv'))

print("=== SUBMISSION INTEGRITY CHECK ===")
print("path:", sub_path)
print("shape:", sub.shape, "| cols:", list(sub.columns))
print("NaN:", sub.isna().sum().to_dict())
print("exact id match sample_submission:", (sub['id'].values == samp['id'].values).all())
print("unique ids:", sub['id'].nunique())
print("all finite:", np.isfinite(sub['rating'].values).all())
print("range: [{:.5f}, {:.5f}]".format(sub['rating'].min(), sub['rating'].max()))
print("file size (bytes):", os.path.getsize(sub_path))
print("quantiles:", sub['rating'].quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).round(4).to_dict())
print("head:\n", sub.head(5))
print("tail:\n", sub.tail(3))

print("\n=== TEMPORAL SHIFT & COLD-START CHECK ===")
tr_it = tr.merge(it, on='item_id')
te_it = te.merge(it, on='item_id')
print(f"train item year mean = {tr_it['year'].mean():.2f}, test item year mean = {te_it['year'].mean():.2f}")
print(f"train user mean (weighted by test rows) = {te['user_id'].map(tr.groupby('user_id')['rating'].mean()).mean():.4f}")
print(f"train item mean (weighted by test rows) = {te['item_id'].map(tr.groupby('item_id')['rating'].mean()).mean():.4f}")
print(f"FINAL test pred mean = {sub['rating'].mean():.4f}, std = {sub['rating'].std():.4f}")

tr_items = set(tr['item_id'])
cold_m = ~te['item_id'].isin(tr_items)
print(f"TEST cold items: {te.loc[cold_m, 'item_id'].nunique()} items, {cold_m.sum()} rows")
print(f"  cold pred stats: min={sub.loc[cold_m, 'rating'].min():.3f}, mean={sub.loc[cold_m, 'rating'].mean():.3f}, max={sub.loc[cold_m, 'rating'].max():.3f}")

# Optional cache comparison if cache files exist locally
for name in ['bias', 'item_knn', 'gbdt', 'svdpp']:
    p = os.path.join(CACHE_DIR, f'{name}_test.npy')
    if os.path.exists(p):
        arr = np.load(p)
        print(f"  cache {name:10s} test mean={arr.mean():.4f}, std={arr.std():.4f}")
