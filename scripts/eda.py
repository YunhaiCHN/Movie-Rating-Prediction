import importlib
import importlib.util
import os
import platform
import numpy as np
import pandas as pd

print("=== SYSTEM INFO ===")
print("Python:", platform.python_version())
print("OS:", platform.platform())
print("CPU count:", os.cpu_count())

pkgs = ['numpy', 'pandas', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'catboost',
        'optuna', 'torch', 'matplotlib', 'seaborn', 'polars', 'numba', 'surprise', 'implicit']
print("\n=== PACKAGES ===")
for p in pkgs:
    spec = importlib.util.find_spec(p)
    if spec is None:
        print(f"{p}: MISSING")
    else:
        try:
            m = importlib.import_module(p)
            ver = getattr(m, '__version__', 'installed')
            extra = ""
            if p == 'torch':
                extra = f" (cuda={m.cuda.is_available()}" + (f", {m.cuda.get_device_name(0)}" if m.cuda.is_available() else "") + ")"
            print(f"{p}: {ver}{extra}")
        except Exception as e:
            print(f"{p}: ERROR ({e})")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
items = pd.read_csv(os.path.join(DATA_DIR, 'items.csv'))
sub = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))

print("\n=== SHAPES ===")
print("train:", train.shape, list(train.columns))
print("test:", test.shape, list(test.columns))
print("users:", users.shape, list(users.columns))
print("items:", items.shape, list(items.columns))
print("sample_submission:", sub.shape, list(sub.columns))

print("\n=== HEADS ===")
print("train:\n", train.head(3))
print("test:\n", test.head(3))
print("users:\n", users.head(3))
print("items:\n", items.head(3))
print("sub:\n", sub.head(3))

print("\n=== MISSING VALUES ===")
for name, df in [('train', train), ('test', test), ('users', users), ('items', items)]:
    na = df.isna().sum()
    print(f"{name}: {dict(na[na > 0]) if (na > 0).any() else 'None'}")

print("\n=== RATING DISTRIBUTION ===")
print(train['rating'].value_counts().sort_index())
print(f"mean={train['rating'].mean():.6f}, std={train['rating'].std():.6f}")

print("\n=== TEMPORAL DISTRIBUTION (day) ===")
print("train day:", train['day'].describe().to_dict())
print("test  day:", test['day'].describe().to_dict())
print("train day quantiles:", train['day'].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 1.0]).to_dict())
print("test  day quantiles:", test['day'].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 1.0]).to_dict())

print("\n=== USER & ITEM OVERLAP (CRITICAL FOR CV DESIGN!) ===")
train_users = set(train['user_id'])
test_users = set(test['user_id'])
all_meta_users = set(users['user_id'])

train_items = set(train['item_id'])
test_items = set(test['item_id'])
all_meta_items = set(items['item_id'])

print(f"Users: train={len(train_users)}, test={len(test_users)}, meta={len(all_meta_users)}")
print(f"  test users NOT in train: {len(test_users - train_users)} (rows: {(~test['user_id'].isin(train_users)).sum()})")
print(f"  test users NOT in meta:  {len(test_users - all_meta_users)}")
print(f"  train users NOT in test: {len(train_users - test_users)}")

print(f"Items: train={len(train_items)}, test={len(test_items)}, meta={len(all_meta_items)}")
print(f"  test items NOT in train: {len(test_items - train_items)} (rows: {(~test['item_id'].isin(train_items)).sum()})")
print(f"  test items NOT in meta:  {len(test_items - all_meta_items)}")
print(f"  train items NOT in test: {len(train_items - test_items)}")

print("\n=== DUPLICATE PAIRS CHECK ===")
print("train dup (user_id, item_id):", train.duplicated(['user_id', 'item_id']).sum())
print("test dup (user_id, item_id):", test.duplicated(['user_id', 'item_id']).sum())
tr_pairs = set(zip(train['user_id'], train['item_id']))
te_pairs = set(zip(test['user_id'], test['item_id']))
print("overlap (user_id, item_id) train/test:", len(tr_pairs & te_pairs))
print("test ids match sample_sub exactly:", (test['id'].values == sub['id'].values).all())

print("\n=== SPLIT STRUCTURE ANALYSIS ===")
# Check per-user temporal split vs global temporal split vs random split!
u_tr_max = train.groupby('user_id')['day'].max()
u_te_min = test.groupby('user_id')['day'].min()
common_u = u_tr_max.index.intersection(u_te_min.index)
print(f"Among {len(common_u)} common users:")
print(f"  test_min_day >= train_max_day: {(u_te_min[common_u] >= u_tr_max[common_u]).sum()} ({(u_te_min[common_u] >= u_tr_max[common_u]).mean():.4f})")
print(f"  test_min_day >  train_max_day: {(u_te_min[common_u] >  u_tr_max[common_u]).sum()} ({(u_te_min[common_u] >  u_tr_max[common_u]).mean():.4f})")

# Ratio of test/(train+test) per user
u_tr_cnt = train.groupby('user_id').size()
u_te_cnt = test.groupby('user_id').size()
u_tot = (u_tr_cnt.add(u_te_cnt, fill_value=0))
u_ratio = u_te_cnt.reindex(u_tot.index, fill_value=0) / u_tot
print("\nPer-user test fraction stats:")
print(u_ratio.describe().to_dict())
print("Users with 0 test rows:", (u_ratio == 0).sum())
print("Users with 100% test rows:", (u_ratio == 1).sum())

# Train user history count distribution
print("\nTrain user count stats:", u_tr_cnt.describe().to_dict())
print("Train user count quantiles:", u_tr_cnt.quantile([0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]).to_dict())

# Test rows grouped by user train history count
test_u_cnt = test['user_id'].map(u_tr_cnt).fillna(0)
bins = [-1, 0, 19, 49, 99, 199, 499, 10000]
print("\nTest rows by user train_count bin:")
print(pd.cut(test_u_cnt, bins).value_counts().sort_index())

# Train item count distribution
i_tr_cnt = train.groupby('item_id').size()
test_i_cnt = test['item_id'].map(i_tr_cnt).fillna(0)
print("\nTrain item count stats:", i_tr_cnt.describe().to_dict())
print("Test rows by item train_count bin:")
print(pd.cut(test_i_cnt, [-1, 0, 4, 19, 49, 99, 499, 10000]).value_counts().sort_index())

# Day distribution comparison: test vs train by day bucket
print("\nFraction of rows in test by day decile (over combined):")
comb = pd.concat([train[['day']].assign(is_test=0), test[['day']].assign(is_test=1)], ignore_index=True)
comb['day_bin'] = pd.qcut(comb['day'], 10, duplicates='drop')
print(comb.groupby('day_bin', observed=True)['is_test'].agg(['count', 'mean']))

# Check users/items attributes
print("\n=== USER ATTRIBUTES ===")
print("gender:", users['gender'].value_counts(dropna=False).to_dict())
print("age_group:", users['age_group'].value_counts(dropna=False).sort_index().to_dict())
print("occupation nunique:", users['occupation'].nunique())

print("\n=== ITEM ATTRIBUTES ===")
print("year:", items['year'].describe().to_dict())
all_genres = set()
for g in items['genres'].dropna():
    all_genres.update(g.split('|'))
print(f"genres count ({len(all_genres)}):", sorted(all_genres))
