import pandas as pd
import numpy as np

import os
data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
tr = pd.read_csv(f'{data}/train.csv')
te = pd.read_csv(f'{data}/test.csv')
it = pd.read_csv(f'{data}/items.csv')
us = pd.read_csv(f'{data}/users.csv')

print("=== CHECK PER-USER SPLIT DETAILS ===")
tr_cnt = tr.groupby('user_id').size()
te_cnt = te.groupby('user_id').size()
tot = tr_cnt + te_cnt
df_u = pd.DataFrame({
    'tr': tr_cnt, 'te': te_cnt, 'tot': tot, 'ratio': te_cnt / tot,
    'tr_max_day': tr.groupby('user_id')['day'].max(),
    'te_min_day': te.groupby('user_id')['day'].min(),
    'te_max_day': te.groupby('user_id')['day'].max(),
})
print(df_u.head(10))
diff = df_u['te_min_day'] - df_u['tr_max_day']
print("\ntest_min_day - train_max_day quantiles:")
print(diff.quantile([0, 0.5, 0.9, 0.95, 0.98, 0.99, 1.0]).to_dict())
print("Exact test_min_day == train_max_day:", (diff == 0).sum(), f"({(diff == 0).mean():.4f})")
print("Users with single day across ALL train+test:", ((df_u['te_max_day'] - tr.groupby('user_id')['day'].min()) == 0).sum())

print("\n=== TEST COUNT vs floor/round/ceil(0.2*tot) ===")
for name, fn in [('floor', np.floor), ('round', np.round), ('ceil', np.ceil)]:
    pred = fn(0.2 * df_u['tot']).astype(int)
    print(f"{name}(0.2*tot) exact match: {(pred == df_u['te']).mean():.4f}, max diff: {(pred - df_u['te']).abs().max()}")

print("\n=== RATING MEAN BY DAY DECILE (IN TRAIN) ===")
tr['day_bin'] = pd.qcut(tr['day'], 10, duplicates='drop')
print(tr.groupby('day_bin', observed=True)['rating'].agg(['count', 'mean', 'std']))

print("\n=== WITHIN-USER TEMPORAL DRIFT ===")
tr_s = tr.sort_values(['user_id', 'day', 'id']).copy()
tr_s['u_rank'] = tr_s.groupby('user_id').cumcount()
tr_s['u_len'] = tr_s.groupby('user_id')['rating'].transform('size')
tr_s['u_pos'] = tr_s['u_rank'] / np.maximum(tr_s['u_len'] - 1, 1)
tr_s['u_mean'] = tr_s.groupby('user_id')['rating'].transform('mean')
tr_s['res'] = tr_s['rating'] - tr_s['u_mean']
tr_s['pos_bin'] = pd.cut(tr_s['u_pos'], np.linspace(0, 1, 6), include_lowest=True)
print(tr_s.groupby('pos_bin', observed=True)['res'].agg(['count', 'mean', 'std']))

print("\n=== WITHIN-USER TEMPORAL AUTOCORRELATION (same user, day vs future rating) ===")
# Compare user mean rating on day < max_day vs day == max_day
tr_max_day = tr.groupby('user_id')['day'].transform('max')
is_last_day = tr['day'] == tr_max_day
print(f"Train rows on user's max_day: {is_last_day.sum()} ({is_last_day.mean():.4f})")
print(f"Mean residual on last_day: {tr_s.loc[is_last_day.reindex(tr_s.index), 'res'].mean():.5f}")

# Check autocorrelation of residuals when split into early/late
tr_s['cut'] = np.floor(tr_s['u_len'] * 0.8).astype(int)
is_val = tr_s['u_rank'] >= tr_s['cut']
print(f"\n=== SIMULATED PER-USER 80/20 TEMPORAL SPLIT ===")
print(f"Inner train: {(~is_val).sum()} mean={tr_s.loc[~is_val, 'rating'].mean():.5f}, day_mean={tr_s.loc[~is_val, 'day'].mean():.2f}")
print(f"Inner val:   {is_val.sum()} mean={tr_s.loc[is_val, 'rating'].mean():.5f}, day_mean={tr_s.loc[is_val, 'day'].mean():.2f}")
inner_tr_items = set(tr_s.loc[~is_val, 'item_id'])
inner_val_cold = ~tr_s.loc[is_val, 'item_id'].isin(inner_tr_items)
print(f"Inner val cold items: {tr_s.loc[is_val & inner_val_cold, 'item_id'].nunique()} items, {inner_val_cold.sum()} rows ({inner_val_cold.mean():.5%})")
# Check inner val user train_count
iv_u_cnt = tr_s.loc[~is_val].groupby('user_id').size()
print("Inner train min user count:", iv_u_cnt.min(), "median:", iv_u_cnt.median())
inner_val_u_cnt = tr_s.loc[is_val, 'user_id'].map(iv_u_cnt)
print("Inner val rows by user inner_train_count:")
print(pd.cut(inner_val_u_cnt, [-1, 19, 49, 99, 199, 499, 10000]).value_counts().sort_index())

print("\n=== RATING MEAN BY ITEM YEAR BIN ===")
tr_it = tr.merge(it, on='item_id')
print(tr_it.groupby(pd.cut(tr_it['year'], [1900, 1960, 1975, 1985, 1990, 1995, 1998, 2000]), observed=True)['rating'].agg(['count', 'mean']))

print("\n=== ITEM RATING COUNTS & TEMPORAL DRIFT (early vs late rating for same item) ===")
tr_is = tr.sort_values(['item_id', 'day']).copy()
tr_is['i_rank'] = tr_is.groupby('item_id').cumcount()
tr_is['i_len'] = tr_is.groupby('item_id')['rating'].transform('size')
tr_is['i_pos'] = tr_is['i_rank'] / np.maximum(tr_is['i_len'] - 1, 1)
tr_is['i_mean'] = tr_is.groupby('item_id')['rating'].transform('mean')
tr_is['res'] = tr_is['rating'] - tr_is['i_mean']
tr_is['pos_bin'] = pd.cut(tr_is['i_pos'], np.linspace(0, 1, 6), include_lowest=True)
print(tr_is.groupby('pos_bin', observed=True)['res'].agg(['count', 'mean', 'std']))

print("\n=== USER DAY-SESSION COUNTS IN TRAIN vs TEST ===")
te_u_max_tr_day = te['user_id'].map(df_u['tr_max_day'])
print("Test rows with day == user_train_max_day:", (te['day'] == te_u_max_tr_day).sum(), f"({(te['day'] == te_u_max_tr_day).mean():.4f})")
print("Test rows with day - user_train_max_day <= 7:", ((te['day'] - te_u_max_tr_day) <= 7).sum(), f"({((te['day'] - te_u_max_tr_day) <= 7).mean():.4f})")
print("Test rows with day - user_train_max_day > 30:", ((te['day'] - te_u_max_tr_day) > 30).sum(), f"({((te['day'] - te_u_max_tr_day) > 30).mean():.4f})")

print("\n=== CHECK IF TRAIN RATING MEAN CHANGES ON SAME-DAY vs LATER-DAY ===")
tr_s['i_mean_in_tr'] = tr_s['item_id'].map(tr_s.loc[~is_val].groupby('item_id')['rating'].mean())
tr_s['u_mean_in_tr'] = tr_s['user_id'].map(tr_s.loc[~is_val].groupby('user_id')['rating'].mean())
tr_s['err_simple'] = tr_s['rating'] - (tr_s['u_mean_in_tr'] + tr_s['i_mean_in_tr'] - tr_s.loc[~is_val, 'rating'].mean())
val_df = tr_s.loc[is_val].copy()
val_df['day_gap'] = val_df['day'] - val_df['user_id'].map(tr_s.loc[~is_val].groupby('user_id')['day'].max())
val_df['gap_bin'] = pd.cut(val_df['day_gap'], [-1, 0, 1, 7, 30, 180, 2000])
print(val_df.groupby('gap_bin', observed=True)['err_simple'].agg(['count', 'mean', lambda x: np.sqrt(np.mean(x**2))]).rename(columns={'<lambda_0>': 'rmse'}))
