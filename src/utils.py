import json
import os
import time
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
CACHE_DIR = os.path.join(PROJECT_DIR, 'cache')
OUT_DIR = os.path.join(PROJECT_DIR, 'outputs')
LOG_DIR = os.path.join(OUT_DIR, 'logs')

for d in (CACHE_DIR, OUT_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


def clip_preds(p, low=1.0, high=5.0):
    return np.clip(np.asarray(p, dtype=np.float64), low, high)


def load_raw_data():
    train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    items = pd.read_csv(os.path.join(DATA_DIR, 'items.csv'))
    sub = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))
    return train, test, users, items, sub


def build_id_maps(users, items):
    # Deterministic sorted integer mappings for ALL metadata users and items
    user_ids = sorted(users['user_id'].unique())
    item_ids = sorted(items['item_id'].unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    i2idx = {it: i for i, it in enumerate(item_ids)}
    return u2idx, i2idx, user_ids, item_ids


def parse_item_genres(items):
    """Return sorted genre list and binary matrix (n_items, n_genres) aligned to items index."""
    all_genres = sorted({g for s in items['genres'].fillna('') for g in s.split('|') if g})
    g2idx = {g: i for i, g in enumerate(all_genres)}
    mat = np.zeros((len(items), len(all_genres)), dtype=np.float32)
    for r, s in enumerate(items['genres'].fillna('')):
        for g in s.split('|'):
            if g:
                mat[r, g2idx[g]] = 1.0
    return all_genres, mat


def make_temporal_split(train_df, val_frac=0.2, seed=42):
    """
    Exact replica of the train/test split structure:
    For each user, sort by `day` (with deterministic pseudo-random tie-breaking),
    assign the last `round(val_frac * n_user)` ratings to validation.
    Returns (tr_df, val_df) reset_index with original columns + `orig_idx`.
    """
    df = train_df.copy()
    df['orig_idx'] = np.arange(len(df), dtype=np.int32)
    rng = np.random.default_rng(seed)
    df['_tie'] = rng.random(len(df))
    df = df.sort_values(['user_id', 'day', '_tie'], kind='mergesort')

    grp_size = df.groupby('user_id', sort=False)['orig_idx'].transform('size').values
    grp_rank = df.groupby('user_id', sort=False).cumcount().values
    val_n = np.round(val_frac * grp_size).astype(np.int32)
    # Ensure every user keeps at least 1 row in train and 1 row in val
    val_n = np.clip(val_n, 1, grp_size - 1)
    is_val = grp_rank >= (grp_size - val_n)

    tr_df = df.loc[~is_val].drop(columns=['_tie']).sort_values('orig_idx').reset_index(drop=True)
    val_df = df.loc[is_val].drop(columns=['_tie']).sort_values('orig_idx').reset_index(drop=True)
    return tr_df, val_df


def add_indices(df, u2idx, i2idx):
    out = df.copy()
    out['u'] = out['user_id'].map(u2idx).astype(np.int32)
    out['i'] = out['item_id'].map(i2idx).astype(np.int32)
    return out


def save_preds(name, val_pred=None, test_pred=None, meta=None):
    if val_pred is not None:
        np.save(os.path.join(CACHE_DIR, f'{name}_val.npy'), np.asarray(val_pred, dtype=np.float64))
    if test_pred is not None:
        np.save(os.path.join(CACHE_DIR, f'{name}_test.npy'), np.asarray(test_pred, dtype=np.float64))
    if meta is not None:
        with open(os.path.join(CACHE_DIR, f'{name}_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


def load_preds(name, kind='val'):
    return np.load(os.path.join(CACHE_DIR, f'{name}_{kind}.npy'))


def log_line(msg, logfile=None):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def fit_bias_model(u, i, r, n_users, n_items, reg_u=5.0, reg_i=15.0, n_iter=20,
                   item_prior=None, prior_reg=0.0):
    """
    Alternating regularized bias solver:
        r_hat = mu + b_u + b_i
    If `item_prior` is provided (length n_items, e.g., genre+year ridge prediction - mu),
    b_i shrinks toward item_prior instead of 0!
    """
    mu = float(np.mean(r))
    b_u = np.zeros(n_users, dtype=np.float64)
    b_i = np.zeros(n_items, dtype=np.float64)
    if item_prior is not None:
        b_i = item_prior.copy()

    u_cnt = np.bincount(u, minlength=n_users).astype(np.float64)
    i_cnt = np.bincount(i, minlength=n_items).astype(np.float64)

    for _ in range(n_iter):
        res_i = r - mu - b_u[u]
        sum_i = np.bincount(i, weights=res_i, minlength=n_items)
        if item_prior is not None and prior_reg > 0:
            b_i = (sum_i + prior_reg * item_prior) / (i_cnt + prior_reg + reg_i)
        else:
            b_i = sum_i / (i_cnt + reg_i)

        res_u = r - mu - b_i[i]
        sum_u = np.bincount(u, weights=res_u, minlength=n_users)
        b_u = sum_u / (u_cnt + reg_u)

    return mu, b_u, b_i


def fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_items, alpha=100.0):
    """
    Fit a Ridge regression on item metadata (year splines/bins + 18 genres)
    to predict item bias residual for warm AND cold-start items!
    """
    from sklearn.linear_model import Ridge

    items_s = items_df.copy()
    items_s['i'] = items_s['item_id'].map(i2idx)
    items_s = items_s.sort_values('i').reset_index(drop=True)
    _, genre_mat = parse_item_genres(items_s)

    yr = items_s['year'].values.astype(np.float64)
    yr_norm = (yr - 1986.0) / 17.0
    decades = np.column_stack([
        (yr < 1950).astype(np.float64),
        ((yr >= 1950) & (yr < 1965)).astype(np.float64),
        ((yr >= 1965) & (yr < 1975)).astype(np.float64),
        ((yr >= 1975) & (yr < 1982)).astype(np.float64),
        ((yr >= 1982) & (yr < 1988)).astype(np.float64),
        ((yr >= 1988) & (yr < 1993)).astype(np.float64),
        ((yr >= 1993) & (yr < 1997)).astype(np.float64),
        (yr >= 1997).astype(np.float64),
    ])
    X_item = np.hstack([genre_mat, yr_norm[:, None], (yr_norm ** 2)[:, None], decades])

    # Aggregate user-adjusted residual per item
    res = r_tr - mu - b_u[u_tr]
    i_cnt = np.bincount(i_tr, minlength=n_items).astype(np.float64)
    i_sum = np.bincount(i_tr, weights=res, minlength=n_items)
    seen = i_cnt > 0
    y_item = np.zeros(n_items, dtype=np.float64)
    y_item[seen] = i_sum[seen] / i_cnt[seen]

    # Weight by item count (capped so megahits don't dominate)
    w = np.sqrt(np.minimum(i_cnt[seen], 500.0))
    model = Ridge(alpha=alpha)
    model.fit(X_item[seen], y_item[seen], sample_weight=w)
    prior = model.predict(X_item)
    return prior


if __name__ == '__main__':
    train, test, users, items, sub = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    n_u, n_i = len(u2idx), len(i2idx)
    print(f"Split OK: tr={len(tr)}, val={len(val)}, ratio={len(val)/len(train):.4f}")
    print(f"Users in tr/val: {tr['user_id'].nunique()}/{val['user_id'].nunique()}")
    tr_items = set(tr['item_id'])
    cold_mask = ~val['item_id'].isin(tr_items)
    print(f"Cold items in val: {val.loc[cold_mask, 'item_id'].nunique()} items, {cold_mask.sum()} rows")
    # Verify exact global mean & constant baseline RMSE
    tr_mu = tr['rating'].mean()
    print(f"Global mean baseline val RMSE: {rmse(val['rating'], np.full(len(val), tr_mu)):.5f}")
