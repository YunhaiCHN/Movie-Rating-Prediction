import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices, parse_item_genres,
    fit_bias_model, fit_item_content_prior, rmse, clip_preds, save_preds, log_line, LOG_DIR
)


def _compute_stats_from_history(hist_df, users_df, items_df, genre_mat, n_u, n_i):
    """
    Compute rich, strictly historical user/item/cross-group/temporal stats from hist_df.
    """
    u = hist_df['u'].values
    i = hist_df['i'].values
    r = hist_df['rating'].values.astype(np.float64)
    d = hist_df['day'].values.astype(np.float64)
    g_arr = users_df.set_index('u')['gender_bin'].values
    a_arr = users_df.set_index('u')['age_idx'].values
    o_arr = users_df.set_index('u')['occ_idx'].values

    mu = float(np.mean(r))
    mu, b_u, b_i = fit_bias_model(u, i, r, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=12)
    prior = fit_item_content_prior(u, i, r, mu, b_u, items_df,
                                   dict(zip(items_df['item_id'], items_df['u_item_idx'])), n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u, i, r, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15,
                                  item_prior=prior, prior_reg=3.0)

    res = r - mu - b_u[u] - b_i[i]
    res_u_only = r - mu - b_i[i]  # user preference adjusted for movie quality
    res_i_only = r - mu - b_u[u]  # item quality adjusted for user strictness

    # User basic stats
    u_cnt = np.bincount(u, minlength=n_u).astype(np.float64)
    u_sum = np.bincount(u, weights=r, minlength=n_u)
    u_sum2 = np.bincount(u, weights=r * r, minlength=n_u)
    u_mean = (u_sum + 5.0 * mu) / (u_cnt + 5.0)
    u_var = np.maximum(u_sum2 / np.maximum(u_cnt, 1.0) - (u_sum / np.maximum(u_cnt, 1.0)) ** 2, 0.0)
    u_std = np.sqrt(u_var)
    u_pct5 = (np.bincount(u, weights=(r == 5).astype(np.float64), minlength=n_u) + 1.0) / (u_cnt + 4.0)
    u_pct1 = (np.bincount(u, weights=(r == 1).astype(np.float64), minlength=n_u) + 0.2) / (u_cnt + 4.0)
    u_pct45 = (np.bincount(u, weights=(r >= 4).astype(np.float64), minlength=n_u) + 2.0) / (u_cnt + 4.0)

    # Item basic stats
    i_cnt = np.bincount(i, minlength=n_i).astype(np.float64)
    i_sum = np.bincount(i, weights=r, minlength=n_i)
    i_sum2 = np.bincount(i, weights=r * r, minlength=n_i)
    i_mean = (i_sum + 10.0 * mu) / (i_cnt + 10.0)
    i_var = np.maximum(i_sum2 / np.maximum(i_cnt, 1.0) - (i_sum / np.maximum(i_cnt, 1.0)) ** 2, 0.0)
    i_std = np.sqrt(i_var)
    i_pct5 = (np.bincount(i, weights=(r == 5).astype(np.float64), minlength=n_i) + 2.0) / (i_cnt + 8.0)
    i_pct1 = (np.bincount(i, weights=(r == 1).astype(np.float64), minlength=n_i) + 0.4) / (i_cnt + 8.0)
    i_pct45 = (np.bincount(i, weights=(r >= 4).astype(np.float64), minlength=n_i) + 4.0) / (i_cnt + 8.0)

    # User temporal stats (sorted by day)
    tmp = pd.DataFrame({'u': u, 'i': i, 'd': d, 'r': r, 'res': res, 'res_u': res_u_only})
    tmp = tmp.sort_values(['u', 'd'], kind='mergesort')
    u_min_day = tmp.groupby('u')['d'].first().reindex(range(n_u), fill_value=0.0).values
    u_max_day = tmp.groupby('u')['d'].last().reindex(range(n_u), fill_value=0.0).values
    u_mean_day = tmp.groupby('u')['d'].mean().reindex(range(n_u), fill_value=0.0).values
    u_span = np.maximum(u_max_day - u_min_day, 0.0)

    # Recent user residual means (last 5, 15, 30 ratings) — captures temporal mood drift!
    u_last5 = tmp.groupby('u')['res'].apply(lambda s: s.tail(5).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last15 = tmp.groupby('u')['res'].apply(lambda s: s.tail(15).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last30 = tmp.groupby('u')['res'].apply(lambda s: s.tail(30).mean()).reindex(range(n_u), fill_value=0.0).values
    # Early user residual mean (first 30%) to estimate drift slope!
    u_first_res = tmp.groupby('u')['res'].apply(lambda s: s.head(max(1, len(s) // 3)).mean()).reindex(range(n_u), fill_value=0.0).values
    u_drift = u_last15 - u_first_res

    # User day-count on max_day
    is_max_d = tmp['d'].values == u_max_day[tmp['u'].values]
    u_maxd_res = np.bincount(tmp['u'].values[is_max_d], weights=tmp['res'].values[is_max_d], minlength=n_u)
    u_maxd_cnt = np.bincount(tmp['u'].values[is_max_d], minlength=n_u).astype(np.float64)
    u_maxd_res_mean = u_maxd_res / (u_maxd_cnt + 5.0)

    # Item temporal stats (mean day rated, year-adjusted)
    i_mean_day = tmp.groupby('i')['d'].mean().reindex(range(n_i), fill_value=164.0).values
    i_min_day = tmp.groupby('i')['d'].min().reindex(range(n_i), fill_value=164.0).values

    # Item x gender residual mean (n_i, 2)
    ug = g_arr[u]
    ig_sum = np.zeros((n_i, 2), dtype=np.float64)
    ig_cnt = np.zeros((n_i, 2), dtype=np.float64)
    np.add.at(ig_sum, (i, ug), res)
    np.add.at(ig_cnt, (i, ug), 1.0)
    ig_res = ig_sum / (ig_cnt + 25.0)

    # Item x age_group residual mean (n_i, 7)
    ua = a_arr[u]
    ia_sum = np.zeros((n_i, 7), dtype=np.float64)
    ia_cnt = np.zeros((n_i, 7), dtype=np.float64)
    np.add.at(ia_sum, (i, ua), res)
    np.add.at(ia_cnt, (i, ua), 1.0)
    ia_res = ia_sum / (ia_cnt + 25.0)

    # User x genre residual preference (n_u, 18)
    n_g = genre_mat.shape[1]
    ug_mat = genre_mat[i]  # (N, 18)
    u_g_sum = np.zeros((n_u, n_g), dtype=np.float32)
    u_g_cnt = np.zeros((n_u, n_g), dtype=np.float32)
    # Chunked accumulation for speed & low memory
    step = 100000
    for s in range(0, len(u), step):
        uu = u[s:s + step]
        gg = genre_mat[i[s:s + step]]
        rr = res[s:s + step].astype(np.float32)[:, None]
        np.add.at(u_g_sum, uu, gg * rr)
        np.add.at(u_g_cnt, uu, gg)
    u_g_res = u_g_sum / (u_g_cnt + 8.0)

    # User x year-bucket preference (4 buckets: <1975, 1975-1988, 1988-1995, >=1996)
    yr_all = items_df.sort_values('u_item_idx')['year'].values
    i_yb = np.digitize(yr_all, [1975, 1988, 1996])  # 0..3
    uyb_sum = np.zeros((n_u, 4), dtype=np.float64)
    uyb_cnt = np.zeros((n_u, 4), dtype=np.float64)
    np.add.at(uyb_sum, (u, i_yb[i]), res)
    np.add.at(uyb_cnt, (u, i_yb[i]), 1.0)
    uyb_res = uyb_sum / (uyb_cnt + 10.0)

    # User's average movie year rated (captures classic vs modern taste!)
    u_year_sum = np.bincount(u, weights=yr_all[i], minlength=n_u)
    u_year_mean = (u_year_sum + 5.0 * 1986.0) / (u_cnt + 5.0)

    # Age x genre residual (7, 18) & Occ x genre residual (21, 18)
    ag_sum = np.zeros((7, n_g), dtype=np.float64)
    ag_cnt = np.zeros((7, n_g), dtype=np.float64)
    for g_id in range(n_g):
        m = genre_mat[i, g_id] > 0.5
        np.add.at(ag_sum[:, g_id], ua[m], res[m])
        np.add.at(ag_cnt[:, g_id], ua[m], 1.0)
    ag_res = ag_sum / (ag_cnt + 50.0)

    return {
        'mu': mu, 'b_u': b_u, 'b_i': b_i, 'item_prior': prior,
        'u_cnt': u_cnt, 'u_mean': u_mean, 'u_std': u_std,
        'u_pct5': u_pct5, 'u_pct1': u_pct1, 'u_pct45': u_pct45,
        'i_cnt': i_cnt, 'i_mean': i_mean, 'i_std': i_std,
        'i_pct5': i_pct5, 'i_pct1': i_pct1, 'i_pct45': i_pct45,
        'u_min_day': u_min_day, 'u_max_day': u_max_day, 'u_mean_day': u_mean_day,
        'u_span': u_span, 'u_last5': u_last5, 'u_last15': u_last15, 'u_last30': u_last30,
        'u_drift': u_drift, 'u_maxd_res_mean': u_maxd_res_mean,
        'i_mean_day': i_mean_day, 'i_min_day': i_min_day,
        'ig_res': ig_res, 'ia_res': ia_res, 'u_g_res': u_g_res,
        'uyb_res': uyb_res, 'i_yb': i_yb, 'u_year_mean': u_year_mean,
        'ag_res': ag_res, 'yr_all': yr_all,
    }


def _build_features_from_stats(df, stats, users_df, items_df, genre_mat):
    u = df['u'].values
    i = df['i'].values
    d = df['day'].values.astype(np.float64)

    u_meta = users_df.set_index('u')
    gender = u_meta['gender_bin'].values[u]
    age = u_meta['age_idx'].values[u]
    occ = u_meta['occ_idx'].values[u]

    yr = stats['yr_all'][i]
    n_genres = np.maximum(genre_mat[i].sum(axis=1), 1.0)
    # Average user-genre residual across the movie's genres
    u_g_pref = (stats['u_g_res'][u] * genre_mat[i]).sum(axis=1) / n_genres
    # Max/min genre pref (movie matching a favorite or hated genre!)
    g_mask = genre_mat[i] > 0.5
    u_g_vals = np.where(g_mask, stats['u_g_res'][u], -99.0)
    u_g_max = np.where(g_mask.any(axis=1), u_g_vals.max(axis=1), 0.0)
    u_g_vals_min = np.where(g_mask, stats['u_g_res'][u], 99.0)
    u_g_min = np.where(g_mask.any(axis=1), u_g_vals_min.min(axis=1), 0.0)

    ag_pref = (stats['ag_res'][age] * genre_mat[i]).sum(axis=1) / n_genres

    day_gap = d - stats['u_max_day'][u]
    days_since_first = d - stats['u_min_day'][u]
    day_vs_u_mean = d - stats['u_mean_day'][u]
    day_vs_i_mean = d - stats['i_mean_day'][i]
    yr_diff = yr - stats['u_year_mean'][u]

    base_pred = stats['mu'] + stats['b_u'][u] + stats['b_i'][i]
    u_yb_pref = stats['uyb_res'][u, stats['i_yb'][i]]
    ig_pref = stats['ig_res'][i, gender]
    ia_pref = stats['ia_res'][i, age]

    feats = np.column_stack([
        base_pred,
        stats['b_u'][u],
        stats['b_i'][i],
        stats['item_prior'][i],
        stats['u_mean'][u],
        stats['u_std'][u],
        stats['u_pct5'][u],
        stats['u_pct1'][u],
        stats['u_pct45'][u],
        np.log1p(stats['u_cnt'][u]),
        stats['i_mean'][i],
        stats['i_std'][i],
        stats['i_pct5'][i],
        stats['i_pct1'][i],
        stats['i_pct45'][i],
        np.log1p(stats['i_cnt'][i]),
        (stats['i_cnt'][i] == 0).astype(np.float64),
        # Temporal features
        d,
        day_gap,
        (day_gap == 0).astype(np.float64),
        np.log1p(np.maximum(day_gap, 0.0)),
        days_since_first,
        stats['u_span'][u],
        day_vs_u_mean,
        day_vs_i_mean,
        d - stats['i_min_day'][i],
        stats['u_last5'][u],
        stats['u_last15'][u],
        stats['u_last30'][u],
        stats['u_drift'][u],
        stats['u_maxd_res_mean'][u],
        # Interaction & preference features
        u_g_pref,
        u_g_max,
        u_g_min,
        ag_pref,
        ig_pref,
        ia_pref,
        u_yb_pref,
        # User/Item metadata
        gender,
        age,
        occ,
        yr,
        yr_diff,
        stats['u_year_mean'][u],
        n_genres,
    ])
    # Also append raw genre multi-hot vector (18 dims)
    feats = np.hstack([feats, genre_mat[i]]).astype(np.float32)
    return feats, base_pred


def prepare_meta(users_df, items_df, u2idx, i2idx):
    us = users_df.copy()
    us['u'] = us['user_id'].map(u2idx).astype(np.int32)
    us['gender_bin'] = (us['gender'] == 'M').astype(np.int32)
    age_map = {a: k for k, a in enumerate(sorted(us['age_group'].unique()))}
    occ_map = {o: k for k, o in enumerate(sorted(us['occupation'].unique()))}
    us['age_idx'] = us['age_group'].map(age_map).astype(np.int32)
    us['occ_idx'] = us['occupation'].map(occ_map).astype(np.int32)

    it = items_df.copy()
    it['u_item_idx'] = it['item_id'].map(i2idx).astype(np.int32)
    it = it.sort_values('u_item_idx').reset_index(drop=True)
    genre_names, genre_mat = parse_item_genres(it)
    return us, it, genre_names, genre_mat


FEATURE_NAMES = [
    'base_pred', 'b_u', 'b_i', 'item_prior',
    'u_mean', 'u_std', 'u_pct5', 'u_pct1', 'u_pct45', 'log_u_cnt',
    'i_mean', 'i_std', 'i_pct5', 'i_pct1', 'i_pct45', 'log_i_cnt', 'is_cold_item',
    'day', 'day_gap', 'is_same_day', 'log_day_gap', 'days_since_first', 'u_span',
    'day_vs_u_mean', 'day_vs_i_mean', 'item_days_since_first',
    'u_last5', 'u_last15', 'u_last30', 'u_drift', 'u_maxd_res_mean',
    'u_g_pref', 'u_g_max', 'u_g_min', 'ag_pref', 'ig_pref', 'ia_pref', 'u_yb_pref',
    'gender', 'age_idx', 'occ_idx', 'year', 'yr_diff', 'u_year_mean', 'n_genres',
]


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      n_folds=5, max_iter=350, learning_rate=0.05,
                      max_leaf_nodes=63, min_samples_leaf=80, l2_regularization=5.0,
                      seed=42, return_model=False):
    n_u, n_i = len(u2idx), len(i2idx)
    us, it, genre_names, genre_mat = prepare_meta(users_df, items_df, u2idx, i2idx)

    # 1) Build strictly OOF features for tr_df so target-encoded stats never leak!
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    X_tr_list = []
    y_res_tr = np.zeros(len(tr_df), dtype=np.float64)
    y_raw = tr_df['rating'].values.astype(np.float64)
    idx_order = np.zeros(len(tr_df), dtype=np.int32)

    X_tr = None
    for fold, (in_idx, out_idx) in enumerate(kf.split(tr_df)):
        st = _compute_stats_from_history(tr_df.iloc[in_idx], us, it, genre_mat, n_u, n_i)
        Xf, base_f = _build_features_from_stats(tr_df.iloc[out_idx], st, us, it, genre_mat)
        if X_tr is None:
            X_tr = np.empty((len(tr_df), Xf.shape[1]), dtype=np.float32)
        X_tr[out_idx] = Xf
        y_res_tr[out_idx] = y_raw[out_idx] - base_f

    # 2) Build prediction features using FULL tr_df history
    st_full = _compute_stats_from_history(tr_df, us, it, genre_mat, n_u, n_i)
    X_pr, base_pr = _build_features_from_stats(pred_df, st_full, us, it, genre_mat)

    # Categorical feature indices: gender(38), age_idx(39), occ_idx(40)
    cat_idx = [38, 39, 40]
    model = HistGradientBoostingRegressor(
        loss='squared_error',
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        categorical_features=cat_idx,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(X_tr, y_res_tr)
    pred = clip_preds(base_pr + model.predict(X_pr))
    if return_model:
        return pred, model, FEATURE_NAMES + [f'genre_{g}' for g in genre_names]
    return pred


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_gbdt.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Model 7: Tabular + Metadata + Temporal GBDT (HistGBM) ===", logfile)
    pred, model, feat_names = train_and_predict(
        tr, val, users, items, u2idx, i2idx,
        n_folds=5, max_iter=400, learning_rate=0.05,
        max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=10.0,
        seed=42, return_model=True
    )
    score = rmse(y_val, pred)
    log_line(f"  Config 1 (leaf=63, lr=0.05, l2=10, iters={model.n_iter_}): val RMSE = {score:.6f}", logfile)

    best_rmse, best_pred, best_params = score, pred, {
        'n_folds': 5, 'max_iter': 400, 'learning_rate': 0.05,
        'max_leaf_nodes': 63, 'min_samples_leaf': 100, 'l2_regularization': 10.0
    }

    # Quick comparison with deeper/more regularized tree
    # Reuse OOF features for speed!
    n_u, n_i = len(u2idx), len(i2idx)
    us, it, genre_names, genre_mat = prepare_meta(users, items, u2idx, i2idx)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_res_tr = np.zeros(len(tr), dtype=np.float64)
    y_raw = tr['rating'].values.astype(np.float64)
    X_tr = None
    for fold, (in_idx, out_idx) in enumerate(kf.split(tr)):
        st = _compute_stats_from_history(tr.iloc[in_idx], us, it, genre_mat, n_u, n_i)
        Xf, base_f = _build_features_from_stats(tr.iloc[out_idx], st, us, it, genre_mat)
        if X_tr is None:
            X_tr = np.empty((len(tr), Xf.shape[1]), dtype=np.float32)
        X_tr[out_idx] = Xf
        y_res_tr[out_idx] = y_raw[out_idx] - base_f
    st_full = _compute_stats_from_history(tr, us, it, genre_mat, n_u, n_i)
    X_val, base_val = _build_features_from_stats(val, st_full, us, it, genre_mat)

    for leaves, min_leaf, l2, lr in [
        (31, 150, 20.0, 0.04),
        (127, 150, 20.0, 0.04),
        (63, 200, 30.0, 0.03),
    ]:
        m = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=lr, max_iter=500,
            max_leaf_nodes=leaves, min_samples_leaf=min_leaf, l2_regularization=l2,
            categorical_features=[38, 39, 40], early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25, random_state=42
        )
        m.fit(X_tr, y_res_tr)
        p = clip_preds(base_val + m.predict(X_val))
        s = rmse(y_val, p)
        log_line(f"  Config (leaf={leaves}, min={min_leaf}, l2={l2}, lr={lr}, iters={m.n_iter_}): val RMSE = {s:.6f}", logfile)
        if s < best_rmse:
            best_rmse, best_pred = s, p
            best_params = {
                'n_folds': 5, 'max_iter': 500, 'learning_rate': lr,
                'max_leaf_nodes': leaves, 'min_samples_leaf': min_leaf, 'l2_regularization': l2
            }

    save_preds('gbdt', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE gbdt in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
