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
from src.models.gbdt import prepare_meta


def _compute_rich_stats_v2(hist_df, users_df, items_df, genre_mat, n_u, n_i):
    u = hist_df['u'].values
    i = hist_df['i'].values
    r = hist_df['rating'].values.astype(np.float64)
    d = hist_df['day'].values.astype(np.float64)
    g_arr = users_df.set_index('u')['gender_bin'].values
    a_arr = users_df.set_index('u')['age_idx'].values
    o_arr = users_df.set_index('u')['occ_idx'].values

    mu, b_u, _ = fit_bias_model(u, i, r, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=12)
    prior = fit_item_content_prior(u, i, r, mu, b_u, items_df,
                                   dict(zip(items_df['item_id'], items_df['u_item_idx'])), n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u, i, r, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15,
                                  item_prior=prior, prior_reg=3.0)
    res = r - mu - b_u[u] - b_i[i]

    # Basic user/item stats
    u_cnt = np.bincount(u, minlength=n_u).astype(np.float64)
    u_sum = np.bincount(u, weights=r, minlength=n_u)
    u_s2 = np.bincount(u, weights=r * r, minlength=n_u)
    u_mean = (u_sum + 5.0 * mu) / (u_cnt + 5.0)
    u_std = np.sqrt(np.maximum(u_s2 / np.maximum(u_cnt, 1.0) - (u_sum / np.maximum(u_cnt, 1.0)) ** 2, 0.0))
    u_res_std = np.sqrt(np.bincount(u, weights=res * res, minlength=n_u) / np.maximum(u_cnt, 1.0))
    u_pct5 = (np.bincount(u, weights=(r == 5).astype(np.float64), minlength=n_u) + 1.0) / (u_cnt + 4.0)
    u_pct1 = (np.bincount(u, weights=(r == 1).astype(np.float64), minlength=n_u) + 0.2) / (u_cnt + 4.0)
    u_pct45 = (np.bincount(u, weights=(r >= 4).astype(np.float64), minlength=n_u) + 2.0) / (u_cnt + 4.0)

    i_cnt = np.bincount(i, minlength=n_i).astype(np.float64)
    i_sum = np.bincount(i, weights=r, minlength=n_i)
    i_s2 = np.bincount(i, weights=r * r, minlength=n_i)
    i_mean = (i_sum + 10.0 * mu) / (i_cnt + 10.0)
    i_std = np.sqrt(np.maximum(i_s2 / np.maximum(i_cnt, 1.0) - (i_sum / np.maximum(i_cnt, 1.0)) ** 2, 0.0))
    i_res_std = np.sqrt(np.bincount(i, weights=res * res, minlength=n_i) / np.maximum(i_cnt, 1.0))
    i_pct5 = (np.bincount(i, weights=(r == 5).astype(np.float64), minlength=n_i) + 2.0) / (i_cnt + 8.0)
    i_pct1 = (np.bincount(i, weights=(r == 1).astype(np.float64), minlength=n_i) + 0.4) / (i_cnt + 8.0)
    i_pct45 = (np.bincount(i, weights=(r >= 4).astype(np.float64), minlength=n_i) + 4.0) / (i_cnt + 8.0)

    # Temporal user stats
    tmp = pd.DataFrame({'u': u, 'i': i, 'd': d, 'res': res}).sort_values(['u', 'd'], kind='mergesort')
    u_min_day = tmp.groupby('u')['d'].first().reindex(range(n_u), fill_value=0.0).values
    u_max_day = tmp.groupby('u')['d'].last().reindex(range(n_u), fill_value=0.0).values
    u_mean_day = tmp.groupby('u')['d'].mean().reindex(range(n_u), fill_value=0.0).values
    u_span = np.maximum(u_max_day - u_min_day, 0.0)

    # Exponentially weighted & tail user residual stats
    u_last5 = tmp.groupby('u')['res'].apply(lambda s: s.tail(5).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last15 = tmp.groupby('u')['res'].apply(lambda s: s.tail(15).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last30 = tmp.groupby('u')['res'].apply(lambda s: s.tail(30).mean()).reindex(range(n_u), fill_value=0.0).values
    u_first = tmp.groupby('u')['res'].apply(lambda s: s.head(max(1, len(s) // 3)).mean()).reindex(range(n_u), fill_value=0.0).values
    u_drift = u_last15 - u_first

    # Same-day session stats map: (u, day) -> (sum_res, count) — huge signal r=0.221!
    ud_grp = tmp.groupby(['u', 'd'], sort=False)['res'].agg(['sum', 'count'])
    ud_sum_map = ud_grp['sum'].to_dict()
    ud_cnt_map = ud_grp['count'].to_dict()

    # Item temporal stats
    tmp_i = pd.DataFrame({'i': i, 'd': d, 'res': res}).sort_values(['i', 'd'], kind='mergesort')
    i_mean_day = tmp_i.groupby('i')['d'].mean().reindex(range(n_i), fill_value=164.0).values
    i_min_day = tmp_i.groupby('i')['d'].min().reindex(range(n_i), fill_value=164.0).values
    i_last25 = tmp_i.groupby('i')['res'].apply(lambda s: s.tail(25).mean()).reindex(range(n_i), fill_value=0.0).values
    i_first_r = tmp_i.groupby('i')['res'].apply(lambda s: s.head(max(1, len(s) // 3)).mean()).reindex(range(n_i), fill_value=0.0).values
    i_drift = i_last25 - i_first_r

    # Cross demographic x item
    ug, ua, uo = g_arr[u], a_arr[u], o_arr[u]
    ig_sum = np.zeros((n_i, 2)); ig_cnt = np.zeros((n_i, 2))
    np.add.at(ig_sum, (i, ug), res); np.add.at(ig_cnt, (i, ug), 1.0)
    ig_res = ig_sum / (ig_cnt + 25.0)

    ia_sum = np.zeros((n_i, 7)); ia_cnt = np.zeros((n_i, 7))
    np.add.at(ia_sum, (i, ua), res); np.add.at(ia_cnt, (i, ua), 1.0)
    ia_res = ia_sum / (ia_cnt + 25.0)

    # User x genre residual
    n_g = genre_mat.shape[1]
    u_g_sum = np.zeros((n_u, n_g), dtype=np.float32)
    u_g_cnt = np.zeros((n_u, n_g), dtype=np.float32)
    for s in range(0, len(u), 100000):
        uu = u[s:s + 100000]
        gg = genre_mat[i[s:s + 100000]]
        rr = res[s:s + 100000].astype(np.float32)[:, None]
        np.add.at(u_g_sum, uu, gg * rr)
        np.add.at(u_g_cnt, uu, gg)
    u_g_res = u_g_sum / (u_g_cnt + 8.0)

    # Age x genre & Occ x genre & Gender x genre
    ag_sum = np.zeros((7, n_g)); ag_cnt = np.zeros((7, n_g))
    og_sum = np.zeros((21, n_g)); og_cnt = np.zeros((21, n_g))
    gg_sum = np.zeros((2, n_g)); gg_cnt = np.zeros((2, n_g))
    for g_id in range(n_g):
        m = genre_mat[i, g_id] > 0.5
        np.add.at(ag_sum[:, g_id], ua[m], res[m]); np.add.at(ag_cnt[:, g_id], ua[m], 1.0)
        np.add.at(og_sum[:, g_id], uo[m], res[m]); np.add.at(og_cnt[:, g_id], uo[m], 1.0)
        np.add.at(gg_sum[:, g_id], ug[m], res[m]); np.add.at(gg_cnt[:, g_id], ug[m], 1.0)
    ag_res = ag_sum / (ag_cnt + 50.0)
    og_res = og_sum / (og_cnt + 50.0)
    gg_res = gg_sum / (gg_cnt + 50.0)

    # User x year-bucket (6 buckets) + user mean movie year
    yr_all = items_df.sort_values('u_item_idx')['year'].values
    i_yb = np.digitize(yr_all, [1965, 1978, 1986, 1992, 1997])  # 0..5
    uyb_sum = np.zeros((n_u, 6)); uyb_cnt = np.zeros((n_u, 6))
    np.add.at(uyb_sum, (u, i_yb[i]), res); np.add.at(uyb_cnt, (u, i_yb[i]), 1.0)
    uyb_res = uyb_sum / (uyb_cnt + 10.0)

    u_year_mean = (np.bincount(u, weights=yr_all[i], minlength=n_u) + 5.0 * 1986.0) / (u_cnt + 5.0)
    # Age x year-bucket
    ayb_sum = np.zeros((7, 6)); ayb_cnt = np.zeros((7, 6))
    np.add.at(ayb_sum, (ua, i_yb[i]), res); np.add.at(ayb_cnt, (ua, i_yb[i]), 1.0)
    ayb_res = ayb_sum / (ayb_cnt + 50.0)

    return {
        'mu': mu, 'b_u': b_u, 'b_i': b_i, 'item_prior': prior,
        'u_cnt': u_cnt, 'u_mean': u_mean, 'u_std': u_std, 'u_res_std': u_res_std,
        'u_pct5': u_pct5, 'u_pct1': u_pct1, 'u_pct45': u_pct45,
        'i_cnt': i_cnt, 'i_mean': i_mean, 'i_std': i_std, 'i_res_std': i_res_std,
        'i_pct5': i_pct5, 'i_pct1': i_pct1, 'i_pct45': i_pct45,
        'u_min_day': u_min_day, 'u_max_day': u_max_day, 'u_mean_day': u_mean_day,
        'u_span': u_span, 'u_last5': u_last5, 'u_last15': u_last15, 'u_last30': u_last30,
        'u_drift': u_drift, 'ud_sum_map': ud_sum_map, 'ud_cnt_map': ud_cnt_map,
        'i_mean_day': i_mean_day, 'i_min_day': i_min_day, 'i_last25': i_last25, 'i_drift': i_drift,
        'ig_res': ig_res, 'ia_res': ia_res, 'u_g_res': u_g_res,
        'ag_res': ag_res, 'og_res': og_res, 'gg_res': gg_res,
        'uyb_res': uyb_res, 'ayb_res': ayb_res, 'i_yb': i_yb,
        'u_year_mean': u_year_mean, 'yr_all': yr_all,
    }


def _build_features_v2(df, st, users_df, genre_mat):
    u = df['u'].values
    i = df['i'].values
    d = df['day'].values.astype(np.float64)
    u_meta = users_df.set_index('u')
    gender = u_meta['gender_bin'].values[u]
    age = u_meta['age_idx'].values[u]
    occ = u_meta['occ_idx'].values[u]

    yr = st['yr_all'][i]
    gm = genre_mat[i]
    n_g = np.maximum(gm.sum(axis=1), 1.0)
    u_g_pref = (st['u_g_res'][u] * gm).sum(axis=1) / n_g
    g_mask = gm > 0.5
    u_g_max = np.where(g_mask.any(axis=1), np.where(g_mask, st['u_g_res'][u], -99.0).max(axis=1), 0.0)
    u_g_min = np.where(g_mask.any(axis=1), np.where(g_mask, st['u_g_res'][u], 99.0).min(axis=1), 0.0)
    ag_pref = (st['ag_res'][age] * gm).sum(axis=1) / n_g
    og_pref = (st['og_res'][occ] * gm).sum(axis=1) / n_g
    gg_pref = (st['gg_res'][gender] * gm).sum(axis=1) / n_g

    # Same-day session residual mean (shrunk by 5.0)
    ud_sum_map = st['ud_sum_map']
    ud_cnt_map = st['ud_cnt_map']
    keys = list(zip(u.tolist(), d.tolist()))
    sd_sum = np.array([ud_sum_map.get(k, 0.0) for k in keys], dtype=np.float64)
    sd_cnt = np.array([ud_cnt_map.get(k, 0.0) for k in keys], dtype=np.float64)
    sd_res_mean = sd_sum / (sd_cnt + 5.0)

    day_gap = d - st['u_max_day'][u]
    base_pred = st['mu'] + st['b_u'][u] + st['b_i'][i]

    feats = np.column_stack([
        base_pred, st['b_u'][u], st['b_i'][i], st['item_prior'][i],
        st['u_mean'][u], st['u_std'][u], st['u_res_std'][u],
        st['u_pct5'][u], st['u_pct1'][u], st['u_pct45'][u], np.log1p(st['u_cnt'][u]),
        st['i_mean'][i], st['i_std'][i], st['i_res_std'][i],
        st['i_pct5'][i], st['i_pct1'][i], st['i_pct45'][i], np.log1p(st['i_cnt'][i]),
        (st['i_cnt'][i] == 0).astype(np.float64),
        # Temporal + Session
        d, day_gap, (day_gap == 0).astype(np.float64), np.log1p(np.maximum(day_gap, 0.0)),
        d - st['u_min_day'][u], st['u_span'][u], d - st['u_mean_day'][u],
        d - st['i_mean_day'][i], d - st['i_min_day'][i],
        st['u_last5'][u], st['u_last15'][u], st['u_last30'][u], st['u_drift'][u],
        sd_res_mean, np.log1p(sd_cnt),
        st['i_last25'][i], st['i_drift'][i],
        # Cross preference
        u_g_pref, u_g_max, u_g_min, ag_pref, og_pref, gg_pref,
        st['ig_res'][i, gender], st['ia_res'][i, age],
        st['uyb_res'][u, st['i_yb'][i]], st['ayb_res'][age, st['i_yb'][i]],
        # Meta
        gender, age, occ, yr, yr - st['u_year_mean'][u], st['u_year_mean'][u], n_g,
    ])
    return np.hstack([feats, gm]).astype(np.float32), base_pred


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      n_folds=5, configs=None):
    n_u, n_i = len(u2idx), len(i2idx)
    us, it, genre_names, genre_mat = prepare_meta(users_df, items_df, u2idx, i2idx)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    y_res_tr = np.zeros(len(tr_df), dtype=np.float64)
    y_raw = tr_df['rating'].values.astype(np.float64)
    X_tr = None
    for in_idx, out_idx in kf.split(tr_df):
        st = _compute_rich_stats_v2(tr_df.iloc[in_idx], us, it, genre_mat, n_u, n_i)
        Xf, base_f = _build_features_v2(tr_df.iloc[out_idx], st, us, genre_mat)
        if X_tr is None:
            X_tr = np.empty((len(tr_df), Xf.shape[1]), dtype=np.float32)
        X_tr[out_idx] = Xf
        y_res_tr[out_idx] = y_raw[out_idx] - base_f

    st_full = _compute_rich_stats_v2(tr_df, us, it, genre_mat, n_u, n_i)
    X_pr, base_pr = _build_features_v2(pred_df, st_full, us, genre_mat)

    if configs is None:
        configs = [
            {'max_leaf_nodes': 127, 'min_samples_leaf': 150, 'l2_regularization': 20.0, 'learning_rate': 0.04, 'seed': 42},
            {'max_leaf_nodes': 191, 'min_samples_leaf': 200, 'l2_regularization': 30.0, 'learning_rate': 0.035, 'seed': 2026},
        ]
    cat_idx = [46, 47, 48]  # gender, age, occ
    p_acc = np.zeros(len(pred_df), dtype=np.float64)
    for cfg in configs:
        m = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=cfg['learning_rate'], max_iter=550,
            max_leaf_nodes=cfg['max_leaf_nodes'], min_samples_leaf=cfg['min_samples_leaf'],
            l2_regularization=cfg['l2_regularization'], categorical_features=cat_idx,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
            random_state=cfg['seed'],
        )
        m.fit(X_tr, y_res_tr)
        p_acc += clip_preds(base_pr + m.predict(X_pr)) / len(configs)
    return p_acc


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_gbdt_v2.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== GBDT v2: Same-Day Session + Item Drift + Multi-Tree Ensemble ===", logfile)
    configs = [
        {'max_leaf_nodes': 127, 'min_samples_leaf': 150, 'l2_regularization': 20.0, 'learning_rate': 0.04, 'seed': 42},
        {'max_leaf_nodes': 191, 'min_samples_leaf': 200, 'l2_regularization': 30.0, 'learning_rate': 0.035, 'seed': 2026},
    ]
    pred = train_and_predict(tr, val, users, items, u2idx, i2idx, n_folds=5, configs=configs)
    score = rmse(y_val, pred)
    log_line(f"GBDT v2 val RMSE = {score:.6f} (vs v1 0.872746)", logfile)

    save_preds('gbdt_v2', val_pred=pred, meta={'val_rmse': score, 'params': {'n_folds': 5, 'configs': configs}})
    if score < 0.872746:
        save_preds('gbdt', val_pred=pred, meta={'val_rmse': score, 'params': {'n_folds': 5, 'configs': configs}})
        log_line(f"UPDATED gbdt -> {score:.6f}", logfile)
    log_line(f"DONE gbdt_v2 in {time.time()-t0:.1f}s", logfile)
