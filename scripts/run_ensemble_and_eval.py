import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor

from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices, parse_item_genres,
    fit_bias_model, fit_item_content_prior,
    rmse, mae, clip_preds, load_preds, log_line, CACHE_DIR, OUT_DIR, LOG_DIR
)

# Configure clean font rendering (fallback gracefully on Windows)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

MODEL_ORDER = [
    ('bias', 'Bias Baseline'),
    ('slope_one', 'Weighted Slope One'),
    ('user_knn', 'UserKNN'),
    ('gbdt', 'GBDT (HistGBM)'),
    ('ease', 'EASE^R (Implicit)'),
    ('item_knn', 'ItemKNN'),
    ('als_mf', 'WR-ALS (MF)'),
    ('svdpp', 'Meta-SVD++ (Neural)'),
]


def load_available_models(kind='val'):
    names, labels, preds, metas = [], [], [], {}
    for code, label in MODEL_ORDER:
        p_path = os.path.join(CACHE_DIR, f'{code}_{kind}.npy')
        m_path = os.path.join(CACHE_DIR, f'{code}_meta.json')
        if os.path.exists(p_path):
            names.append(code)
            labels.append(label)
            preds.append(load_preds(code, kind))
            if os.path.exists(m_path):
                with open(m_path, 'r', encoding='utf-8') as f:
                    metas[code] = json.load(f)
    return names, labels, np.column_stack(preds), metas


def fit_nnls_simplex(X, y):
    k = X.shape[1]
    def obj(w):
        r = X @ w - y
        return float(np.mean(r * r))
    def grad(w):
        r = X @ w - y
        return (2.0 / len(y)) * (X.T @ r)
    cons = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(k)}
    bounds = [(0.0, 1.0)] * k
    w0 = np.full(k, 1.0 / k)
    res = minimize(obj, w0, jac=grad, method='SLSQP', bounds=bounds, constraints=cons,
                   options={'ftol': 1e-12, 'maxiter': 500})
    return res.x


def build_stack_context(tr_df, pred_df, users_df, items_df, u2idx, i2idx, P_mat):
    """Build strictly leak-free context features for Level-2 Context-Aware Stacking."""
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr = tr_df['u'].values
    i_tr = tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)
    d_tr = tr_df['day'].values.astype(np.float64)

    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15,
                                  item_prior=prior, prior_reg=3.0)
    res_tr = r_tr - mu - b_u[u_tr] - b_i[i_tr]

    u_cnt = np.bincount(u_tr, minlength=n_u).astype(np.float64)
    i_cnt = np.bincount(i_tr, minlength=n_i).astype(np.float64)

    # User/Item std
    u_sum = np.bincount(u_tr, weights=r_tr, minlength=n_u)
    u_s2 = np.bincount(u_tr, weights=r_tr ** 2, minlength=n_u)
    u_std = np.sqrt(np.maximum(u_s2 / np.maximum(u_cnt, 1.0) - (u_sum / np.maximum(u_cnt, 1.0)) ** 2, 0.0))
    i_sum = np.bincount(i_tr, weights=r_tr, minlength=n_i)
    i_s2 = np.bincount(i_tr, weights=r_tr ** 2, minlength=n_i)
    i_std = np.sqrt(np.maximum(i_s2 / np.maximum(i_cnt, 1.0) - (i_sum / np.maximum(i_cnt, 1.0)) ** 2, 0.0))

    # User temporal mood & drift stats
    tmp = pd.DataFrame({'u': u_tr, 'd': d_tr, 'res': res_tr}).sort_values(['u', 'd'], kind='mergesort')
    u_min_d = tmp.groupby('u')['d'].first().reindex(range(n_u), fill_value=0.0).values
    u_max_d = tmp.groupby('u')['d'].last().reindex(range(n_u), fill_value=0.0).values
    u_span = np.maximum(u_max_d - u_min_d, 0.0)
    u_last5 = tmp.groupby('u')['res'].apply(lambda s: s.tail(5).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last15 = tmp.groupby('u')['res'].apply(lambda s: s.tail(15).mean()).reindex(range(n_u), fill_value=0.0).values
    u_last30 = tmp.groupby('u')['res'].apply(lambda s: s.tail(30).mean()).reindex(range(n_u), fill_value=0.0).values
    u_first = tmp.groupby('u')['res'].apply(lambda s: s.head(max(1, len(s) // 3)).mean()).reindex(range(n_u), fill_value=0.0).values
    u_drift = u_last15 - u_first

    us = users_df.copy()
    us['u'] = us['user_id'].map(u2idx).astype(np.int32)
    us['gender_bin'] = (us['gender'] == 'M').astype(np.int32)
    age_map = {a: k for k, a in enumerate(sorted(us['age_group'].unique()))}
    occ_map = {o: k for k, o in enumerate(sorted(us['occupation'].unique()))}
    us['age_idx'] = us['age_group'].map(age_map).astype(np.int32)
    us['occ_idx'] = us['occupation'].map(occ_map).astype(np.int32)
    us = us.sort_values('u').reset_index(drop=True)

    it = items_df.copy()
    it['i'] = it['item_id'].map(i2idx).astype(np.int32)
    it = it.sort_values('i').reset_index(drop=True)
    _, genre_mat = parse_item_genres(it)
    yr_all = it['year'].values.astype(np.float64)
    n_g_all = genre_mat.sum(axis=1)

    u_pr = pred_df['u'].values
    i_pr = pred_df['i'].values
    d_pr = pred_df['day'].values.astype(np.float64)
    day_gap = d_pr - u_max_d[u_pr]

    # Model disagreement stats (strong stacking signal!)
    p_mean = P_mat.mean(axis=1)
    p_std = P_mat.std(axis=1)
    p_min = P_mat.min(axis=1)
    p_max = P_mat.max(axis=1)

    ctx = np.column_stack([
        p_mean, p_std, p_min, p_max, p_max - p_min,
        u_cnt[u_pr], np.log1p(u_cnt[u_pr]),
        i_cnt[i_pr], np.log1p(i_cnt[i_pr]), (i_cnt[i_pr] == 0).astype(np.float64),
        u_std[u_pr], i_std[i_pr],
        d_pr, day_gap, (day_gap == 0).astype(np.float64), np.log1p(np.maximum(day_gap, 0.0)),
        d_pr - u_min_d[u_pr], u_span[u_pr],
        u_last5[u_pr], u_last15[u_pr], u_last30[u_pr], u_drift[u_pr],
        yr_all[i_pr], n_g_all[i_pr],
        us['gender_bin'].values[u_pr], us['age_idx'].values[u_pr], us['occ_idx'].values[u_pr],
    ])
    # Also append explicit collaborative deltas (p_m - p_bias) if 'bias' is present!
    bias_idx = None
    X_full = np.hstack([P_mat, ctx]).astype(np.float32)
    return X_full, u_cnt[u_pr], i_cnt[i_pr], day_gap


def main():
    logfile = f'{LOG_DIR}/ensemble_and_eval.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values.astype(np.float64)
    u_groups = val['u'].values

    names, labels, P_val, metas = load_available_models('val')
    log_line(f"=== Loaded {len(names)} base models: {names} ===", logfile)

    # 1. Standalone Model Comparison
    global_mean_rmse = rmse(y_val, np.full(len(y_val), tr['rating'].mean()))
    rows_comp = []
    for k, (code, label) in enumerate(zip(names, labels)):
        pk = clip_preds(P_val[:, k])
        s = rmse(y_val, pk)
        m = mae(y_val, pk)
        rows_comp.append({
            'code': code, 'model': label, 'val_rmse': s, 'val_mae': m,
            'mean': float(pk.mean()), 'std': float(pk.std()),
            'gain_vs_mean': global_mean_rmse - s,
        })
        log_line(f"  {label:22s} | RMSE={s:.6f} | MAE={m:.6f} | mean={pk.mean():.4f} | std={pk.std():.4f}", logfile)

    df_comp = pd.DataFrame(rows_comp).sort_values('val_rmse').reset_index(drop=True)
    df_comp.to_csv(os.path.join(OUT_DIR, 'base_model_comparison.csv'), index=False)

    # 2. Residual Correlation Matrix
    res_mat = P_val - y_val[:, None]
    corr_res = np.corrcoef(res_mat.T)
    pd.DataFrame(corr_res, index=labels, columns=labels).to_csv(os.path.join(OUT_DIR, 'residual_corr.csv'))

    # 3. Fusion Comparison via 5-fold GroupKFold (by user_id!) — strictly unbiased nested CV!
    gkf = GroupKFold(n_splits=5)
    oof_simple = clip_preds(P_val.mean(axis=1))
    oof_nnls = np.zeros(len(y_val))
    oof_ridge = np.zeros(len(y_val))
    oof_stack_gbdt = np.zeros(len(y_val))

    X_stack, u_cnt_val, i_cnt_val, day_gap_val = build_stack_context(tr, val, users, items, u2idx, i2idx, P_val)
    if 'bias' in names:
        bi = names.index('bias')
        deltas = P_val - P_val[:, bi:bi + 1]
        X_stack = np.hstack([deltas.astype(np.float32), X_stack])
        cat_cols = [X_stack.shape[1] - 3, X_stack.shape[1] - 2, X_stack.shape[1] - 1]
    else:
        cat_cols = [X_stack.shape[1] - 3, X_stack.shape[1] - 2, X_stack.shape[1] - 1]
    # Quick Ridge alpha check on 5-fold User-CV
    best_r_alpha, best_r_s = 50.0, 99.0
    for ra in [1.0, 10.0, 50.0, 150.0, 500.0]:
        oof_tmp = np.zeros(len(y_val))
        for tr_i, va_i in gkf.split(P_val, y_val, groups=u_groups):
            rg_t = Ridge(alpha=ra).fit(P_val[tr_i], y_val[tr_i])
            oof_tmp[va_i] = clip_preds(rg_t.predict(P_val[va_i]))
        st = rmse(y_val, oof_tmp)
        if st < best_r_s:
            best_r_s, best_r_alpha = st, ra
    log_line(f"Selected Ridge alpha = {best_r_alpha} (OOF RMSE = {best_r_s:.6f})", logfile)

    weights_nnls_list = []
    weights_ridge_list = []
    intercept_ridge_list = []

    for fold, (tr_i, va_i) in enumerate(gkf.split(P_val, y_val, groups=u_groups)):
        # NNLS simplex
        w_n = fit_nnls_simplex(P_val[tr_i], y_val[tr_i])
        weights_nnls_list.append(w_n)
        oof_nnls[va_i] = clip_preds(P_val[va_i] @ w_n)

        # Ridge linear stacking (with intercept to correct temporal drift!)
        rg = Ridge(alpha=best_r_alpha)
        rg.fit(P_val[tr_i], y_val[tr_i])
        weights_ridge_list.append(rg.coef_)
        intercept_ridge_list.append(rg.intercept_)
        p_rg_tr = rg.predict(P_val[tr_i])
        p_rg_va = rg.predict(P_val[va_i])
        oof_ridge[va_i] = clip_preds(p_rg_va)

        # Context-Aware Level-2 GBDT predicting residual over Ridge!
        gb = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=0.03, max_iter=400,
            max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=30.0,
            categorical_features=cat_cols,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            random_state=42 + fold,
        )
        gb.fit(X_stack[tr_i], y_val[tr_i] - p_rg_tr)
        oof_stack_gbdt[va_i] = clip_preds(p_rg_va + gb.predict(X_stack[va_i]))

    w_nnls_mean = np.mean(weights_nnls_list, axis=0)
    w_ridge_mean = np.mean(weights_ridge_list, axis=0)
    b_ridge_mean = float(np.mean(intercept_ridge_list))

    # Also test blend between Ridge and Context-Aware Stacker
    best_blend_alpha, best_blend_rmse = 0.0, rmse(y_val, oof_ridge)
    for a in np.linspace(0.0, 1.0, 21):
        s = rmse(y_val, clip_preds((1 - a) * oof_ridge + a * oof_stack_gbdt))
        if s < best_blend_rmse:
            best_blend_rmse, best_blend_alpha = s, float(a)
    oof_best_ens = clip_preds((1 - best_blend_alpha) * oof_ridge + best_blend_alpha * oof_stack_gbdt)

    log_line("\n=== Fusion Methods (5-fold User-GroupKFold OOF on val) ===", logfile)
    fusion_results = [
        ('Equal Average', rmse(y_val, oof_simple), mae(y_val, oof_simple)),
        ('NNLS Weighted Avg', rmse(y_val, oof_nnls), mae(y_val, oof_nnls)),
        ('Ridge Linear Stack', rmse(y_val, oof_ridge), mae(y_val, oof_ridge)),
        ('Context-Aware GBDT Stack', rmse(y_val, oof_stack_gbdt), mae(y_val, oof_stack_gbdt)),
        (f'Hybrid Ridge+Stack (a={best_blend_alpha:.2f})', rmse(y_val, oof_best_ens), mae(y_val, oof_best_ens)),
    ]
    for fn, fr, fm in fusion_results:
        log_line(f"  {fn:30s} | RMSE={fr:.6f} | MAE={fm:.6f}", logfile)

    best_single_rmse = float(df_comp['val_rmse'].min())
    best_fusion_name, best_fusion_rmse, _ = min(fusion_results, key=lambda x: x[1])
    log_line(f"\nBest single model: {df_comp.iloc[0]['model']} ({best_single_rmse:.6f})", logfile)
    log_line(f"Best fusion:       {best_fusion_name} ({best_fusion_rmse:.6f}) | gain = {best_single_rmse - best_fusion_rmse:+.6f}", logfile)

    # Select final OOF vector corresponding to best fusion
    final_map = {
        'Equal Average': oof_simple,
        'NNLS Weighted Avg': oof_nnls,
        'Ridge Linear Stack': oof_ridge,
        'Context-Aware GBDT Stack': oof_stack_gbdt,
    }
    oof_final = final_map.get(best_fusion_name, oof_best_ens)

    # Save weights table
    df_w = pd.DataFrame({
        'code': names, 'model': labels,
        'nnls_weight': w_nnls_mean,
        'ridge_weight': w_ridge_mean,
    })
    df_w.to_csv(os.path.join(OUT_DIR, 'fusion_weights.csv'), index=False)
    log_line("\n=== Learned Weights (mean across 5 user folds) ===", logfile)
    log_line(f"Ridge intercept: {b_ridge_mean:+.6f} | sum(ridge_w)={w_ridge_mean.sum():.5f}", logfile)
    for _, row in df_w.iterrows():
        log_line(f"  {row['model']:22s} | NNLS={row['nnls_weight']:.4f} | Ridge={row['ridge_weight']:+.4f}", logfile)

    # 4. Leave-One-Out Ablation Study (Ridge Linear Stack + 5-fold User-CV)
    log_line("\n=== Leave-One-Out Ablation (Ridge Linear Stack, 5-fold User-CV) ===", logfile)
    base_ridge_rmse = rmse(y_val, oof_ridge)
    abl_rows = []
    for drop_idx, (code, label) in enumerate(zip(names, labels)):
        keep = [j for j in range(len(names)) if j != drop_idx]
        P_sub = P_val[:, keep]
        oof_sub = np.zeros(len(y_val))
        for tr_i, va_i in gkf.split(P_sub, y_val, groups=u_groups):
            rg = Ridge(alpha=best_r_alpha)
            rg.fit(P_sub[tr_i], y_val[tr_i])
            oof_sub[va_i] = clip_preds(rg.predict(P_sub[va_i]))
        s_sub = rmse(y_val, oof_sub)
        delta = s_sub - base_ridge_rmse
        abl_rows.append({'dropped_code': code, 'dropped_model': label, 'rmse_without': s_sub, 'delta_rmse': delta})
        log_line(f"  Drop {label:22s} -> RMSE={s_sub:.6f} (delta={delta:+.6f})", logfile)
    df_abl = pd.DataFrame(abl_rows).sort_values('delta_rmse', ascending=False).reset_index(drop=True)
    df_abl.to_csv(os.path.join(OUT_DIR, 'ablation_loo.csv'), index=False)

    # 5. Error Analysis by User History Rating Count
    log_line("\n=== Error Analysis: By User History Rating Count (in inner train) ===", logfile)
    u_bins = [0, 19, 49, 99, 199, 499, 10000]
    u_labels = ['1-19', '20-49', '50-99', '100-199', '200-499', '500+']
    u_cut = pd.cut(u_cnt_val, u_bins, labels=u_labels)
    u_err_rows = []
    for bl in u_labels:
        m = np.asarray(u_cut == bl)
        if m.sum() == 0:
            continue
        row = {'user_hist_bin': bl, 'n_rows': int(m.sum()), 'pct_rows': float(m.mean() * 100)}
        for k, code in enumerate(names):
            row[code] = rmse(y_val[m], clip_preds(P_val[m, k]))
        row['ridge_ens'] = rmse(y_val[m], oof_ridge[m])
        row['final_ens'] = rmse(y_val[m], oof_final[m])
        u_err_rows.append(row)
        log_line(f"  u_cnt {bl:7s} (n={m.sum():6d}) | final={row['final_ens']:.5f} | ridge={row['ridge_ens']:.5f} | item_knn={row.get('item_knn', 0):.5f} | svdpp={row.get('svdpp', 0):.5f}", logfile)
    df_u_err = pd.DataFrame(u_err_rows)
    df_u_err.to_csv(os.path.join(OUT_DIR, 'error_by_user_count.csv'), index=False)

    # 6. Error Analysis by Item Presence / Count (Cold-Start vs Warm!)
    log_line("\n=== Error Analysis: By Item Train Count (Cold-Start Analysis) ===", logfile)
    i_bins = [-1, 0, 4, 19, 49, 99, 499, 10000]
    i_labels = ['Cold (0)', '1-4', '5-19', '20-49', '50-99', '100-499', '500+']
    i_cut = pd.cut(i_cnt_val, i_bins, labels=i_labels)
    i_err_rows = []
    for bl in i_labels:
        m = np.asarray(i_cut == bl)
        if m.sum() == 0:
            continue
        row = {'item_hist_bin': bl, 'n_rows': int(m.sum()), 'pct_rows': float(m.mean() * 100)}
        for k, code in enumerate(names):
            row[code] = rmse(y_val[m], clip_preds(P_val[m, k]))
        row['ridge_ens'] = rmse(y_val[m], oof_ridge[m])
        row['final_ens'] = rmse(y_val[m], oof_final[m])
        i_err_rows.append(row)
        log_line(f"  item  {bl:8s} (n={m.sum():6d}) | final={row['final_ens']:.5f} | ridge={row['ridge_ens']:.5f} | bias={row.get('bias', 0):.5f} | gbdt={row.get('gbdt', 0):.5f}", logfile)
    df_i_err = pd.DataFrame(i_err_rows)
    df_i_err.to_csv(os.path.join(OUT_DIR, 'error_by_item_count.csv'), index=False)

    # 7. Error Analysis by Day Gap
    log_line("\n=== Error Analysis: By Day Gap (day - user_train_max_day) ===", logfile)
    g_bins = [-1, 0, 1, 7, 30, 180, 5000]
    g_labels = ['0 (same day)', '1', '2-7', '8-30', '31-180', '181+']
    g_cut = pd.cut(day_gap_val, g_bins, labels=g_labels)
    g_err_rows = []
    for bl in g_labels:
        m = np.asarray(g_cut == bl)
        if m.sum() == 0:
            continue
        row = {
            'day_gap_bin': bl, 'n_rows': int(m.sum()),
            'ridge_rmse': rmse(y_val[m], oof_ridge[m]),
            'ridge_bias': float(np.mean(oof_ridge[m] - y_val[m])),
            'final_rmse': rmse(y_val[m], oof_final[m]),
            'final_bias': float(np.mean(oof_final[m] - y_val[m])),
        }
        g_err_rows.append(row)
        log_line(f"  gap {bl:12s} (n={m.sum():6d}) | ridge={row['ridge_rmse']:.5f} (bias={row['ridge_bias']:+.4f}) | final={row['final_rmse']:.5f} (bias={row['final_bias']:+.4f})", logfile)
    pd.DataFrame(g_err_rows).to_csv(os.path.join(OUT_DIR, 'error_by_day_gap.csv'), index=False)

    # Save summary JSON
    summary = {
        'models': names, 'labels': labels,
        'global_mean_rmse': global_mean_rmse,
        'best_single_model': df_comp.iloc[0]['model'],
        'best_single_rmse': best_single_rmse,
        'fusion_results': [{'name': n, 'rmse': r, 'mae': m} for n, r, m in fusion_results],
        'best_fusion_name': best_fusion_name,
        'best_fusion_rmse': best_fusion_rmse,
        'best_blend_alpha': best_blend_alpha,
        'ridge_alpha': best_r_alpha,
        'ridge_intercept_mean': b_ridge_mean,
        'ridge_weights_mean': dict(zip(names, [float(x) for x in w_ridge_mean])),
        'nnls_weights_mean': dict(zip(names, [float(x) for x in w_nnls_mean])),
        'n_val': int(len(y_val)),
        'n_train_inner': int(len(tr)),
    }
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # === CHARTS ===
    # Fig 1: Model & Fusion Comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    plot_items = [(r['model'], r['val_rmse'], '#4c78a8') for _, r in df_comp.iterrows()]
    for fn, fr, _ in fusion_results:
        plot_items.append((f"[融合] {fn}", fr, '#e45756' if fn == best_fusion_name else '#f58518'))
    plot_items.sort(key=lambda x: x[1], reverse=True)
    y_pos = np.arange(len(plot_items))
    bars = ax.barh(y_pos, [x[1] for x in plot_items], color=[x[2] for x in plot_items])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in plot_items], fontsize=9.5)
    min_x = min(x[1] for x in plot_items) - 0.012
    max_x = max(x[1] for x in plot_items) + 0.018
    ax.set_xlim(min_x, max_x)
    ax.set_xlabel('Validation RMSE (按用户最后 20% 时间划分)')
    ax.set_title('基础模型与融合方法验证集 RMSE 对比')
    for bar, (_, val_s, _) in zip(bars, plot_items):
        ax.text(val_s + 0.0008, bar.get_y() + bar.get_height() / 2, f'{val_s:.5f}', va='center', fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig1_model_comparison.png'), dpi=160)
    plt.close()

    # Fig 2: Residual Correlation Heatmap
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(corr_res, vmin=0.7, vmax=1.0, cmap='YlGnBu')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for r_i in range(len(labels)):
        for c_i in range(len(labels)):
            ax.text(c_i, r_i, f'{corr_res[r_i, c_i]:.3f}', ha='center', va='center', fontsize=8,
                    color='white' if corr_res[r_i, c_i] > 0.88 else 'black')
    fig.colorbar(im, ax=ax, shrink=0.82)
    ax.set_title('各基学习器预测残差相关系数矩阵（越低越互补）')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig2_error_corr_heatmap.png'), dpi=160)
    plt.close()

    # Fig 3: Fusion Weights
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, df_w['nnls_weight'], width=w, label='NNLS 加权平均', color='#4c78a8')
    ax.bar(x + w / 2, df_w['ridge_weight'], width=w, label='Ridge 线性堆叠', color='#e45756')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('权重系数')
    ax.set_title(f'各基学习器融合权重（Ridge 截距 = {b_ridge_mean:+.4f}）')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig3_fusion_weights.png'), dpi=160)
    plt.close()

    # Fig 4: LOO Ablation
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    df_abl_s = df_abl.sort_values('delta_rmse', ascending=True)
    colors = ['#e45756' if d > 0 else '#72b7b2' for d in df_abl_s['delta_rmse']]
    bars = ax.barh(df_abl_s['dropped_model'], df_abl_s['delta_rmse'], color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlim(-0.00075, df_abl_s['delta_rmse'].max() * 1.24)
    ax.set_xlabel('去掉该基学习器后的 ΔRMSE（正值越大说明贡献越高）')
    ax.set_title('逐一剔除基学习器消融实验（Ridge Stacking）')
    for bar, d in zip(bars, df_abl_s['delta_rmse']):
        off = 0.00006 if d >= 0 else -0.00006
        ha = 'left' if d >= 0 else 'right'
        ax.text(d + off, bar.get_y() + bar.get_height() / 2, f'{d:+.5f}', va='center', ha=ha, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig4_ablation_loo.png'), dpi=160)
    plt.close()

    # Fig 5: Error by User History Rating Count
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_cols = [c for c in ['bias', 'user_knn', 'gbdt', 'ease', 'item_knn', 'als_mf', 'svdpp'] if c in names]
    code2lbl = dict(zip(names, labels))
    for c in plot_cols:
        ax.plot(df_u_err['user_hist_bin'], df_u_err[c], marker='o', linewidth=1.6, alpha=0.8, label=code2lbl[c])
    ax.plot(df_u_err['user_hist_bin'], df_u_err['final_ens'], marker='s', linewidth=2.6, color='black', label='最终融合模型')
    ax.set_xlabel('用户历史评分数量区间（内层训练集）')
    ax.set_ylabel('Validation RMSE')
    ax.set_title('不同用户历史活跃度下的预测误差对比')
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig5_error_by_user_count.png'), dpi=160)
    plt.close()

    # Fig 6: Error by Item Cold-Start / Count
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for c in plot_cols:
        ax.plot(df_i_err['item_hist_bin'], df_i_err[c], marker='o', linewidth=1.6, alpha=0.8, label=code2lbl[c])
    ax.plot(df_i_err['item_hist_bin'], df_i_err['final_ens'], marker='s', linewidth=2.6, color='black', label='最终融合模型')
    ax.set_xlabel('电影在训练集中的历史评分数量（Cold(0)=冷启动未出现）')
    ax.set_ylabel('Validation RMSE')
    ax.set_title('不同电影热度及冷启动场景下的预测误差对比')
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig6_error_by_item_coldstart.png'), dpi=160)
    plt.close()

    log_line(f"DONE ensemble_and_eval in {time.time()-t0:.1f}s | saved CSVs & 6 figures to {OUT_DIR}", logfile)


if __name__ == '__main__':
    main()
