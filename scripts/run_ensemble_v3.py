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
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices, parse_item_genres,
    fit_bias_model, fit_item_content_prior,
    rmse, mae, clip_preds, load_preds, log_line, CACHE_DIR, OUT_DIR, LOG_DIR
)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

MODEL_ORDER_V3 = [
    ('bias', 'Bias Baseline'),
    ('slope_one', 'Weighted Slope One'),
    ('user_knn', 'UserKNN'),
    ('gbdt', 'GBDT (HistGBM)'),
    ('ease', 'EASE^R (Implicit)'),
    ('item_knn', 'ItemKNN (Recency)'),
    ('als_mf', 'WR-ALS (Multi-Rank)'),
    ('bellkor', 'BellKor (Obs-Linear)'),
    ('svdpp', 'Meta-SVD++ (Neural)'),
]


def load_models_v3(kind='val'):
    names, labels, preds, metas = [], [], [], {}
    for code, label in MODEL_ORDER_V3:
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
    res = minimize(obj, np.full(k, 1.0 / k), jac=grad, method='SLSQP',
                   bounds=bounds, constraints=cons, options={'ftol': 1e-12, 'maxiter': 500})
    return res.x


def build_stack_context_v3(tr_df, pred_df, users_df, items_df, u2idx, i2idx, P_mat, names, iknn_conf):
    """Enhanced Level-2 context features: model deltas + disagreement + temporal + ItemKNN confidence!"""
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)
    d_tr = tr_df['day'].values.astype(np.float64)

    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15,
                                  item_prior=prior, prior_reg=3.0)
    res_tr = r_tr - mu - b_u[u_tr] - b_i[i_tr]

    u_cnt = np.bincount(u_tr, minlength=n_u).astype(np.float64)
    i_cnt = np.bincount(i_tr, minlength=n_i).astype(np.float64)
    u_sum = np.bincount(u_tr, weights=r_tr, minlength=n_u)
    u_s2 = np.bincount(u_tr, weights=r_tr ** 2, minlength=n_u)
    u_std = np.sqrt(np.maximum(u_s2 / np.maximum(u_cnt, 1.0) - (u_sum / np.maximum(u_cnt, 1.0)) ** 2, 0.0))
    i_sum = np.bincount(i_tr, weights=r_tr, minlength=n_i)
    i_s2 = np.bincount(i_tr, weights=r_tr ** 2, minlength=n_i)
    i_std = np.sqrt(np.maximum(i_s2 / np.maximum(i_cnt, 1.0) - (i_sum / np.maximum(i_cnt, 1.0)) ** 2, 0.0))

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

    u_pr, i_pr = pred_df['u'].values, pred_df['i'].values
    d_pr = pred_df['day'].values.astype(np.float64)
    day_gap = d_pr - u_max_d[u_pr]

    p_mean = P_mat.mean(axis=1)
    p_std = P_mat.std(axis=1)
    p_min = P_mat.min(axis=1)
    p_max = P_mat.max(axis=1)

    parts = [P_mat]
    if 'bias' in names:
        bi = names.index('bias')
        parts.append(P_mat - P_mat[:, bi:bi + 1])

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
    # Put categorical cols (gender, age, occ) at the VERY END for HistGBM
    ctx_num = ctx[:, :-3]
    ctx_cat = ctx[:, -3:]
    parts.extend([iknn_conf, ctx_num, ctx_cat])
    X_full = np.hstack(parts).astype(np.float32)
    cat_cols = [X_full.shape[1] - 3, X_full.shape[1] - 2, X_full.shape[1] - 1]
    return X_full, cat_cols, u_cnt[u_pr], i_cnt[i_pr], day_gap


def main():
    logfile = f'{LOG_DIR}/ensemble_v3.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values.astype(np.float64)
    y_int = val['rating'].values.astype(np.int32)
    u_groups = val['u'].values

    names, labels, P_val, _ = load_models_v3('val')
    iknn_conf = np.load(os.path.join(CACHE_DIR, 'iknn_conf_val.npy'))
    log_line(f"=== v3 Ensemble: Loaded {len(names)} base models: {names} ===", logfile)

    rows_comp = []
    for k, (code, label) in enumerate(zip(names, labels)):
        pk = clip_preds(P_val[:, k])
        s, m = rmse(y_val, pk), mae(y_val, pk)
        rows_comp.append({'code': code, 'model': label, 'val_rmse': s, 'val_mae': m,
                          'mean': float(pk.mean()), 'std': float(pk.std())})
        log_line(f"  {label:24s} | RMSE={s:.6f} | MAE={m:.6f} | mean={pk.mean():.4f} | std={pk.std():.4f}", logfile)
    df_comp = pd.DataFrame(rows_comp).sort_values('val_rmse').reset_index(drop=True)
    df_comp.to_csv(os.path.join(OUT_DIR, 'base_model_comparison.csv'), index=False)

    # Residual corr
    res_mat = P_val - y_val[:, None]
    corr_res = np.corrcoef(res_mat.T)
    pd.DataFrame(corr_res, index=labels, columns=labels).to_csv(os.path.join(OUT_DIR, 'residual_corr.csv'))

    X_stack, cat_cols, u_cnt_val, i_cnt_val, day_gap_val = build_stack_context_v3(
        tr, val, users, items, u2idx, i2idx, P_val, names, iknn_conf
    )
    gkf = GroupKFold(n_splits=5)

    # Tune Ridge alpha
    best_ra, best_rs = 1.0, 99.0
    for ra in [0.1, 1.0, 10.0, 50.0]:
        oof_t = np.zeros(len(y_val))
        for tr_i, va_i in gkf.split(P_val, y_val, groups=u_groups):
            oof_t[va_i] = clip_preds(Ridge(alpha=ra).fit(P_val[tr_i], y_val[tr_i]).predict(P_val[va_i]))
        st = rmse(y_val, oof_t)
        if st < best_rs:
            best_rs, best_ra = st, ra
    log_line(f"Selected Ridge alpha = {best_ra} (OOF RMSE = {best_rs:.6f})", logfile)

    oof_simple = clip_preds(P_val.mean(axis=1))
    oof_nnls = np.zeros(len(y_val))
    oof_ridge = np.zeros(len(y_val))
    oof_gbdt = np.zeros(len(y_val))
    oof_ord = np.zeros(len(y_val))
    w_nnls_list, w_ridge_list, b_ridge_list = [], [], []
    classes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    for fold, (tr_i, va_i) in enumerate(gkf.split(P_val, y_val, groups=u_groups)):
        w_n = fit_nnls_simplex(P_val[tr_i], y_val[tr_i])
        w_nnls_list.append(w_n)
        oof_nnls[va_i] = clip_preds(P_val[va_i] @ w_n)

        rg = Ridge(alpha=best_ra).fit(P_val[tr_i], y_val[tr_i])
        w_ridge_list.append(rg.coef_)
        b_ridge_list.append(rg.intercept_)
        p_rg_tr = rg.predict(P_val[tr_i])
        p_rg_va = rg.predict(P_val[va_i])
        oof_ridge[va_i] = clip_preds(p_rg_va)

        # Dual-tree GBDT residual stacker with ItemKNN confidence features!
        gb1 = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=0.025, max_iter=500,
            max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=30.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25, random_state=42 + fold,
        )
        gb1.fit(X_stack[tr_i], y_val[tr_i] - p_rg_tr)
        gb2 = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=0.025, max_iter=500,
            max_leaf_nodes=63, min_samples_leaf=300, l2_regularization=50.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25, random_state=1042 + fold,
        )
        gb2.fit(X_stack[tr_i], y_val[tr_i] - p_rg_tr)
        oof_gbdt[va_i] = clip_preds(p_rg_va + 0.5 * (gb1.predict(X_stack[va_i]) + gb2.predict(X_stack[va_i])))

        # Discrete Expected-Value Classifier P(rating = 1..5) -> sum k*P(k)
        clf = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=250, l2_regularization=30.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=2026 + fold,
        )
        clf.fit(X_stack[tr_i], y_int[tr_i])
        probs = clf.predict_proba(X_stack[va_i])
        oof_ord[va_i] = clip_preds(probs @ classes)

    # Optimize 3-way convex combination (Ridge + GBDT_stack + ExpectedValue_clf)
    M3 = np.column_stack([oof_ridge, oof_gbdt, oof_ord])
    w3 = fit_nnls_simplex(M3, y_val)
    oof_best = clip_preds(M3 @ w3)

    w_nnls_mean = np.mean(w_nnls_list, axis=0)
    w_ridge_mean = np.mean(w_ridge_list, axis=0)
    b_ridge_mean = float(np.mean(b_ridge_list))

    log_line("\n=== Fusion Methods (5-fold User-GroupKFold OOF on val) ===", logfile)
    fusion_results = [
        ('Equal Average', rmse(y_val, oof_simple), mae(y_val, oof_simple)),
        ('NNLS Weighted Avg', rmse(y_val, oof_nnls), mae(y_val, oof_nnls)),
        ('Ridge Linear Stack', rmse(y_val, oof_ridge), mae(y_val, oof_ridge)),
        ('Expected-Value Clf Stack', rmse(y_val, oof_ord), mae(y_val, oof_ord)),
        ('Conf-Aware Dual GBDT Stack', rmse(y_val, oof_gbdt), mae(y_val, oof_gbdt)),
        (f'Hybrid3 ({w3[0]:.2f}/{w3[1]:.2f}/{w3[2]:.2f})', rmse(y_val, oof_best), mae(y_val, oof_best)),
    ]
    for fn, fr, fm in fusion_results:
        log_line(f"  {fn:30s} | RMSE={fr:.6f} | MAE={fm:.6f}", logfile)

    best_single = float(df_comp['val_rmse'].min())
    best_fusion_name, best_fusion_rmse, _ = min(fusion_results, key=lambda x: x[1])
    log_line(f"\nBest single: {df_comp.iloc[0]['model']} ({best_single:.6f})", logfile)
    log_line(f"Best fusion: {best_fusion_name} ({best_fusion_rmse:.6f}) | gain = {best_single - best_fusion_rmse:+.6f}", logfile)

    log_line(f"\n=== Ridge Weights (intercept={b_ridge_mean:+.6f}, sum={w_ridge_mean.sum():.5f}) ===", logfile)
    df_w = pd.DataFrame({'code': names, 'model': labels, 'nnls_weight': w_nnls_mean, 'ridge_weight': w_ridge_mean})
    df_w.to_csv(os.path.join(OUT_DIR, 'fusion_weights.csv'), index=False)
    for _, row in df_w.iterrows():
        log_line(f"  {row['model']:24s} | NNLS={row['nnls_weight']:.4f} | Ridge={row['ridge_weight']:+.4f}", logfile)

    # LOO Ablation on Ridge
    log_line("\n=== Leave-One-Out Ablation (Ridge Linear Stack) ===", logfile)
    base_r = rmse(y_val, oof_ridge)
    abl_rows = []
    for drop_idx, (code, label) in enumerate(zip(names, labels)):
        keep = [j for j in range(len(names)) if j != drop_idx]
        oof_s = np.zeros(len(y_val))
        for tr_i, va_i in gkf.split(P_val, y_val, groups=u_groups):
            oof_s[va_i] = clip_preds(Ridge(alpha=best_ra).fit(P_val[tr_i][:, keep], y_val[tr_i]).predict(P_val[va_i][:, keep]))
        s_sub = rmse(y_val, oof_s)
        d = s_sub - base_r
        abl_rows.append({'dropped_code': code, 'dropped_model': label, 'rmse_without': s_sub, 'delta_rmse': d})
        log_line(f"  Drop {label:24s} -> RMSE={s_sub:.6f} (delta={d:+.6f})", logfile)
    df_abl = pd.DataFrame(abl_rows).sort_values('delta_rmse', ascending=False).reset_index(drop=True)
    df_abl.to_csv(os.path.join(OUT_DIR, 'ablation_loo.csv'), index=False)

    # Error analysis tables
    u_bins = [0, 19, 49, 99, 199, 499, 10000]
    u_labels = ['1-19', '20-49', '50-99', '100-199', '200-499', '500+']
    u_cut = pd.cut(u_cnt_val, u_bins, labels=u_labels)
    u_rows = []
    for bl in u_labels:
        m = np.asarray(u_cut == bl)
        if m.sum() == 0: continue
        row = {'user_hist_bin': bl, 'n_rows': int(m.sum()), 'pct_rows': float(m.mean() * 100)}
        for k, code in enumerate(names): row[code] = rmse(y_val[m], clip_preds(P_val[m, k]))
        row['ridge_ens'] = rmse(y_val[m], oof_ridge[m])
        row['final_ens'] = rmse(y_val[m], oof_best[m])
        u_rows.append(row)
    df_u_err = pd.DataFrame(u_rows)
    df_u_err.to_csv(os.path.join(OUT_DIR, 'error_by_user_count.csv'), index=False)

    i_bins = [-1, 0, 4, 19, 49, 99, 499, 10000]
    i_labels = ['Cold (0)', '1-4', '5-19', '20-49', '50-99', '100-499', '500+']
    i_cut = pd.cut(i_cnt_val, i_bins, labels=i_labels)
    i_rows = []
    for bl in i_labels:
        m = np.asarray(i_cut == bl)
        if m.sum() == 0: continue
        row = {'item_hist_bin': bl, 'n_rows': int(m.sum()), 'pct_rows': float(m.mean() * 100)}
        for k, code in enumerate(names): row[code] = rmse(y_val[m], clip_preds(P_val[m, k]))
        row['ridge_ens'] = rmse(y_val[m], oof_ridge[m])
        row['final_ens'] = rmse(y_val[m], oof_best[m])
        i_rows.append(row)
    df_i_err = pd.DataFrame(i_rows)
    df_i_err.to_csv(os.path.join(OUT_DIR, 'error_by_item_count.csv'), index=False)

    g_bins = [-1, 0, 1, 7, 30, 180, 5000]
    g_labels = ['0 (same day)', '1', '2-7', '8-30', '31-180', '181+']
    g_cut = pd.cut(day_gap_val, g_bins, labels=g_labels)
    g_rows = []
    for bl in g_labels:
        m = np.asarray(g_cut == bl)
        if m.sum() == 0: continue
        g_rows.append({
            'day_gap_bin': bl, 'n_rows': int(m.sum()),
            'ridge_rmse': rmse(y_val[m], oof_ridge[m]), 'ridge_bias': float(np.mean(oof_ridge[m] - y_val[m])),
            'final_rmse': rmse(y_val[m], oof_best[m]), 'final_bias': float(np.mean(oof_best[m] - y_val[m])),
        })
    pd.DataFrame(g_rows).to_csv(os.path.join(OUT_DIR, 'error_by_day_gap.csv'), index=False)

    summary = {
        'models': names, 'labels': labels,
        'best_single_model': df_comp.iloc[0]['model'], 'best_single_rmse': best_single,
        'fusion_results': [{'name': n, 'rmse': r, 'mae': m} for n, r, m in fusion_results],
        'best_fusion_name': best_fusion_name, 'best_fusion_rmse': best_fusion_rmse,
        'ridge_alpha': best_ra, 'ridge_intercept_mean': b_ridge_mean,
        'ridge_weights_mean': dict(zip(names, [float(x) for x in w_ridge_mean])),
        'nnls_weights_mean': dict(zip(names, [float(x) for x in w_nnls_mean])),
        'hybrid3_weights': [float(x) for x in w3],
    }
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Regenerate all 6 charts
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    plot_items = [(r['model'], r['val_rmse'], '#4c78a8') for _, r in df_comp.iterrows()]
    for fn, fr, _ in fusion_results:
        plot_items.append((f"[融合] {fn}", fr, '#e45756' if fn == best_fusion_name else '#f58518'))
    plot_items.sort(key=lambda x: x[1], reverse=True)
    bars = ax.barh(range(len(plot_items)), [x[1] for x in plot_items], color=[x[2] for x in plot_items])
    ax.set_yticks(range(len(plot_items)))
    ax.set_yticklabels([x[0] for x in plot_items], fontsize=9)
    ax.set_xlim(min(x[1] for x in plot_items) - 0.012, max(x[1] for x in plot_items) + 0.018)
    ax.set_xlabel('Validation RMSE (按用户最后 20% 时间划分)')
    ax.set_title('v3 基础模型与融合方法验证集 RMSE 对比')
    for b, (_, vs, _) in zip(bars, plot_items):
        ax.text(vs + 0.0008, b.get_y() + b.get_height() / 2, f'{vs:.5f}', va='center', fontsize=8.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig1_model_comparison.png'), dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(corr_res, vmin=0.7, vmax=1.0, cmap='YlGnBu')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    for ri in range(len(labels)):
        for ci in range(len(labels)):
            ax.text(ci, ri, f'{corr_res[ri, ci]:.3f}', ha='center', va='center', fontsize=7.5,
                    color='white' if corr_res[ri, ci] > 0.88 else 'black')
    fig.colorbar(im, ax=ax, shrink=0.82); ax.set_title('v3 各基学习器预测残差相关系数矩阵')
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig2_error_corr_heatmap.png'), dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    x = np.arange(len(labels)); w = 0.36
    ax.bar(x - w / 2, df_w['nnls_weight'], width=w, label='NNLS 加权平均', color='#4c78a8')
    ax.bar(x + w / 2, df_w['ridge_weight'], width=w, label='Ridge 线性堆叠', color='#e45756')
    ax.axhline(0, color='gray', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha='right', fontsize=8.5)
    ax.set_ylabel('权重系数'); ax.set_title(f'v3 融合权重（Ridge 截距 = {b_ridge_mean:+.4f}）'); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig3_fusion_weights.png'), dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    dfs = df_abl.sort_values('delta_rmse', ascending=True)
    bars = ax.barh(dfs['dropped_model'], dfs['delta_rmse'], color=['#e45756' if d > 0 else '#72b7b2' for d in dfs['delta_rmse']])
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlim(-0.0008, max(dfs['delta_rmse'].max() * 1.25, 0.001))
    ax.set_xlabel('去掉该基学习器后的 ΔRMSE'); ax.set_title('v3 逐一剔除基学习器消融实验（Ridge Stacking）')
    for b, d in zip(bars, dfs['delta_rmse']):
        ax.text(d + (0.00006 if d >= 0 else -0.00006), b.get_y() + b.get_height() / 2, f'{d:+.5f}',
                va='center', ha=('left' if d >= 0 else 'right'), fontsize=8.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig4_ablation_loo.png'), dpi=160); plt.close()

    plot_cols = [c for c in ['bias', 'user_knn', 'gbdt', 'ease', 'item_knn', 'als_mf', 'bellkor', 'svdpp'] if c in names]
    code2lbl = dict(zip(names, labels))
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for c in plot_cols: ax.plot(df_u_err['user_hist_bin'], df_u_err[c], marker='o', lw=1.5, alpha=0.8, label=code2lbl[c])
    ax.plot(df_u_err['user_hist_bin'], df_u_err['final_ens'], marker='s', lw=2.6, color='black', label='最终融合模型')
    ax.set_xlabel('用户历史评分数量区间'); ax.set_ylabel('Validation RMSE'); ax.set_title('v3 不同用户活跃度误差对比')
    ax.legend(ncol=2, fontsize=8.2); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig5_error_by_user_count.png'), dpi=160); plt.close()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for c in plot_cols: ax.plot(df_i_err['item_hist_bin'], df_i_err[c], marker='o', lw=1.5, alpha=0.8, label=code2lbl[c])
    ax.plot(df_i_err['item_hist_bin'], df_i_err['final_ens'], marker='s', lw=2.6, color='black', label='最终融合模型')
    ax.set_xlabel('电影训练出现次数'); ax.set_ylabel('Validation RMSE'); ax.set_title('v3 电影热度与冷启动误差对比')
    ax.legend(ncol=2, fontsize=8.2); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, 'fig6_error_by_item_coldstart.png'), dpi=160); plt.close()

    log_line(f"DONE ensemble_v3 in {time.time()-t0:.1f}s", logfile)


if __name__ == '__main__':
    main()
