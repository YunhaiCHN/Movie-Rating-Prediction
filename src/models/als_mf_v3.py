import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    fit_bias_model, fit_item_content_prior, rmse, clip_preds, save_preds, log_line, LOG_DIR
)
from src.models.als_mf import fit_wr_als


def fit_wr_als_weighted(u_tr, i_tr, r_tr, w_tr, n_users, n_items,
                        rank=24, reg_f=0.075, reg_f0=1.5, reg_u_b=5.0, reg_i_b=10.0,
                        item_prior=None, prior_reg=3.0, n_iter=25, seed=42):
    """Observation-weighted WR-ALS (recent ratings carry higher weight!)."""
    rng = np.random.default_rng(seed)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_users, n_items,
                                  reg_u=reg_u_b, reg_i=reg_i_b, n_iter=12,
                                  item_prior=item_prior, prior_reg=prior_reg)
    P = rng.normal(0.0, 0.04, size=(n_users, rank)).astype(np.float64)
    Q = rng.normal(0.0, 0.04, size=(n_items, rank)).astype(np.float64)

    u_order = np.argsort(u_tr, kind='mergesort')
    u_s, u_i_s, u_r_s, u_w_s = u_tr[u_order], i_tr[u_order], r_tr[u_order], w_tr[u_order]
    u_ptr = np.searchsorted(u_s, np.arange(n_users + 1))

    i_order = np.argsort(i_tr, kind='mergesort')
    i_s, i_u_s, i_r_s, i_w_s = i_tr[i_order], u_tr[i_order], r_tr[i_order], w_tr[i_order]
    i_ptr = np.searchsorted(i_s, np.arange(n_items + 1))

    diag_idx = np.arange(rank)
    p_reg = reg_i_b + (prior_reg if item_prior is not None else 0.0)
    prior_term = (prior_reg * item_prior) if item_prior is not None else np.zeros(n_items)

    A_aug = np.empty((rank + 1, rank + 1), dtype=np.float64)
    rhs = np.empty(rank + 1, dtype=np.float64)

    for _ in range(n_iter):
        for u in range(n_users):
            s, e = u_ptr[u], u_ptr[u + 1]
            if s == e:
                continue
            idx = u_i_s[s:e]
            w = u_w_s[s:e]
            sw = np.sqrt(w)
            y = u_r_s[s:e] - mu - b_i[idx]
            Qu = Q[idx]
            Qw = Qu * sw[:, None]
            wsum = w.sum()
            lam = reg_f0 + reg_f * wsum
            A_aug[:rank, :rank] = Qw.T @ Qw
            A_aug[diag_idx, diag_idx] += lam
            sQ = (Qu * w[:, None]).sum(axis=0)
            A_aug[:rank, rank] = sQ
            A_aug[rank, :rank] = sQ
            A_aug[rank, rank] = wsum + reg_u_b
            rhs[:rank] = (Qu * (w * y)[:, None]).sum(axis=0)
            rhs[rank] = (w * y).sum()
            sol = np.linalg.solve(A_aug, rhs)
            P[u] = sol[:rank]
            b_u[u] = sol[rank]

        for i in range(n_items):
            s, e = i_ptr[i], i_ptr[i + 1]
            if s == e:
                continue
            idx = i_u_s[s:e]
            w = i_w_s[s:e]
            sw = np.sqrt(w)
            y = i_r_s[s:e] - mu - b_u[idx]
            Pi = P[idx]
            Pw = Pi * sw[:, None]
            wsum = w.sum()
            lam = reg_f0 + reg_f * wsum
            A_aug[:rank, :rank] = Pw.T @ Pw
            A_aug[diag_idx, diag_idx] += lam
            sP = (Pi * w[:, None]).sum(axis=0)
            A_aug[:rank, rank] = sP
            A_aug[rank, :rank] = sP
            A_aug[rank, rank] = wsum + p_reg
            rhs[:rank] = (Pi * (w * y)[:, None]).sum(axis=0)
            rhs[rank] = (w * y).sum() + prior_term[i]
            sol = np.linalg.solve(A_aug, rhs)
            Q[i] = sol[:rank]
            b_i[i] = sol[rank]

    return mu, b_u, b_i, P, Q


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_als_mf_v3.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr['u'].values, tr['i'].values
    r_tr = tr['rating'].values.astype(np.float64)
    d_tr = tr['day'].values.astype(np.float64)
    u_pr, i_pr = val['u'].values, val['i'].values

    mu0, b_u0, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=10.0, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu0, b_u0, items, i2idx, n_i, alpha=50.0)

    log_line("=== WR-ALS v3: Multi-Rank Ensemble + Time-Weighted ALS ===", logfile)

    # Compute time-decay weights per user (mean=1.0)
    u_max_d = np.zeros(n_u, dtype=np.float64)
    np.maximum.at(u_max_d, u_tr, d_tr)
    age_days = u_max_d[u_tr] - d_tr

    # 1. Test time weighting on rank=24
    best_tw_rmse, best_tau = 99.0, 0.0
    for tau in [0.0, 200.0, 500.0, 1000.0]:
        if tau == 0.0:
            w = np.ones_like(r_tr)
        else:
            w = np.exp(-age_days / tau)
            w = w / np.mean(w)
        mu, b_u, b_i, P, Q = fit_wr_als_weighted(
            u_tr, i_tr, r_tr, w, n_u, n_i, rank=24, reg_f=0.075, reg_f0=1.5,
            item_prior=prior, prior_reg=3.0, n_iter=25, seed=42
        )
        p = clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1))
        s = rmse(y_val, p)
        log_line(f"  time-weight tau={tau:6.0f} (rank=24, seed=42) -> val RMSE = {s:.6f}", logfile)
        if s < best_tw_rmse:
            best_tw_rmse, best_tau = s, tau

    # 2. Multi-Rank Ensemble: rank 16 + 24 + 40 + 64 (3 seeds each!) with best tau!
    if best_tau == 0.0:
        w_use = np.ones_like(r_tr)
    else:
        w_use = np.exp(-age_days / best_tau)
        w_use = w_use / np.mean(w_use)

    specs = [
        (16, 0.070, 1.0),
        (24, 0.075, 1.5),
        (36, 0.075, 2.5),
        (56, 0.075, 4.0),
    ]
    preds_ranks = []
    for rk, rf, rf0 in specs:
        p_rk = np.zeros(len(val), dtype=np.float64)
        for sd in (42, 101, 2026):
            mu, b_u, b_i, P, Q = fit_wr_als_weighted(
                u_tr, i_tr, r_tr, w_use, n_u, n_i, rank=rk, reg_f=rf, reg_f0=rf0,
                item_prior=prior, prior_reg=3.0, n_iter=25, seed=sd
            )
            p_rk += clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1)) / 3.0
        s_rk = rmse(y_val, p_rk)
        log_line(f"  Multi-Rank rank={rk:2d} (3-seed, tau={best_tau:.0f}) -> val RMSE = {s_rk:.6f}", logfile)
        preds_ranks.append(p_rk)

    p_mr = np.mean(preds_ranks, axis=0)
    s_mr = rmse(y_val, p_mr)
    log_line(f"  Multi-Rank Avg (16+24+36+56, 12 models!) -> val RMSE = {s_mr:.6f} (vs v2 0.857993)", logfile)

    save_preds('als_mf_v3', val_pred=p_mr, meta={
        'val_rmse': s_mr, 'params': {'specs': specs, 'tau': best_tau, 'seeds': [42, 101, 2026], 'n_iter': 25}
    })
    if s_mr < 0.857993:
        save_preds('als_mf', val_pred=p_mr, meta={
            'val_rmse': s_mr, 'params': {'specs': specs, 'tau': best_tau, 'seeds': [42, 101, 2026], 'n_iter': 25}
        })
        log_line(f"UPDATED als_mf -> {s_mr:.6f}", logfile)
    log_line(f"DONE als_mf_v3 in {time.time()-t0:.1f}s", logfile)
