import os
# Prevent OpenBLAS/MKL thread thrashing on small (k+1)x(k+1) solves -> ~20x faster!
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


def fit_wr_als(u_tr, i_tr, r_tr, n_users, n_items,
               rank=24, reg_f=0.09, reg_f0=0.0, reg_u_b=5.0, reg_i_b=10.0,
               item_prior=None, prior_reg=3.0, n_iter=18, seed=42):
    """
    Weighted-lambda-Regularized Alternating Least Squares (WR-ALS, Zhou et al. 2008)
    with explicit user/item biases and item content prior for cold-start items:
        lam_u = reg_f0 + reg_f * n_u
        lam_i = reg_f0 + reg_f * n_i
    Jointly updates (p_u, b_u) and (q_i, b_i) in exact closed form!
    """
    rng = np.random.default_rng(seed)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_users, n_items,
                                  reg_u=reg_u_b, reg_i=reg_i_b, n_iter=12,
                                  item_prior=item_prior, prior_reg=prior_reg)
    P = rng.normal(0.0, 0.04, size=(n_users, rank)).astype(np.float64)
    Q = rng.normal(0.0, 0.04, size=(n_items, rank)).astype(np.float64)

    u_order = np.argsort(u_tr, kind='mergesort')
    u_s, u_i_s, u_r_s = u_tr[u_order], i_tr[u_order], r_tr[u_order]
    u_ptr = np.searchsorted(u_s, np.arange(n_users + 1))

    i_order = np.argsort(i_tr, kind='mergesort')
    i_s, i_u_s, i_r_s = i_tr[i_order], u_tr[i_order], r_tr[i_order]
    i_ptr = np.searchsorted(i_s, np.arange(n_items + 1))

    diag_idx = np.arange(rank)
    p_reg = reg_i_b + (prior_reg if item_prior is not None else 0.0)
    prior_term = (prior_reg * item_prior) if item_prior is not None else np.zeros(n_items)

    A_aug = np.empty((rank + 1, rank + 1), dtype=np.float64)
    rhs = np.empty(rank + 1, dtype=np.float64)

    for _ in range(n_iter):
        # Update users
        for u in range(n_users):
            s, e = u_ptr[u], u_ptr[u + 1]
            if s == e:
                continue
            idx = u_i_s[s:e]
            y = u_r_s[s:e] - mu - b_i[idx]
            Qu = Q[idx]
            nu = e - s
            lam = reg_f0 + reg_f * nu
            A_aug[:rank, :rank] = Qu.T @ Qu
            A_aug[diag_idx, diag_idx] += lam
            sQ = Qu.sum(axis=0)
            A_aug[:rank, rank] = sQ
            A_aug[rank, :rank] = sQ
            A_aug[rank, rank] = nu + reg_u_b
            rhs[:rank] = Qu.T @ y
            rhs[rank] = y.sum()
            sol = np.linalg.solve(A_aug, rhs)
            P[u] = sol[:rank]
            b_u[u] = sol[rank]

        # Update items
        for i in range(n_items):
            s, e = i_ptr[i], i_ptr[i + 1]
            if s == e:
                continue
            idx = i_u_s[s:e]
            y = i_r_s[s:e] - mu - b_u[idx]
            Pi = P[idx]
            ni = e - s
            lam = reg_f0 + reg_f * ni
            A_aug[:rank, :rank] = Pi.T @ Pi
            A_aug[diag_idx, diag_idx] += lam
            sP = Pi.sum(axis=0)
            A_aug[:rank, rank] = sP
            A_aug[rank, :rank] = sP
            A_aug[rank, rank] = ni + p_reg
            rhs[:rank] = Pi.T @ y
            rhs[rank] = y.sum() + prior_term[i]
            sol = np.linalg.solve(A_aug, rhs)
            Q[i] = sol[:rank]
            b_i[i] = sol[rank]

    return mu, b_u, b_i, P, Q


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      rank=32, reg_f=0.09, reg_f0=0.0, reg_u_b=5.0, reg_i_b=10.0,
                      prior_reg=3.0, n_iter=18, seeds=(42,)):
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)
    u_pr, i_pr = pred_df['u'].values, pred_df['i'].values

    mu0, b_u0, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u_b, reg_i=reg_i_b, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu0, b_u0, items_df, i2idx, n_i, alpha=50.0)

    preds_acc = np.zeros(len(pred_df), dtype=np.float64)
    for s in seeds:
        mu, b_u, b_i, P, Q = fit_wr_als(
            u_tr, i_tr, r_tr, n_u, n_i, rank=rank, reg_f=reg_f, reg_f0=reg_f0,
            reg_u_b=reg_u_b, reg_i_b=reg_i_b, item_prior=prior,
            prior_reg=prior_reg, n_iter=n_iter, seed=s
        )
        preds_acc += clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1))
    return preds_acc / len(seeds)


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_als_mf.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr, r_tr = tr['u'].values, tr['i'].values, tr['rating'].values.astype(np.float64)
    u_pr, i_pr = val['u'].values, val['i'].values

    mu0, b_u0, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=10.0, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu0, b_u0, items, i2idx, n_i, alpha=50.0)

    log_line("=== Model 6: Fast WR-ALS Matrix Factorization Tuning (1-thread BLAS) ===", logfile)
    best_rmse, best_params, best_pred = 99.0, None, None

    configs = [
        (16, 0.065, 0.0), (16, 0.085, 0.0),
        (24, 0.085, 0.0), (24, 0.105, 0.0),
        (32, 0.095, 0.0), (32, 0.115, 0.0),
        (48, 0.110, 0.0), (48, 0.135, 0.0),
        (32, 0.090, 2.0), (48, 0.100, 3.0),
        (64, 0.120, 3.0), (64, 0.145, 3.0),
    ]
    for rank, reg_f, reg_f0 in configs:
        t1 = time.time()
        mu, b_u, b_i, P, Q = fit_wr_als(
            u_tr, i_tr, r_tr, n_u, n_i, rank=rank, reg_f=reg_f, reg_f0=reg_f0,
            reg_u_b=5.0, reg_i_b=10.0, item_prior=prior, prior_reg=3.0, n_iter=18, seed=42
        )
        pred = clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1))
        score = rmse(y_val, pred)
        log_line(f"  WR-ALS rank={rank:2d}, reg_f={reg_f:.3f}, f0={reg_f0:.1f} -> val RMSE = {score:.6f} ({time.time()-t1:.1f}s)", logfile)
        if score < best_rmse:
            best_rmse = score
            best_params = {'rank': rank, 'reg_f': reg_f, 'reg_f0': reg_f0,
                           'reg_u_b': 5.0, 'reg_i_b': 10.0, 'prior_reg': 3.0, 'n_iter': 18}
            best_pred = pred

    # 3-seed average on best config
    p_3s = train_and_predict(tr, val, users, items, u2idx, i2idx,
                             seeds=(42, 1024, 2026), **best_params)
    s_3s = rmse(y_val, p_3s)
    log_line(f"  3-seed avg best WR-ALS -> val RMSE = {s_3s:.6f}", logfile)
    if s_3s < best_rmse:
        best_rmse, best_pred = s_3s, p_3s
        best_params['seeds'] = [42, 1024, 2026]
    else:
        best_params['seeds'] = [42]

    save_preds('als_mf', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE als_mf in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
