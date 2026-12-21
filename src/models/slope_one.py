import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
from scipy import sparse
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    fit_bias_model, fit_item_content_prior, rmse, clip_preds, save_preds, log_line, LOG_DIR
)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      reg_u=5.0, reg_i=10.0, prior_reg=3.0, shrink=5.0,
                      weight_power=1.0, dev_alpha=1.0):
    """
    Weighted Slope One on bias-centered ratings:
        dev(i, j) = sum_{u in U_ij} (r_ui - r_uj) / (n_ij + shrink)
        pred(u, i) = b_ui + dev_alpha * sum_{j in N(u)} w_ij * (dev(i, j) + (res_uj)) / sum w_ij
    Note: using exact sparse matrix algebra for instant computation on 3,883 items!
    Wait: for exact Slope One on *centered* residuals e_ui = r_ui - b_ui:
        sum_{u in U_ij} (e_ui - e_uj) = (R^T B)_ij - (B^T R)_ij
        where R is residual matrix and B is binary observation matrix!
    This avoids Python loops completely and computes ALL 3,883 x 3,883 pairs in ~1 second!
    """
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr = tr_df['u'].values
    i_tr = tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)

    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i,
                                  n_iter=20, item_prior=prior, prior_reg=prior_reg)

    res = (r_tr - mu - b_u[u_tr] - b_i[i_tr]).astype(np.float32)

    R = sparse.csr_matrix((res, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    B = sparse.csr_matrix((np.ones(len(r_tr), dtype=np.float32), (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)

    # Co-occurrence matrix C = B^T B (n_i x n_i)
    C = (B.T @ B).toarray().astype(np.float32)
    np.fill_diagonal(C, 0.0)

    # Sum of residual differences: S_ij = sum_{u in U_ij} (e_ui - e_uj)
    RB = (R.T @ B).toarray().astype(np.float32)
    S = RB - RB.T

    # Shrunk deviation matrix (with zero diag)
    D = S / (C + shrink)
    np.fill_diagonal(D, 0.0)

    # Weight matrix W = C^p
    if weight_power == 1.0:
        W = C
    else:
        W = np.power(C, weight_power).astype(np.float32)

    # Fast exact prediction per user batch:
    # num(u, i) = sum_j W_ij * (D_ij + R_uj) = (B_u @ (W*D).T)_i + (R_u @ W.T)_i
    # den(u, i) = sum_j W_ij * B_uj = (B_u @ W.T)_i
    WD_T = (W * D).T.copy()
    W_T = W.T.copy()

    u_pr = pred_df['u'].values
    i_pr = pred_df['i'].values
    base = mu + b_u[u_pr] + b_i[i_pr]
    delta = np.zeros(len(pred_df), dtype=np.float64)

    # Group prediction indices by user for vectorized dense matmul (super fast!)
    order = np.argsort(u_pr, kind='mergesort')
    u_sorted = u_pr[order]
    i_sorted = i_pr[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    # Process in chunks of users to keep memory tiny
    chunk_size = 512
    for start_idx in range(0, len(unique_u), chunk_size):
        u_chunk = unique_u[start_idx:start_idx + chunk_size]
        B_c = B[u_chunk].toarray()
        R_c = R[u_chunk].toarray()

        num_c = B_c @ WD_T + R_c @ W_T
        den_c = B_c @ W_T

        # Map back row positions
        for loc, u_id in enumerate(u_chunk):
            pos = start_idx + loc
            s = starts[pos]
            e = s + counts[pos]
            ii = i_sorted[s:e]
            d = den_c[loc, ii]
            ok = d > 1e-8
            vals = np.zeros(len(ii), dtype=np.float64)
            vals[ok] = num_c[loc, ii[ok]] / d[ok]
            delta[order[s:e]] = vals

    preds = base + dev_alpha * delta
    return clip_preds(preds)


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_slope_one.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Model 2: Weighted Slope One (residual) Tuning ===", logfile)
    best_rmse = 99.0
    best_params = None
    best_pred = None

    for shrink in [10.0, 25.0, 50.0]:
        for wp in [1.0, 1.5, 2.0]:
            for alpha in [0.85, 0.95, 1.0]:
                pred = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                         shrink=shrink, weight_power=wp, dev_alpha=alpha)
                score = rmse(y_val, pred)
                log_line(f"  shrink={shrink}, wp={wp}, alpha={alpha} -> val RMSE = {score:.6f}", logfile)
                if score < best_rmse:
                    best_rmse = score
                    best_params = {'shrink': shrink, 'weight_power': wp, 'dev_alpha': alpha}
                    best_pred = pred

    save_preds('slope_one', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE slope_one in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f} | params={best_params}", logfile)
