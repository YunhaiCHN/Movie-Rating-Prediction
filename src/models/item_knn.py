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


def compute_item_sim(R, B, shrink=50.0, beta=0.0):
    """
    Compute item-item shrunk Cosine (Pearson on residuals) similarity matrix:
        sim(i, j) = (R^T R)_ij / (sqrt(sum r_ui^2) * sqrt(sum r_uj^2) + shrink)
    Optional significance weighting: * C_ij / (C_ij + beta)
    (using common-user variance vs full variance).
    """
    G = (R.T @ R).toarray().astype(np.float32)
    norms = np.sqrt(np.maximum(np.diag(G), 1e-8))
    denom = np.outer(norms, norms) + shrink
    S = G / denom
    if beta > 0:
        C = (B.T @ B).toarray().astype(np.float32)
        S *= (C / (C + beta))
    np.fill_diagonal(S, 0.0)
    return S


def predict_item_knn(S, R, B, base, u_pr, i_pr, top_k=40, sim_power=1.0,
                     alpha=1.0, denom_shrink=0.0, only_positive=True):
    """
    Exact per-(u, i) Top-K ItemKNN prediction using precomputed similarity matrix S.
    Vectorized per user over all rated items of user u!
    """
    if only_positive:
        S_use = np.maximum(S, 0.0).astype(np.float32)
    else:
        S_use = S.astype(np.float32)

    delta = np.zeros(len(u_pr), dtype=np.float64)
    order = np.argsort(u_pr, kind='mergesort')
    u_sorted = u_pr[order]
    i_sorted = i_pr[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    indptr = R.indptr
    indices = R.indices
    data = R.data

    for pos, u_id in enumerate(unique_u):
        s_idx, e_idx = starts[pos], starts[pos] + counts[pos]
        ii = i_sorted[s_idx:e_idx]

        r_start, r_end = indptr[u_id], indptr[u_id + 1]
        if r_start == r_end:
            continue
        hist_i = indices[r_start:r_end]
        hist_r = data[r_start:r_end]

        # Shape: (len(ii), len(hist_i))
        sims = S_use[np.ix_(ii, hist_i)]
        if only_positive:
            if len(hist_i) > top_k:
                # Top-k per row using argpartition
                idx_k = np.argpartition(sims, -top_k, axis=1)[:, -top_k:]
                rows = np.arange(len(ii))[:, None]
                top_sims = sims[rows, idx_k]
                top_res = hist_r[idx_k]
            else:
                top_sims = sims
                top_res = np.broadcast_to(hist_r[None, :], sims.shape)
            w = np.power(top_sims, sim_power) if sim_power != 1.0 else top_sims
            num = np.sum(w * top_res, axis=1)
            den = np.sum(w, axis=1) + denom_shrink
        else:
            abs_sims = np.abs(sims)
            if len(hist_i) > top_k:
                idx_k = np.argpartition(abs_sims, -top_k, axis=1)[:, -top_k:]
                rows = np.arange(len(ii))[:, None]
                top_sims = sims[rows, idx_k]
                top_abs = abs_sims[rows, idx_k]
                top_res = hist_r[idx_k]
            else:
                top_sims = sims
                top_abs = abs_sims
                top_res = np.broadcast_to(hist_r[None, :], sims.shape)
            w_abs = np.power(top_abs, sim_power) if sim_power != 1.0 else top_abs
            w = np.sign(top_sims) * w_abs
            num = np.sum(w * top_res, axis=1)
            den = np.sum(w_abs, axis=1) + denom_shrink

        vals = np.zeros(len(ii), dtype=np.float64)
        ok = den > 1e-8
        vals[ok] = num[ok] / den[ok]
        delta[order[s_idx:e_idx]] = vals

    return clip_preds(base + alpha * delta)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      reg_u=5.0, reg_i=12.0, prior_reg=3.0,
                      shrink=2.0, beta=0.0, top_k=30, sim_power=1.0,
                      alpha=1.0, denom_shrink=0.0, only_positive=False):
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

    S = compute_item_sim(R, B, shrink=shrink, beta=beta)
    u_pr = pred_df['u'].values
    i_pr = pred_df['i'].values
    base = mu + b_u[u_pr] + b_i[i_pr]

    return predict_item_knn(S, R, B, base, u_pr, i_pr,
                            top_k=top_k, sim_power=sim_power, alpha=alpha,
                            denom_shrink=denom_shrink, only_positive=only_positive)


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_item_knn.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values
    n_u, n_i = len(u2idx), len(i2idx)

    u_tr, i_tr, r_tr = tr['u'].values, tr['i'].values, tr['rating'].values.astype(np.float64)
    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0,
                                  n_iter=20, item_prior=prior, prior_reg=3.0)
    res = (r_tr - mu - b_u[u_tr] - b_i[i_tr]).astype(np.float32)
    R = sparse.csr_matrix((res, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    B = sparse.csr_matrix((np.ones(len(r_tr), dtype=np.float32), (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    u_pr, i_pr = val['u'].values, val['i'].values
    base = mu + b_u[u_pr] + b_i[i_pr]

    log_line("=== Model 3: ItemKNN (residual shrunk cosine) Tuning ===", logfile)
    best_rmse = 99.0
    best_params = None
    best_pred = None

    for beta in [0.0, 20.0, 50.0]:
        for shrink in [10.0, 50.0]:
            S = compute_item_sim(R, B, shrink=shrink, beta=beta)
            for only_pos in [False, True]:
                for top_k in [25, 45, 70]:
                    for sp in [1.0, 1.5, 2.0]:
                        pred = predict_item_knn(S, R, B, base, u_pr, i_pr,
                                                top_k=top_k, sim_power=sp, alpha=1.0,
                                                denom_shrink=0.05, only_positive=only_pos)
                        score = rmse(y_val, pred)
                        if score < best_rmse:
                            best_rmse = score
                            best_params = {
                                'shrink': shrink, 'beta': beta, 'only_positive': only_pos,
                                'top_k': top_k, 'sim_power': sp, 'denom_shrink': 0.05, 'alpha': 1.0
                            }
                            best_pred = pred
                            log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    # Fine-tune alpha & denom_shrink around best
    S_best = compute_item_sim(R, B, shrink=best_params['shrink'], beta=best_params['beta'])
    for ds in [0.0, 0.02, 0.1, 0.3, 0.8]:
        for alpha in [0.95, 1.0, 1.08, 1.15]:
            pred = predict_item_knn(S_best, R, B, base, u_pr, i_pr,
                                    top_k=best_params['top_k'], sim_power=best_params['sim_power'],
                                    alpha=alpha, denom_shrink=ds, only_positive=best_params['only_positive'])
            score = rmse(y_val, pred)
            if score < best_rmse:
                best_rmse = score
                best_params = dict(best_params, denom_shrink=ds, alpha=alpha)
                best_pred = pred
                log_line(f"  FINE BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    save_preds('item_knn', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE item_knn in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
