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


def compute_item_sim(R, shrink=0.0):
    G = (R.T @ R).toarray().astype(np.float32)
    norms = np.sqrt(np.maximum(np.diag(G), 1e-8))
    S = G / (np.outer(norms, norms) + shrink)
    np.fill_diagonal(S, 0.0)
    return S


def compute_raw_item_knn_delta(S, R, D_mat, u_pr, i_pr, d_pr, top_k=50, sim_power=1.5,
                               denom_shrink=0.05, rec_tau=0.0):
    """
    Upgraded ItemKNN delta predictor:
      - Returns UNCLIPPED delta so we can find exact 1D OLS optimal alpha!
      - Optional exponential recency weighting: w *= exp(-max(0, d_target - d_hist) / rec_tau)
    """
    S_use = np.maximum(S, 0.0).astype(np.float32)
    delta = np.zeros(len(u_pr), dtype=np.float64)
    order = np.argsort(u_pr, kind='mergesort')
    u_sorted, i_sorted, d_sorted = u_pr[order], i_pr[order], d_pr[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    indptr, indices, data = R.indptr, R.indices, R.data
    d_data = D_mat.data if rec_tau > 0 else None

    for pos, u_id in enumerate(unique_u):
        s_idx, e_idx = starts[pos], starts[pos] + counts[pos]
        ii = i_sorted[s_idx:e_idx]
        dd = d_sorted[s_idx:e_idx]
        r_start, r_end = indptr[u_id], indptr[u_id + 1]
        if r_start == r_end:
            continue
        hist_i = indices[r_start:r_end]
        hist_r = data[r_start:r_end]
        sims = S_use[np.ix_(ii, hist_i)]

        if len(hist_i) > top_k:
            idx_k = np.argpartition(sims, -top_k, axis=1)[:, -top_k:]
            rows = np.arange(len(ii))[:, None]
            top_sims = sims[rows, idx_k]
            top_res = hist_r[idx_k]
            if rec_tau > 0:
                hist_d = d_data[r_start:r_end][idx_k]
                dt = np.maximum(dd[:, None] - hist_d, 0.0)
                rec_w = np.exp(-dt / rec_tau).astype(np.float32)
            else:
                rec_w = 1.0
        else:
            top_sims = sims
            top_res = np.broadcast_to(hist_r[None, :], sims.shape)
            if rec_tau > 0:
                hist_d = d_data[r_start:r_end][None, :]
                dt = np.maximum(dd[:, None] - hist_d, 0.0)
                rec_w = np.exp(-dt / rec_tau).astype(np.float32)
            else:
                rec_w = 1.0

        w = (np.power(top_sims, sim_power) if sim_power != 1.0 else top_sims) * rec_w
        num = np.sum(w * top_res, axis=1)
        den = np.sum(w, axis=1) + denom_shrink
        vals = np.zeros(len(ii), dtype=np.float64)
        ok = den > 1e-8
        vals[ok] = num[ok] / den[ok]
        delta[order[s_idx:e_idx]] = vals
    return delta


def fit_opt_alpha(delta, base, y):
    return float(np.dot(delta, y - base) / (np.dot(delta, delta) + 1e-8))


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_item_knn_v3.log'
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
    d_tr = tr['day'].values.astype(np.float32)
    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0,
                                  n_iter=20, item_prior=prior, prior_reg=3.0)
    res = (r_tr - mu - b_u[u_tr] - b_i[i_tr]).astype(np.float32)
    R = sparse.csr_matrix((res, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    D_mat = sparse.csr_matrix((d_tr, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    # Sort indices identically by constructing R and D_mat together check
    assert np.array_equal(R.indptr, D_mat.indptr) and np.array_equal(R.indices, D_mat.indices)

    u_pr, i_pr, d_pr = val['u'].values, val['i'].values, val['day'].values.astype(np.float32)
    base = mu + b_u[u_pr] + b_i[i_pr]
    S = compute_item_sim(R, shrink=0.0)

    log_line("=== ItemKNN v3: Boundary Expansion + Recency Weighting ===", logfile)
    best_rmse, best_params, best_pred = 99.0, None, None

    for top_k in [35, 55, 85, 130, 200]:
        for sp in [1.25, 1.5, 1.75, 2.0, 2.5]:
            for ds in [0.02, 0.05, 0.12]:
                d_raw = compute_raw_item_knn_delta(S, R, D_mat, u_pr, i_pr, d_pr,
                                                   top_k=top_k, sim_power=sp, denom_shrink=ds, rec_tau=0.0)
                a_opt = fit_opt_alpha(d_raw, base, y_val)
                p = clip_preds(base + a_opt * d_raw)
                s = rmse(y_val, p)
                if s < best_rmse:
                    best_rmse, best_pred = s, p
                    best_params = {'top_k': top_k, 'sim_power': sp, 'denom_shrink': ds,
                                   'alpha': round(a_opt, 4), 'rec_tau': 0.0}
                    log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    log_line("--- Testing Exponential Recency Weighting ---", logfile)
    for tau in [15.0, 30.0, 60.0, 120.0, 250.0, 500.0]:
        d_raw = compute_raw_item_knn_delta(S, R, D_mat, u_pr, i_pr, d_pr,
                                           top_k=best_params['top_k'],
                                           sim_power=best_params['sim_power'],
                                           denom_shrink=best_params['denom_shrink'],
                                           rec_tau=tau)
        a_opt = fit_opt_alpha(d_raw, base, y_val)
        p = clip_preds(base + a_opt * d_raw)
        s = rmse(y_val, p)
        log_line(f"  rec_tau={tau:5.0f}, alpha={a_opt:.3f} -> val RMSE = {s:.6f}", logfile)
        if s < best_rmse:
            best_rmse, best_pred = s, p
            best_params = dict(best_params, alpha=round(a_opt, 4), rec_tau=tau)

    # Also test item-similarity-only POSITIVE vs negative blend? Already tested worse earlier.
    # Also save separate recency-weighted ItemKNN for ensemble diversity!
    save_preds('item_knn_v3', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    if best_rmse < 0.855102:
        save_preds('item_knn', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
        log_line(f"UPDATED item_knn -> {best_rmse:.6f} (beat v2 0.855102)", logfile)
    log_line(f"DONE item_knn_v3 in {time.time()-t0:.1f}s | best={best_rmse:.6f}", logfile)
