import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
from scipy import sparse
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    fit_bias_model, fit_item_content_prior, log_line, CACHE_DIR, LOG_DIR
)


def compute_item_knn_confidence(tr_df, pred_df, items_df, u2idx, i2idx,
                                top_k=85, sim_power=1.5, denom_shrink=0.12, rec_tau=250.0):
    """
    Compute ZERO-LEAKAGE ItemKNN neighborhood confidence meta-features for Level-2 Stacking:
      0: iknn_max_sim        (max positive similarity to user's history)
      1: iknn_top5_sim       (mean of top-5 positive similarities)
      2: iknn_sum_w          (effective neighborhood weight sum)
      3: iknn_nbr_res_std    (weighted std of neighbor residuals — disagreement!)
      4: iknn_n_pos          (count of positive-similarity rated neighbors)
      5: iknn_same_day_res   (ItemKNN prediction using ONLY user's same-day train items)
      6: iknn_same_day_cnt   (count of user's same-day train items)
    """
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)
    d_tr = tr_df['day'].values.astype(np.float32)

    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0,
                                  n_iter=20, item_prior=prior, prior_reg=3.0)
    res = (r_tr - mu - b_u[u_tr] - b_i[i_tr]).astype(np.float32)
    R = sparse.csr_matrix((res, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    D_mat = sparse.csr_matrix((d_tr, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    G = (R.T @ R).toarray().astype(np.float32)
    norms = np.sqrt(np.maximum(np.diag(G), 1e-8))
    S = np.maximum(G / np.outer(norms, norms), 0.0).astype(np.float32)
    np.fill_diagonal(S, 0.0)

    u_pr, i_pr, d_pr = pred_df['u'].values, pred_df['i'].values, pred_df['day'].values.astype(np.float32)
    feats = np.zeros((len(pred_df), 7), dtype=np.float32)

    order = np.argsort(u_pr, kind='mergesort')
    u_sorted, i_sorted, d_sorted = u_pr[order], i_pr[order], d_pr[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)
    indptr, indices, data = R.indptr, R.indices, R.data
    d_data = D_mat.data

    for pos, u_id in enumerate(unique_u):
        s_idx, e_idx = starts[pos], starts[pos] + counts[pos]
        ii = i_sorted[s_idx:e_idx]
        dd = d_sorted[s_idx:e_idx]
        orig = order[s_idx:e_idx]
        r_start, r_end = indptr[u_id], indptr[u_id + 1]
        if r_start == r_end:
            continue
        hist_i = indices[r_start:r_end]
        hist_r = data[r_start:r_end]
        hist_d = d_data[r_start:r_end]
        sims = S[np.ix_(ii, hist_i)]

        n_pos = (sims > 0).sum(axis=1).astype(np.float32)
        max_sim = sims.max(axis=1)
        if sims.shape[1] >= 5:
            top5 = np.partition(sims, -5, axis=1)[:, -5:].mean(axis=1)
        else:
            top5 = sims.mean(axis=1)

        if len(hist_i) > top_k:
            idx_k = np.argpartition(sims, -top_k, axis=1)[:, -top_k:]
            rows = np.arange(len(ii))[:, None]
            top_sims = sims[rows, idx_k]
            top_res = hist_r[idx_k]
            dt = np.maximum(dd[:, None] - hist_d[idx_k], 0.0)
        else:
            top_sims = sims
            top_res = np.broadcast_to(hist_r[None, :], sims.shape)
            dt = np.maximum(dd[:, None] - hist_d[None, :], 0.0)

        w = np.power(top_sims, sim_power) * np.exp(-dt / rec_tau).astype(np.float32)
        sum_w = w.sum(axis=1)
        mean_r = np.where(sum_w > 1e-8, (w * top_res).sum(axis=1) / np.maximum(sum_w, 1e-8), 0.0)
        var_r = np.where(sum_w > 1e-8, (w * (top_res - mean_r[:, None]) ** 2).sum(axis=1) / np.maximum(sum_w, 1e-8), 0.0)
        std_r = np.sqrt(np.maximum(var_r, 0.0))

        # Same-day neighbor residual (when user has train items on exact same day!)
        same_m = (hist_d[None, :] == dd[:, None])  # (len(ii), len(hist_i))
        sd_cnt = same_m.sum(axis=1).astype(np.float32)
        sd_w = np.where(same_m, np.power(sims, sim_power), 0.0)
        sd_sw = sd_w.sum(axis=1)
        sd_res = np.where(sd_sw > 1e-8, (sd_w * hist_r[None, :]).sum(axis=1) / (sd_sw + denom_shrink), 0.0)

        feats[orig, 0] = max_sim
        feats[orig, 1] = top5
        feats[orig, 2] = sum_w
        feats[orig, 3] = std_r
        feats[orig, 4] = np.log1p(n_pos)
        feats[orig, 5] = sd_res
        feats[orig, 6] = np.log1p(sd_cnt)

    return feats


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/iknn_conf.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    train_idx = add_indices(train, u2idx, i2idx)
    test_idx = add_indices(test, u2idx, i2idx)

    fv = compute_item_knn_confidence(tr, val, items, u2idx, i2idx)
    np.save(f'{CACHE_DIR}/iknn_conf_val.npy', fv)
    log_line(f"Saved iknn_conf_val.npy {fv.shape}", logfile)

    ft = compute_item_knn_confidence(train_idx, test_idx, items, u2idx, i2idx)
    np.save(f'{CACHE_DIR}/iknn_conf_test.npy', ft)
    log_line(f"Saved iknn_conf_test.npy {ft.shape} in {time.time()-t0:.1f}s", logfile)
