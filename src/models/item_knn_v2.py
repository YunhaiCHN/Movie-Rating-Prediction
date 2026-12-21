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
from src.models.item_knn import compute_item_sim, predict_item_knn


def compute_item_sim_common(R, B, shrink=15.0, reg_s=2.0):
    """
    Shrunk Pearson/Cosine similarity using ONLY common raters' norms in the denominator!
    Classic MovieLens/Netflix trick: prevents popular items from having artificially tiny sim!
        num_ij = (R^T R)_ij
        den_ij = sqrt((R^2)^T B)_ij * sqrt(B^T (R^2))_ij + shrink
    (Note: when B is binary, ((R^2)^T B)_ij = sum_{u in U_ij} r_ui^2!)
    """
    R2 = R.multiply(R)
    num = (R.T @ R).toarray().astype(np.float32)
    den_l = (R2.T @ B).toarray().astype(np.float32)
    den_r = den_l.T
    S = num / (np.sqrt(np.maximum(den_l * den_r, 0.0)) + reg_s)
    if shrink > 0:
        C = (B.T @ B).toarray().astype(np.float32)
        S *= (C / (C + shrink))
    np.fill_diagonal(S, 0.0)
    return S


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_item_knn_v2.log'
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

    best_rmse, best_params, best_pred = 99.0, None, None

    log_line("=== ItemKNN v2: Full-Norm Shrunk Cosine (focused grid) ===", logfile)
    for shrink in [0.0, 2.0, 5.0, 10.0]:
        S = compute_item_sim(R, B, shrink=shrink, beta=0.0)
        for top_k in [12, 18, 25, 35]:
            for sp in [1.5, 2.0, 2.5]:
                p = predict_item_knn(S, R, B, base, u_pr, i_pr, top_k=top_k, sim_power=sp,
                                     alpha=1.08, denom_shrink=0.02, only_positive=True)
                s = rmse(y_val, p)
                if s < best_rmse:
                    best_rmse, best_pred = s, p
                    best_params = {'mode': 'full', 'shrink': shrink, 'beta': 0.0, 'top_k': top_k,
                                   'sim_power': sp, 'denom_shrink': 0.02, 'alpha': 1.08, 'only_positive': True}
                    log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    log_line("=== ItemKNN v2: Common-Rater Pearson + Significance Shrinking ===", logfile)
    for beta in [20.0, 50.0, 100.0]:
        S = compute_item_sim_common(R, B, shrink=beta, reg_s=2.0)
        for top_k in [12, 20, 30, 45]:
            for sp in [1.5, 2.0, 3.0]:
                p = predict_item_knn(S, R, B, base, u_pr, i_pr, top_k=top_k, sim_power=sp,
                                     alpha=1.05, denom_shrink=0.02, only_positive=True)
                s = rmse(y_val, p)
                if s < best_rmse:
                    best_rmse, best_pred = s, p
                    best_params = {'mode': 'common', 'shrink': beta, 'beta': 0.0, 'top_k': top_k,
                                   'sim_power': sp, 'denom_shrink': 0.02, 'alpha': 1.05, 'only_positive': True}
                    log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    # Also test BOTH positive and negative neighbors with optimal power on best mode!
    if best_params['mode'] == 'common':
        S_b = compute_item_sim_common(R, B, shrink=best_params['shrink'], reg_s=2.0)
    else:
        S_b = compute_item_sim(R, B, shrink=best_params['shrink'], beta=0.0)

    # Exact optimal 1D alpha & denom_shrink check
    for ds in [0.0, 0.005, 0.02, 0.05, 0.1]:
        for a in [1.0, 1.05, 1.10, 1.15, 1.20]:
            p = predict_item_knn(S_b, R, B, base, u_pr, i_pr,
                                 top_k=best_params['top_k'], sim_power=best_params['sim_power'],
                                 alpha=a, denom_shrink=ds, only_positive=True)
            s = rmse(y_val, p)
            if s < best_rmse:
                best_rmse, best_pred = s, p
                best_params = dict(best_params, denom_shrink=ds, alpha=a)
                log_line(f"  FINE BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    # Save best ItemKNN (also save 'item_knn_common' if it's a different mode!)
    save_preds('item_knn', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE item_knn_v2 in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
