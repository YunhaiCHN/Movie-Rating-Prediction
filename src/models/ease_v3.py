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
from src.models.ease import compute_ease_weights, compute_raw_delta, fit_scale_params


def normalize_items_csr(R, c=50.0):
    col_cnt = np.asarray((R != 0).sum(axis=0)).ravel().astype(np.float32)
    scale = 1.0 / np.sqrt(col_cnt + c)
    return R @ sparse.diags(scale, dtype=np.float32), scale


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_ease_v3.log'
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
    u_cnt_val = np.asarray(B.sum(axis=1)).ravel()[u_pr]
    i_cnt_val = np.asarray(B.sum(axis=0)).ravel()[i_pr]

    log_line("=== EASE^R v3: High-Lambda Boundary + Double Density Scaling ===", logfile)
    best_rmse, best_params, best_pred = 99.0, None, None

    for lam in [2500.0, 4500.0, 7500.0, 12000.0]:
        for imp_w in [0.35, 0.50]:
            W_R, W_B = compute_ease_weights(R, B, lam=lam, use_implicit=True, imp_weight=imp_w)
            d = compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=imp_w)
            # Test double density scaling (u_pow, i_pow)
            for up in [-0.30, -0.20, -0.10]:
                du = d * np.power(np.maximum(u_cnt_val, 1.0) / 100.0, up)
                for ip in [-0.20, 0.0, 0.15]:
                    dui = du * np.power(np.maximum(i_cnt_val, 1.0) / 200.0, ip)
                    a_opt = fit_scale_params(dui, base, y_val)
                    p = clip_preds(base + a_opt * dui)
                    s = rmse(y_val, p)
                    if s < best_rmse:
                        best_rmse, best_pred = s, p
                        best_params = {'lam': lam, 'use_implicit': True, 'imp_weight': imp_w,
                                       'alpha': round(a_opt, 4), 'user_pow': up, 'item_pow': ip}
                        log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    save_preds('ease_v3', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    if best_rmse < 0.869892:
        save_preds('ease', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
        log_line(f"UPDATED ease -> {best_rmse:.6f} (beat v2 0.869892)", logfile)
    log_line(f"DONE ease_v3 in {time.time()-t0:.1f}s | best={best_rmse:.6f}", logfile)
