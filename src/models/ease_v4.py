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

if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_ease_v4.log'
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

    log_line("=== EASE^R v4: Expanded Double-Density Power Grid ===", logfile)
    best_rmse, best_params, best_pred = 99.0, None, None
    for lam in [3500.0, 5000.0, 7000.0]:
        for imp_w in [0.45, 0.60]:
            W_R, W_B = compute_ease_weights(R, B, lam=lam, use_implicit=True, imp_weight=imp_w)
            d = compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=imp_w)
            for up in [-0.60, -0.50, -0.40, -0.30]:
                du = d * np.power(np.maximum(u_cnt_val, 1.0) / 100.0, up)
                for ip in [-0.60, -0.45, -0.30, -0.20]:
                    dui = du * np.power(np.maximum(i_cnt_val, 1.0) / 200.0, ip)
                    a_opt = fit_scale_params(dui, base, y_val)
                    p = clip_preds(base + a_opt * dui)
                    s = rmse(y_val, p)
                    if s < best_rmse:
                        best_rmse, best_pred = s, p
                        best_params = {'lam': lam, 'use_implicit': True, 'imp_weight': imp_w,
                                       'alpha': round(a_opt, 4), 'user_pow': up, 'item_pow': ip}
                        log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    if best_rmse < 0.866179:
        save_preds('ease', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
        log_line(f"UPDATED ease -> {best_rmse:.6f} (beat v3 0.866179)", logfile)
    log_line(f"DONE ease_v4 in {time.time()-t0:.1f}s | best={best_rmse:.6f}", logfile)
