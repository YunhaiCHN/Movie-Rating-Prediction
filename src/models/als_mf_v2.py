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
from src.models.als_mf import fit_wr_als, train_and_predict

if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_als_mf_v2.log'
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

    log_line("=== WR-ALS v2: Focused High-Accuracy Grid (n_iter=25) ===", logfile)
    best_rmse, best_params, best_pred = 99.0, None, None

    configs = [
        (10, 0.065, 0.0), (10, 0.080, 0.0),
        (14, 0.075, 0.0), (14, 0.090, 0.0),
        (18, 0.080, 0.0), (18, 0.095, 0.0),
        (24, 0.085, 0.0), (24, 0.075, 1.5),
        (32, 0.085, 1.5), (32, 0.075, 3.0),
        (48, 0.075, 4.0), (64, 0.075, 5.0),
    ]
    # Also save top diverse ranks for multi-rank blend!
    for rank, reg_f, reg_f0 in configs:
        t1 = time.time()
        mu, b_u, b_i, P, Q = fit_wr_als(
            u_tr, i_tr, r_tr, n_u, n_i, rank=rank, reg_f=reg_f, reg_f0=reg_f0,
            reg_u_b=5.0, reg_i_b=10.0, item_prior=prior, prior_reg=3.0, n_iter=25, seed=42
        )
        pred = clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1))
        score = rmse(y_val, pred)
        log_line(f"  WR-ALS rank={rank:2d}, reg_f={reg_f:.3f}, f0={reg_f0:.1f} -> val RMSE = {score:.6f} ({time.time()-t1:.1f}s)", logfile)
        if score < best_rmse:
            best_rmse = score
            best_params = {'rank': rank, 'reg_f': reg_f, 'reg_f0': reg_f0,
                           'reg_u_b': 5.0, 'reg_i_b': 10.0, 'prior_reg': 3.0, 'n_iter': 25}
            best_pred = pred

    # 5-seed ensemble on best config!
    seeds5 = (42, 101, 202, 1024, 2026)
    p_5s = train_and_predict(tr, val, users, items, u2idx, i2idx, seeds=seeds5, **best_params)
    s_5s = rmse(y_val, p_5s)
    log_line(f"  5-seed avg best WR-ALS {best_params} -> val RMSE = {s_5s:.6f}", logfile)

    if s_5s < 0.860009:
        save_preds('als_mf', val_pred=p_5s, meta={'val_rmse': s_5s, 'params': dict(best_params, seeds=list(seeds5))})
        log_line(f"UPDATED als_mf -> {s_5s:.6f} (beat v1 0.860009)", logfile)
    else:
        log_line(f"KEPT als_mf v1 (0.860009 >= v2 {s_5s:.6f})", logfile)
    log_line(f"DONE als_mf_v2 in {time.time()-t0:.1f}s", logfile)
