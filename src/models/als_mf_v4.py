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
from src.models.als_mf_v3 import fit_wr_als_weighted


def train_and_predict_v4(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                         specs=((12, 0.065, 0.8), (16, 0.070, 1.0), (20, 0.072, 1.2)),
                         tau=500.0, seeds=(42, 101, 202, 2026), n_iter=25):
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)
    d_tr = tr_df['day'].values.astype(np.float64)
    u_pr, i_pr = pred_df['u'].values, pred_df['i'].values

    mu0, b_u0, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=10.0, n_iter=12)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu0, b_u0, items_df, i2idx, n_i, alpha=50.0)

    u_max_d = np.zeros(n_u, dtype=np.float64)
    np.maximum.at(u_max_d, u_tr, d_tr)
    w_use = np.exp(-(u_max_d[u_tr] - d_tr) / tau) if tau > 0 else np.ones_like(r_tr)
    w_use = w_use / np.mean(w_use)

    p_acc = np.zeros(len(pred_df), dtype=np.float64)
    n_models = len(specs) * len(seeds)
    for rk, rf, rf0 in specs:
        for sd in seeds:
            mu, b_u, b_i, P, Q = fit_wr_als_weighted(
                u_tr, i_tr, r_tr, w_use, n_u, n_i, rank=rk, reg_f=rf, reg_f0=rf0,
                item_prior=prior, prior_reg=3.0, n_iter=n_iter, seed=sd
            )
            p_acc += clip_preds(mu + b_u[u_pr] + b_i[i_pr] + np.sum(P[u_pr] * Q[i_pr], axis=1)) / n_models
    return p_acc


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_als_mf_v4.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== WR-ALS v4: Optimal Low-Rank (12+16+20) Time-Weighted Ensemble ===", logfile)
    specs = [(12, 0.065, 0.8), (16, 0.070, 1.0), (20, 0.072, 1.2)]
    seeds = (42, 101, 202, 2026)
    p = train_and_predict_v4(tr, val, users, items, u2idx, i2idx, specs=specs, tau=500.0, seeds=seeds, n_iter=25)
    s = rmse(y_val, p)
    log_line(f"WR-ALS v4 (12+16+20, 4-seed each = 12 models, tau=500) -> val RMSE = {s:.6f} (vs v3 0.857085)", logfile)
    if s < 0.857085:
        save_preds('als_mf', val_pred=p, meta={'val_rmse': s, 'params': {'specs': specs, 'tau': 500.0, 'seeds': list(seeds), 'n_iter': 25}})
        log_line(f"UPDATED als_mf -> {s:.6f}", logfile)
    log_line(f"DONE als_mf_v4 in {time.time()-t0:.1f}s", logfile)
