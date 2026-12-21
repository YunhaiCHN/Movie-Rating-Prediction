import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    fit_bias_model, fit_item_content_prior, rmse, clip_preds, save_preds, log_line, LOG_DIR
)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      reg_u=5.0, reg_i=12.0, n_iter=25, prior_reg=3.0, prior_alpha=50.0,
                      use_content_prior=True):
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr = tr_df['u'].values
    i_tr = tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)

    # First pass for rough b_u to estimate item content prior
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i, n_iter=15)

    item_prior = None
    if use_content_prior:
        item_prior = fit_item_content_prior(
            u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=prior_alpha
        )
        mu, b_u, b_i = fit_bias_model(
            u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i, n_iter=n_iter,
            item_prior=item_prior, prior_reg=prior_reg
        )

    u_pr = pred_df['u'].values
    i_pr = pred_df['i'].values
    preds = mu + b_u[u_pr] + b_i[i_pr]
    return clip_preds(preds), {'mu': mu, 'b_u': b_u, 'b_i': b_i, 'item_prior': item_prior}


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_bias.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Model 1: Bias Baseline Tuning ===", logfile)
    best_rmse = 99.0
    best_params = None
    best_pred = None

    # Compare without content prior first
    p_no_prior, _ = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                      reg_u=5.0, reg_i=10.0, use_content_prior=False)
    log_line(f"No content prior (reg_u=5, reg_i=10): val RMSE = {rmse(y_val, p_no_prior):.6f}", logfile)

    for reg_u in [3.0, 5.0, 8.0, 12.0]:
        for reg_i in [5.0, 10.0, 15.0, 20.0]:
            for prior_reg in [1.0, 3.0, 6.0]:
                pred, _ = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                            reg_u=reg_u, reg_i=reg_i, prior_reg=prior_reg, prior_alpha=50.0)
                score = rmse(y_val, pred)
                if score < best_rmse:
                    best_rmse = score
                    best_params = {'reg_u': reg_u, 'reg_i': reg_i, 'prior_reg': prior_reg, 'prior_alpha': 50.0}
                    best_pred = pred
                    log_line(f"  NEW BEST {best_params} -> val RMSE = {best_rmse:.6f}", logfile)

    save_preds('bias', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE bias in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
