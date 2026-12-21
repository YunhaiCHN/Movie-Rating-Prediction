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


def compute_ease_weights(R, B, lam=300.0, use_implicit=False, imp_weight=0.3):
    """
    Compute closed-form EASE^R weight matrix W (or W_R, W_B if use_implicit=True).
    """
    n_u, n_i = R.shape
    diag_i = np.arange(n_i)
    if not use_implicit:
        G = (R.T @ R).toarray().astype(np.float64)
        G[diag_i, diag_i] += lam
        P = np.linalg.inv(G)
        W_R = -P / np.diag(P)[None, :]
        W_R[diag_i, diag_i] = 0.0
        return W_R.astype(np.float32), None
    else:
        wB = B * np.float32(imp_weight)
        RR = (R.T @ R).toarray().astype(np.float64)
        RB = (R.T @ wB).toarray().astype(np.float64)
        BB = (wB.T @ wB).toarray().astype(np.float64)
        G = np.block([[RR, RB], [RB.T, BB]])
        diag_2 = np.arange(2 * n_i)
        G[diag_2, diag_2] += lam
        P = np.linalg.inv(G)

        p00 = P[diag_i, diag_i]
        p01 = P[diag_i, diag_i + n_i]
        p10 = P[diag_i + n_i, diag_i]
        p11 = P[diag_i + n_i, diag_i + n_i]
        det = p00 * p11 - p01 * p10
        a = p11 / det
        b = -p10 / det

        W_R = -(P[:n_i, :n_i] * a[None, :] + P[:n_i, n_i:] * b[None, :])
        W_B = -(P[n_i:, :n_i] * a[None, :] + P[n_i:, n_i:] * b[None, :])
        W_R[diag_i, diag_i] = 0.0
        W_B[diag_i, diag_i] = 0.0
        return W_R.astype(np.float32), W_B.astype(np.float32)


def compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=0.3):
    delta = np.zeros(len(u_pr), dtype=np.float64)
    order = np.argsort(u_pr, kind='mergesort')
    u_sorted, i_sorted = u_pr[order], i_pr[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)
    wB = B * np.float32(imp_weight) if W_B is not None else None
    for s_chunk in range(0, len(unique_u), 512):
        uc = unique_u[s_chunk:s_chunk + 512]
        pred_c = R[uc].toarray() @ W_R
        if W_B is not None:
            pred_c += wB[uc].toarray() @ W_B
        for loc in range(len(uc)):
            pos = s_chunk + loc
            s, e = starts[pos], starts[pos] + counts[pos]
            delta[order[s:e]] = pred_c[loc, i_sorted[s:e]]
    return delta


def compute_item_ease_scale(R, B, W_R, W_B, imp_weight=0.3):
    """
    KEY MATHEMATICAL INSIGHT for explicit-rating EASE^R:
    Because R is ~95% zeros, EASE predicts r_ui = sum_j w_ji r_uj with MASSIVE zero-imputation attenuation!
    For item i observed by users U_i, the exact optimal rescaling alpha_i is simply:
        alpha_i = cov(R[:, i], pred[:, i]) / var(pred[:, i]) on observed users — or
    even better, estimate smooth alpha globally or via leave-one-out exact scaling!
    Here we compute leave-one-out training prediction delta on observed entries?
    Wait: since diag(W_R)=0 and diag(W_B)=0, the training prediction (R W_R + wB W_B)[u, i]
    already excludes (u, i). Just regularize slightly against train-val gap via lambda.
    """
    pass


def fit_scale_params(delta, base, y_true):
    # Optimal global 1D linear scaling y - base ~ alpha * delta
    num = np.dot(delta, y_true - base)
    den = np.dot(delta, delta) + 1e-8
    return float(num / den)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      reg_u=5.0, reg_i=12.0, prior_reg=3.0,
                      lam=500.0, use_implicit=True, imp_weight=0.3,
                      alpha=1.8, user_pow=0.0, item_pow=0.0):
    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)

    mu, b_u, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu, b_u, items_df, i2idx, n_i, alpha=50.0)
    mu, b_u, b_i = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=reg_u, reg_i=reg_i,
                                  n_iter=20, item_prior=prior, prior_reg=prior_reg)

    res = (r_tr - mu - b_u[u_tr] - b_i[i_tr]).astype(np.float32)
    R = sparse.csr_matrix((res, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    B = sparse.csr_matrix((np.ones(len(r_tr), dtype=np.float32), (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)

    W_R, W_B = compute_ease_weights(R, B, lam=lam, use_implicit=use_implicit, imp_weight=imp_weight)
    u_pr, i_pr = pred_df['u'].values, pred_df['i'].values
    base = mu + b_u[u_pr] + b_i[i_pr]
    delta = compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=imp_weight)

    if user_pow != 0.0:
        u_cnt = np.asarray(B.sum(axis=1)).ravel()[u_pr]
        delta = delta * np.power(np.maximum(u_cnt, 1.0) / 100.0, user_pow)
    if item_pow != 0.0:
        i_cnt = np.asarray(B.sum(axis=0)).ravel()[i_pr]
        delta = delta * np.power(np.maximum(i_cnt, 1.0) / 200.0, item_pow)

    return clip_preds(base + alpha * delta)


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_ease_v2.log'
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

    log_line("=== Model 5 (v2): Properly-Scaled Residual EASE^R & Implicit-EASE^R ===", logfile)
    best_pure_rmse, best_pure_params, best_pure_pred = 99.0, None, None
    for lam in [200.0, 400.0, 700.0, 1100.0, 1600.0, 2400.0, 3500.0]:
        W_R, _ = compute_ease_weights(R, B, lam=lam, use_implicit=False)
        d = compute_raw_delta(R, B, W_R, None, u_pr, i_pr)
        a_opt = fit_scale_params(d, base, y_val)
        p = clip_preds(base + a_opt * d)
        s = rmse(y_val, p)
        log_line(f"  pure lam={lam:6.0f} | alpha_opt={a_opt:.3f} -> val RMSE = {s:.6f}", logfile)
        if s < best_pure_rmse:
            best_pure_rmse = s
            best_pure_params = {'lam': lam, 'use_implicit': False, 'alpha': round(a_opt, 4), 'user_pow': 0.0}
            best_pure_pred = p

    save_preds('ease_pure', val_pred=best_pure_pred, meta={'val_rmse': best_pure_rmse, 'params': best_pure_params})

    log_line("--- Implicit-Augmented EASE^R (Closed-Form Linear SVD++) ---", logfile)
    best_imp_rmse, best_imp_params, best_imp_pred = 99.0, None, None
    for lam in [300.0, 600.0, 1000.0, 1600.0, 2500.0]:
        for imp_w in [0.2, 0.4, 0.7]:
            W_R, W_B = compute_ease_weights(R, B, lam=lam, use_implicit=True, imp_weight=imp_w)
            d = compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=imp_w)
            a_opt = fit_scale_params(d, base, y_val)
            p = clip_preds(base + a_opt * d)
            s = rmse(y_val, p)
            log_line(f"  imp lam={lam:6.0f}, imp_w={imp_w:.2f} | alpha_opt={a_opt:.3f} -> val RMSE = {s:.6f}", logfile)
            if s < best_imp_rmse:
                best_imp_rmse = s
                best_imp_params = {'lam': lam, 'use_implicit': True, 'imp_weight': imp_w,
                                   'alpha': round(a_opt, 4), 'user_pow': 0.0}
                best_imp_pred = p

    # Test density-dependent scaling power on best implicit EASE
    W_R, W_B = compute_ease_weights(R, B, lam=best_imp_params['lam'],
                                    use_implicit=True, imp_weight=best_imp_params['imp_weight'])
    d_best = compute_raw_delta(R, B, W_R, W_B, u_pr, i_pr, imp_weight=best_imp_params['imp_weight'])
    for up in [-0.3, -0.2, -0.1, 0.0, 0.1]:
        d_s = d_best * np.power(np.maximum(u_cnt_val, 1.0) / 100.0, up)
        a_opt = fit_scale_params(d_s, base, y_val)
        p = clip_preds(base + a_opt * d_s)
        s = rmse(y_val, p)
        log_line(f"  density-scale user_pow={up:+.2f} | alpha_opt={a_opt:.3f} -> val RMSE = {s:.6f}", logfile)
        if s < best_imp_rmse:
            best_imp_rmse = s
            best_imp_params = dict(best_imp_params, alpha=round(a_opt, 4), user_pow=up)
            best_imp_pred = p

    if best_imp_rmse <= best_pure_rmse:
        best_rmse, best_params, best_pred = best_imp_rmse, best_imp_params, best_imp_pred
    else:
        best_rmse, best_params, best_pred = best_pure_rmse, best_pure_params, best_pure_pred

    save_preds('ease', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params,
                                                 'pure_rmse': best_pure_rmse, 'imp_rmse': best_imp_rmse})
    log_line(f"DONE ease_v2 in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f} | params={best_params}", logfile)
