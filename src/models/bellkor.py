import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    fit_bias_model, fit_item_content_prior, rmse, clip_preds, save_preds, log_line, LOG_DIR
)


class BellKorLinearNeighborhood(nn.Module):
    """
    Koren (2008, KDD) Full-Rank Linear Neighborhood Model (BellKor Netflix Prize):
        r_hat(u, i) = mu + b_u + b_i
                    + |R(u)|^{-1/2} * sum_{j in R(u), j != i} [ (r_uj - b_uj^0) * W_ji + C_ji ]
    PURELY LINEAR model (zero hidden layers, zero nonlinear activations — NOT a deep model!).
    Unlike EASE^R (zero-imputed over ALL missing entries) and ItemKNN (heuristic cosine),
    this learns full-rank explicit weights W and implicit weights C DIRECTLY on OBSERVED ratings!
    Zero-diagonal constraint enforced strictly on every forward pass!
    """
    def __init__(self, n_users, n_items, mu_init=3.62, b_u_init=None, b_i_init=None):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(mu_init)))
        self.b_u = nn.Embedding(n_users, 1)
        self.b_i = nn.Embedding(n_items, 1)
        if b_u_init is not None:
            self.b_u.weight.data.copy_(torch.tensor(b_u_init, dtype=torch.float32)[:, None])
        else:
            nn.init.zeros_(self.b_u.weight)
        if b_i_init is not None:
            self.b_i.weight.data.copy_(torch.tensor(b_i_init, dtype=torch.float32)[:, None])
        else:
            nn.init.zeros_(self.b_i.weight)

        # Full-rank item-item weight matrices (n_i x n_i, ~57 MB each in float32)
        self.W = nn.Parameter(torch.zeros(n_items, n_items, dtype=torch.float32))
        self.C = nn.Parameter(torch.zeros(n_items, n_items, dtype=torch.float32))
        self.register_buffer('diag_idx', torch.arange(n_items, dtype=torch.long))

    def predict_user_matrix(self, u_ids, R_u_dense, B_u_dense, norm_u):
        """
        Compute full item-score predictions (batch_u, n_i) for a batch of users.
        EXACT zero-diagonal enforced: item i NEVER uses its own residual r_ui or watch flag B_ui!
        Wait: instead of copying 57MB W to zero diag, we subtract diagonal term directly:
            (R_u @ W)_i - R_ui * W_ii   (exact O(B_u * n_i)!)
        """
        diag_W = self.W[self.diag_idx, self.diag_idx]  # (n_i,)
        diag_C = self.C[self.diag_idx, self.diag_idx]  # (n_i,)
        exp_part = R_u_dense @ self.W - R_u_dense * diag_W[None, :]
        imp_part = B_u_dense @ self.C - B_u_dense * diag_C[None, :]
        nb = (exp_part + imp_part) * norm_u[:, None]
        return self.mu + self.b_u(u_ids) + self.b_i.weight.T + nb


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      lr=2.5e-2, lam_wc=2e-4, lam_b=1e-4, epochs=16,
                      user_batch_size=64, norm_power=0.5, seed=42,
                      eval_val_df=None, logfile=None, verbose=False):
    """
    Note on regularization:
        We optimize mean MSE over observed entries in each user batch
        + lam_wc * (sum(W^2) + sum(C^2))  [exact global Frobenius ridge!]
        Wait: scaling global Frobenius penalty carefully:
        In a batch of `n_obs` ratings, sum(MSE) / n_obs has gradient ~O(1), while
        `lam_wc * ||W||_F^2` adds gradient `2 * lam_wc * W_ji` directly to every entry!
        (Equivalent to classic Koren per-pair L2 weight decay!)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    n_u, n_i = len(u2idx), len(i2idx)
    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float64)

    mu0, b_u0, _ = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0, n_iter=15)
    prior = fit_item_content_prior(u_tr, i_tr, r_tr, mu0, b_u0, items_df, i2idx, n_i, alpha=50.0)
    mu0, b_u0, b_i0 = fit_bias_model(u_tr, i_tr, r_tr, n_u, n_i, reg_u=5.0, reg_i=12.0,
                                     n_iter=20, item_prior=prior, prior_reg=3.0)

    res_tr = (r_tr - mu0 - b_u0[u_tr] - b_i0[i_tr]).astype(np.float32)
    R_csr = sparse.csr_matrix((res_tr, (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    B_csr = sparse.csr_matrix((np.ones(len(r_tr), dtype=np.float32), (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)
    R_full_t = sparse.csr_matrix((r_tr.astype(np.float32), (u_tr, i_tr)), shape=(n_u, n_i), dtype=np.float32)

    u_cnt = np.asarray(B_csr.sum(axis=1)).ravel().astype(np.float32)
    # Exact Leave-One-Out denominator for training vs full for val/test!
    norm_tr_all = np.power(np.maximum(u_cnt - 1.0, 1.0), -norm_power).astype(np.float32)
    norm_ev_all = np.power(np.maximum(u_cnt, 1.0), -norm_power).astype(np.float32)

    active_users = np.where(u_cnt > 0)[0]

    # Pre-group prediction indices by user for instant eval
    def group_df(df):
        u = df['u'].values
        i = df['i'].values
        has_r = 'rating' in df.columns
        r = df['rating'].values.astype(np.float32) if has_r else None
        ord_idx = np.argsort(u, kind='mergesort')
        us_ = u[ord_idx]
        cnts = np.bincount(us_, minlength=n_u)
        ptrs = np.zeros(n_u + 1, dtype=np.int64)
        ptrs[1:] = np.cumsum(cnts)
        return ord_idx, i[ord_idx], (r[ord_idx] if has_r else None), ptrs

    pr_ord, pr_i, _, pr_ptr = group_df(pred_df)
    has_val = eval_val_df is not None
    if has_val:
        va_ord, va_i, va_r, va_ptr = group_df(eval_val_df)
        y_val = eval_val_df['rating'].values

    model = BellKorLinearNeighborhood(n_u, n_i, mu_init=mu0, b_u_init=b_u0, b_i_init=b_i0)
    optimizer = torch.optim.Adam([
        {'params': [model.W, model.C], 'lr': lr, 'weight_decay': 0.0},
        {'params': [model.mu, model.b_u.weight, model.b_i.weight], 'lr': lr * 0.25, 'weight_decay': 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    def eval_grouped(ord_idx, ii_arr, ptrs, n_rows):
        model.eval()
        out = np.zeros(n_rows, dtype=np.float64)
        with torch.no_grad():
            for s in range(0, n_u, 256):
                ub = [u for u in range(s, min(s + 256, n_u)) if ptrs[u] < ptrs[u + 1]]
                if not ub:
                    continue
                Ru = torch.from_numpy(R_csr[ub].toarray())
                Bu = torch.from_numpy(B_csr[ub].toarray())
                nu = torch.from_numpy(norm_ev_all[ub])
                u_t = torch.tensor(ub, dtype=torch.long)
                scores = model.predict_user_matrix(u_t, Ru, Bu, nu).numpy()
                for loc, uid in enumerate(ub):
                    a, b = ptrs[uid], ptrs[uid + 1]
                    out[ord_idx[a:b]] = scores[loc, ii_arr[a:b]]
        return clip_preds(out)

    best_rmse, best_state, best_epoch = 99.0, None, epochs
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(active_users)
        tot_mse, tot_n = 0.0, 0
        for s in range(0, len(perm), user_batch_size):
            ub = perm[s:s + user_batch_size]
            Ru_np = R_csr[ub].toarray()
            Bu_np = B_csr[ub].toarray()
            Y_np = R_full_t[ub].toarray()

            Ru = torch.from_numpy(Ru_np)
            Bu = torch.from_numpy(Bu_np)
            Yt = torch.from_numpy(Y_np)
            nu = torch.from_numpy(norm_tr_all[ub])
            u_t = torch.tensor(ub, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            scores = model.predict_user_matrix(u_t, Ru, Bu, nu)
            diff = (scores - Yt) * Bu
            n_obs = Bu.sum().clamp(min=1.0)
            mse = (diff * diff).sum() / n_obs
            reg_wc = (model.W.pow(2).sum() + model.C.pow(2).sum())
            reg_b = (model.b_u(u_t).pow(2).mean() + model.b_i.weight.pow(2).mean())
            loss = mse + lam_wc * reg_wc + lam_b * reg_b
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tot_mse += float((diff.detach() ** 2).sum().item())
            tot_n += int(n_obs.item())
        scheduler.step()
        tr_rmse = float(np.sqrt(tot_mse / max(tot_n, 1)))

        if has_val:
            pv = eval_grouped(va_ord, va_i, va_ptr, len(eval_val_df))
            vs = rmse(y_val, pv)
            if verbose:
                log_line(f"  Epoch {ep:02d}/{epochs} | tr_rmse={tr_rmse:.5f} | val_rmse={vs:.6f} ({time.time()-t_ep:.1f}s)", logfile)
            if vs < best_rmse:
                best_rmse, best_epoch = vs, ep
                best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        elif verbose:
            log_line(f"  Epoch {ep:02d}/{epochs} | tr_rmse={tr_rmse:.5f} ({time.time()-t_ep:.1f}s)", logfile)

    if best_state is not None:
        model.load_state_dict(best_state)
    pr_out = eval_grouped(pr_ord, pr_i, pr_ptr, len(pred_df))
    return pr_out, best_rmse, best_epoch


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_bellkor.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== NEW MODEL 9: Koren (2008) BellKor Full-Rank Linear Neighborhood (W + C) ===", logfile)
    configs = [
        {'lr': 5e-3, 'lam_wc': 2e-7, 'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 14},
        {'lr': 5e-3, 'lam_wc': 6e-7, 'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 14},
        {'lr': 5e-3, 'lam_wc': 1.5e-6, 'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 14},
        {'lr': 5e-3, 'lam_wc': 4e-7, 'norm_power': 0.35, 'user_batch_size': 128, 'epochs': 14},
    ]
    best_rmse, best_pred, best_cfg = 99.0, None, None
    for cfg in configs:
        log_line(f"Testing {cfg}", logfile)
        p, vr, be = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                      eval_val_df=val, logfile=logfile, verbose=True, seed=42, **cfg)
        log_line(f"  => best val RMSE = {vr:.6f} at epoch {be}/{cfg['epochs']}", logfile)
        if vr < best_rmse:
            best_rmse, best_pred, best_cfg = vr, p, dict(cfg, best_epoch=be)

    save_preds('bellkor', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_cfg})
    log_line(f"DONE bellkor in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
