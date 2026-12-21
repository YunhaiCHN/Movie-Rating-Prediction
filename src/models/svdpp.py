import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
import torch
import torch.nn as nn
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices, parse_item_genres,
    rmse, clip_preds, save_preds, log_line, LOG_DIR
)


class MetaSVDPP(nn.Module):
    """
    Single Deep/Neural Recommendation Base Learner: Explicit-L2 Regularized Meta-SVD++
        r_hat(u, i) = mu + b_u + b_i
                    + (q_i + g_i_proj)^T (p_u + u_meta_proj + |N(u)|^{-1/2} sum_{j in N(u)} y_j)
                    + MLP([u_meta_emb, i_meta_emb, log_u_cnt, log_i_cnt])
    CRITICAL: Uses EXPLICIT classic SVD++ L2 regularization inside the objective!
        L = MSE + lam_b*(b_u^2 + b_i^2) + lam_f*(||p_u||^2 + ||q_i||^2) + lam_y*||imp_u||^2
    """
    def __init__(self, n_users, n_items, n_genders, n_ages, n_occs, n_genres,
                 item_genres_mat, item_year_norm,
                 k=64, mu_init=3.62, mlp_hidden=48, dropout=0.3):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(mu_init)))
        self.b_u = nn.Embedding(n_users, 1)
        self.b_i = nn.Embedding(n_items, 1)
        self.p_u = nn.Embedding(n_users, k)
        self.q_i = nn.Embedding(n_items, k)
        self.y_j = nn.EmbeddingBag(n_items, k, mode='sum', sparse=False)

        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)
        nn.init.normal_(self.p_u.weight, 0.0, 0.02)
        nn.init.normal_(self.q_i.weight, 0.0, 0.02)
        nn.init.normal_(self.y_j.weight, 0.0, 0.015)

        self.register_buffer('item_genres', torch.tensor(item_genres_mat, dtype=torch.float32))
        self.register_buffer('item_year', torch.tensor(item_year_norm, dtype=torch.float32))

        self.e_gender = nn.Embedding(n_genders, 4)
        self.e_age = nn.Embedding(n_ages, 8)
        self.e_occ = nn.Embedding(n_occs, 8)
        self.genre_proj = nn.Linear(n_genres + 2, k, bias=False)
        self.umeta_proj = nn.Linear(4 + 8 + 8, k, bias=False)
        nn.init.normal_(self.genre_proj.weight, 0.0, 0.015)
        nn.init.normal_(self.umeta_proj.weight, 0.0, 0.015)

        in_mlp = 4 + 8 + 8 + n_genres + 2 + 2
        self.mlp = nn.Sequential(
            nn.Linear(in_mlp, mlp_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )
        self.imp_drop = nn.Dropout(0.10)

    def forward_user_batch(self, u_ids, u_hist_items, u_hist_offsets, u_hist_weights,
                           u_idx_local, i_idx, g_u, a_u, o_u, luc_u, lic_i, return_reg_terms=False):
        imp_u_batch = self.y_j(u_hist_items, u_hist_offsets, per_sample_weights=u_hist_weights)
        if self.training:
            imp_u_batch = self.imp_drop(imp_u_batch)

        um_u = torch.cat([self.e_gender(g_u), self.e_age(a_u), self.e_occ(o_u)], dim=-1)
        pu_batch = self.p_u(u_ids)
        u_meta_p = self.umeta_proj(um_u)
        u_vec_batch = pu_batch + imp_u_batch + u_meta_p
        bu_batch = self.b_u(u_ids).squeeze(-1)

        u_vec = u_vec_batch[u_idx_local]
        bu = bu_batch[u_idx_local]
        um = um_u[u_idx_local]

        bi = self.b_i(i_idx).squeeze(-1)
        qi = self.q_i(i_idx)
        im = torch.cat([self.item_genres[i_idx], self.item_year[i_idx]], dim=-1)
        i_meta_p = self.genre_proj(im)
        i_vec = qi + i_meta_p
        dot = (u_vec * i_vec).sum(dim=-1)

        ctx = torch.cat([um, im, luc_u[u_idx_local].unsqueeze(-1), lic_i.unsqueeze(-1)], dim=-1)
        mlp_out = self.mlp(ctx).squeeze(-1)
        pred = self.mu + bu + bi + dot + mlp_out

        if not return_reg_terms:
            return pred

        # Exact per-observation L2 regularization (Koren 2008 SVD++ objective!)
        reg_b = (bu.pow(2) + bi.pow(2)).mean()
        reg_f = (pu_batch[u_idx_local].pow(2).sum(dim=-1) + qi.pow(2).sum(dim=-1)).mean()
        reg_y = imp_u_batch[u_idx_local].pow(2).sum(dim=-1).mean()
        reg_m = (u_meta_p[u_idx_local].pow(2).sum(dim=-1) + i_meta_p.pow(2).sum(dim=-1)).mean()
        return pred, reg_b, reg_f, reg_y, reg_m


def _make_user_index(u_tr, i_tr, r_tr, n_users):
    order = np.argsort(u_tr, kind='mergesort')
    u_s = u_tr[order]
    i_s = i_tr[order].astype(np.int64)
    r_s = r_tr[order].astype(np.float32)
    counts = np.bincount(u_s, minlength=n_users)
    ptrs = np.zeros(n_users + 1, dtype=np.int64)
    ptrs[1:] = np.cumsum(counts)
    return i_s, r_s, ptrs, counts.astype(np.float32)


def _pack_users(user_ids, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                target_dict=None, include_y=True):
    hist_items_list, hist_weights_list = [], []
    hist_offsets = np.zeros(len(user_ids), dtype=np.int64)
    tgt_u_local_list, tgt_i_list, tgt_r_list = [], [], []

    h_pos = 0
    for loc, uid in enumerate(user_ids):
        s, e = ptrs[uid], ptrs[uid + 1]
        n = e - s
        hist_offsets[loc] = h_pos
        if n > 0:
            hist_items_list.append(i_s[s:e])
            hist_weights_list.append(np.full(n, np.float32(1.0 / np.sqrt(n)), dtype=np.float32))
            h_pos += n
        if target_dict is None:
            if n > 0:
                tgt_u_local_list.append(np.full(n, loc, dtype=np.int64))
                tgt_i_list.append(i_s[s:e])
                if include_y:
                    tgt_r_list.append(r_s[s:e])
        else:
            ti = target_dict['i'][uid]
            if len(ti) > 0:
                tgt_u_local_list.append(np.full(len(ti), loc, dtype=np.int64))
                tgt_i_list.append(ti)
                if include_y and 'r' in target_dict:
                    tgt_r_list.append(target_dict['r'][uid])

    u_ids_t = torch.tensor(user_ids, dtype=torch.long)
    hi_t = torch.tensor(np.concatenate(hist_items_list), dtype=torch.long)
    hw_t = torch.tensor(np.concatenate(hist_weights_list), dtype=torch.float32)
    ho_t = torch.tensor(hist_offsets, dtype=torch.long)
    tu_t = torch.tensor(np.concatenate(tgt_u_local_list), dtype=torch.long)
    ti_arr = np.concatenate(tgt_i_list)
    ti_t = torch.tensor(ti_arr, dtype=torch.long)
    g_t = torch.tensor(u_g[user_ids], dtype=torch.long)
    a_t = torch.tensor(u_a[user_ids], dtype=torch.long)
    o_t = torch.tensor(u_o[user_ids], dtype=torch.long)
    luc_t = torch.tensor(u_luc[user_ids], dtype=torch.float32)
    lic_t = torch.tensor(i_lic[ti_arr], dtype=torch.float32)
    tr_t = torch.tensor(np.concatenate(tgt_r_list), dtype=torch.float32) if include_y else None
    return (u_ids_t, hi_t, ho_t, hw_t, tu_t, ti_t, g_t, a_t, o_t, luc_t, lic_t), tr_t


def _build_target_dict(df, n_users):
    u = df['u'].values
    i = df['i'].values.astype(np.int64)
    has_r = 'rating' in df.columns
    r = df['rating'].values.astype(np.float32) if has_r else None
    order = np.argsort(u, kind='mergesort')
    u_s, i_s = u[order], i[order]
    r_s = r[order] if has_r else None
    counts = np.bincount(u_s, minlength=n_users)
    ptrs = np.zeros(n_users + 1, dtype=np.int64)
    ptrs[1:] = np.cumsum(counts)
    out = {
        'i': [i_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
        'orig_order': [order[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
    }
    if has_r:
        out['r'] = [r_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)]
    return out


def _predict_df(model, user_ids, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, target_dict, n_rows):
    model.eval()
    preds = np.zeros(n_rows, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(user_ids), 512):
            ub = [u for u in user_ids[s:s + 512] if len(target_dict['i'][u]) > 0]
            if not ub:
                continue
            args, _ = _pack_users(ub, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                                  target_dict=target_dict, include_y=False)
            p = model.forward_user_batch(*args).numpy()
            orig_idx = np.concatenate([target_dict['orig_order'][u] for u in ub])
            preds[orig_idx] = p
    return clip_preds(preds)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      k=64, lr=5e-3, lam_b=0.004, lam_f=0.06, lam_y=0.06, lam_m=0.08,
                      epochs=32, user_batch_size=128, dropout=0.30, seed=42,
                      eval_val_df=None, logfile=None, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    n_u, n_i = len(u2idx), len(i2idx)
    us = users_df.copy()
    us['u'] = us['user_id'].map(u2idx).astype(np.int64)
    us['g'] = (us['gender'] == 'M').astype(np.int64)
    age_map = {a: idx for idx, a in enumerate(sorted(us['age_group'].unique()))}
    occ_map = {o: idx for idx, o in enumerate(sorted(us['occupation'].unique()))}
    us['a'] = us['age_group'].map(age_map).astype(np.int64)
    us['o'] = us['occupation'].map(occ_map).astype(np.int64)
    us = us.sort_values('u').reset_index(drop=True)
    u_g, u_a, u_o = us['g'].values, us['a'].values, us['o'].values

    items_s = items_df.copy()
    items_s['i'] = items_s['item_id'].map(i2idx).astype(np.int64)
    items_s = items_s.sort_values('i').reset_index(drop=True)
    _, genre_mat = parse_item_genres(items_s)
    yr = items_s['year'].values.astype(np.float32)
    yr_norm = (yr - 1986.0) / 17.0
    item_year_mat = np.column_stack([yr_norm, yr_norm ** 2]).astype(np.float32)

    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float32)
    i_s, r_s, ptrs, u_cnt = _make_user_index(u_tr, i_tr, r_tr, n_u)
    i_cnt = np.bincount(i_tr, minlength=n_i).astype(np.float32)
    u_luc = np.log1p(u_cnt).astype(np.float32)
    i_lic = np.log1p(i_cnt).astype(np.float32)

    active_users = np.where(u_cnt > 0)[0]
    all_users = np.arange(n_u, dtype=np.int64)
    pr_td = _build_target_dict(pred_df, n_u)
    has_val = eval_val_df is not None
    if has_val:
        val_td = _build_target_dict(eval_val_df, n_u)
        y_val = eval_val_df['rating'].values

    model = MetaSVDPP(
        n_u, n_i, n_genders=2, n_ages=len(age_map), n_occs=len(occ_map),
        n_genres=genre_mat.shape[1], item_genres_mat=genre_mat,
        item_year_norm=item_year_mat, k=k, mu_init=float(r_tr.mean()),
        mlp_hidden=48, dropout=dropout
    )
    # Use Adam (no decoupled WD overriding our explicit Koren L2 loss!)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.08)

    best_rmse, best_state, best_epoch = 99.0, None, epochs
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(active_users)
        tot_mse, tot_n = 0.0, 0
        for s in range(0, len(perm), user_batch_size):
            ub = perm[s:s + user_batch_size]
            args, yr_t = _pack_users(ub, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                                     target_dict=None, include_y=True)
            optimizer.zero_grad(set_to_none=True)
            pred, rb, rf, ry, rm = model.forward_user_batch(*args, return_reg_terms=True)
            mse = nn.functional.mse_loss(pred, yr_t)
            loss = mse + lam_b * rb + lam_f * rf + lam_y * ry + lam_m * rm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_mse += float(mse.item()) * len(yr_t)
            tot_n += len(yr_t)
        scheduler.step()
        tr_rmse = float(np.sqrt(tot_mse / tot_n))

        if has_val:
            pv = _predict_df(model, all_users, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, val_td, len(eval_val_df))
            val_s = rmse(y_val, pv)
            if verbose:
                log_line(f"  Epoch {ep:02d}/{epochs} | tr_rmse={tr_rmse:.5f} | val_rmse={val_s:.6f} ({time.time()-t_ep:.1f}s)", logfile)
            if val_s < best_rmse:
                best_rmse, best_epoch = val_s, ep
                best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        elif verbose:
            log_line(f"  Epoch {ep:02d}/{epochs} | tr_rmse={tr_rmse:.5f} ({time.time()-t_ep:.1f}s)", logfile)

    if best_state is not None:
        model.load_state_dict(best_state)
    pr_out = _predict_df(model, all_users, i_s, r_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, pr_td, len(pred_df))
    return pr_out, best_rmse, best_epoch


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_svdpp_v2.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Model 8 (v2): Explicit-L2 Regularized PyTorch Meta-SVD++ ===", logfile)
    best_rmse, best_pred, best_params = 99.0, None, None

    configs = [
        {'k': 48, 'lr': 5e-3, 'lam_b': 0.002, 'lam_f': 0.020, 'lam_y': 0.020, 'lam_m': 0.04, 'epochs': 30},
        {'k': 64, 'lr': 5e-3, 'lam_b': 0.002, 'lam_f': 0.035, 'lam_y': 0.035, 'lam_m': 0.05, 'epochs': 34},
        {'k': 64, 'lr': 5e-3, 'lam_b': 0.003, 'lam_f': 0.055, 'lam_y': 0.055, 'lam_m': 0.07, 'epochs': 36},
    ]
    for cfg in configs:
        log_line(f"Testing config: {cfg}", logfile)
        p, vr, be = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                      eval_val_df=val, logfile=logfile, seed=42, **cfg)
        log_line(f"  => best val RMSE = {vr:.6f} at epoch {be}", logfile)
        if vr < best_rmse:
            best_rmse, best_pred = vr, p
            best_params = dict(cfg, best_epoch=be)

    # 3-seed average for our deep neural model!
    log_line("Running 2 extra seeds on best config for variance reduction...", logfile)
    preds_all = [best_pred]
    best_eps = [best_params['best_epoch']]
    for sd in [1024, 2026]:
        p_s, vr_s, be_s = train_and_predict(
            tr, val, users, items, u2idx, i2idx,
            k=best_params['k'], lr=best_params['lr'],
            lam_b=best_params['lam_b'], lam_f=best_params['lam_f'],
            lam_y=best_params['lam_y'], lam_m=best_params['lam_m'],
            epochs=min(best_params['epochs'], best_params['best_epoch'] + 6),
            eval_val_df=val, logfile=logfile, seed=sd
        )
        preds_all.append(p_s)
        best_eps.append(be_s)
        log_line(f"  seed={sd} val RMSE = {vr_s:.6f} at epoch {be_s}", logfile)

    p_ens = np.mean(preds_all, axis=0)
    s_ens = rmse(y_val, p_ens)
    log_line(f"  3-seed avg val RMSE = {s_ens:.6f}", logfile)
    if s_ens < best_rmse:
        best_rmse, best_pred = s_ens, p_ens
        best_params['seeds'] = [42, 1024, 2026]
        best_params['best_epoch'] = int(round(np.mean(best_eps)))
    else:
        best_params['seeds'] = [42]

    save_preds('svdpp', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_params})
    log_line(f"DONE svdpp_v2 in {time.time()-t0:.1f}s | best val RMSE = {best_rmse:.6f}", logfile)
