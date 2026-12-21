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


class TimeMetaSVDPP(nn.Module):
    """
    Upgraded Single Deep/Neural Base Learner: Leave-One-Out Time-Aware Meta-SVD++
    Fixes TWO major flaws of v3:
      1. EXACT Leave-One-Out implicit feedback during training:
             imp_{u \\ {i}} = (sum_{j in N(u)} y_j - y_i) / sqrt(max(|N(u)| - 1, 1))
         Completely eliminates train/test self-inclusion leakage with O(1) cost!
      2. Lightweight Koren (2009) TimeSVD++ drift terms:
             b_u(t) = b_u + alpha_u * dev_u(t) + g_drift * dev_u(t)
             b_i(t) = b_i + b_{i, time_bin(t)}
         where dev_u(t) = sign(d - d_u_mean) * |d - d_u_mean|^0.4 captures
         the exact within-user early-to-late rating drift discovered in EDA!
    """
    def __init__(self, n_users, n_items, n_genders, n_ages, n_occs, n_genres,
                 item_genres_mat, item_year_norm, n_time_bins=5,
                 k=64, mu_init=3.62, mlp_hidden=48, dropout=0.3):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(mu_init)))
        self.global_drift = nn.Parameter(torch.tensor(0.0))

        self.b_u = nn.Embedding(n_users, 1)
        self.alpha_u = nn.Embedding(n_users, 1)  # user temporal drift slope
        self.b_i = nn.Embedding(n_items, 1)
        self.b_i_bin = nn.Embedding(n_items * n_time_bins, 1)  # item era drift
        self.n_time_bins = n_time_bins

        self.p_u = nn.Embedding(n_users, k)
        self.q_i = nn.Embedding(n_items, k)
        # Separate lookup + sum bag share the EXACT same weight matrix y_j!
        self.y_j_weight = nn.Parameter(torch.empty(n_items, k))
        nn.init.normal_(self.y_j_weight, 0.0, 0.015)

        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.alpha_u.weight)
        nn.init.zeros_(self.b_i.weight)
        nn.init.zeros_(self.b_i_bin.weight)
        nn.init.normal_(self.p_u.weight, 0.0, 0.02)
        nn.init.normal_(self.q_i.weight, 0.0, 0.02)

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

    def forward_user_batch(self, u_ids, u_hist_items, u_hist_offsets, u_hist_counts,
                           u_idx_local, i_idx, dev_u, t_bin,
                           g_u, a_u, o_u, luc_u, lic_i,
                           exclude_self=False, return_reg_terms=False):
        # Raw SUM of y_j for each user in batch (no weight yet so we can subtract y_i exactly!)
        y_sum_batch = nn.functional.embedding_bag(
            u_hist_items, self.y_j_weight, offsets=u_hist_offsets, mode='sum'
        )
        y_sum = y_sum_batch[u_idx_local]
        cnt = u_hist_counts[u_idx_local].unsqueeze(-1)

        if exclude_self:
            # EXACT Leave-One-Out SVD++: subtract target item's own y_i!
            y_self = nn.functional.embedding(i_idx, self.y_j_weight)
            imp_u = (y_sum - y_self) / torch.sqrt(torch.clamp(cnt - 1.0, min=1.0))
        else:
            imp_u = y_sum / torch.sqrt(torch.clamp(cnt, min=1.0))

        if self.training:
            imp_u = self.imp_drop(imp_u)

        um_u = torch.cat([self.e_gender(g_u), self.e_age(a_u), self.e_occ(o_u)], dim=-1)
        pu_batch = self.p_u(u_ids)
        u_meta_p = self.umeta_proj(um_u)
        bu_batch = self.b_u(u_ids).squeeze(-1)
        au_batch = self.alpha_u(u_ids).squeeze(-1)

        pu = pu_batch[u_idx_local]
        ump = u_meta_p[u_idx_local]
        bu = bu_batch[u_idx_local]
        au = au_batch[u_idx_local]
        um = um_u[u_idx_local]

        u_vec = pu + imp_u + ump

        bi = self.b_i(i_idx).squeeze(-1)
        bi_t = self.b_i_bin(i_idx * self.n_time_bins + t_bin).squeeze(-1)
        qi = self.q_i(i_idx)
        im = torch.cat([self.item_genres[i_idx], self.item_year[i_idx]], dim=-1)
        imp = self.genre_proj(im)
        i_vec = qi + imp
        dot = (u_vec * i_vec).sum(dim=-1)

        ctx = torch.cat([um, im, luc_u[u_idx_local].unsqueeze(-1), lic_i.unsqueeze(-1)], dim=-1)
        mlp_out = self.mlp(ctx).squeeze(-1)

        time_term = (au + self.global_drift) * dev_u + bi_t
        pred = self.mu + bu + bi + time_term + dot + mlp_out

        if not return_reg_terms:
            return pred

        reg_b = (bu.pow(2) + bi.pow(2)).mean()
        reg_t = (au.pow(2) + bi_t.pow(2)).mean()
        reg_f = (pu.pow(2).sum(dim=-1) + qi.pow(2).sum(dim=-1)).mean()
        reg_y = imp_u.pow(2).sum(dim=-1).mean()
        reg_m = (ump.pow(2).sum(dim=-1) + imp.pow(2).sum(dim=-1)).mean()
        return pred, reg_b, reg_t, reg_f, reg_y, reg_m


def _make_day_stats(tr_df, n_users, day_edges=(0, 80, 140, 200, 240)):
    u = tr_df['u'].values
    d = tr_df['day'].values.astype(np.float64)
    u_sum = np.bincount(u, weights=d, minlength=n_users)
    u_cnt = np.bincount(u, minlength=n_users).astype(np.float64)
    global_mean_d = float(np.mean(d))
    u_mean_d = np.where(u_cnt > 0, u_sum / np.maximum(u_cnt, 1.0), global_mean_d)
    # Time bin edges (5 bins covering day 0..1040)
    return u_mean_d, np.asarray(day_edges, dtype=np.float64)


def _compute_dev_and_bin(df, u_mean_d, day_edges, beta=0.4):
    u = df['u'].values
    d = df['day'].values.astype(np.float64)
    diff = d - u_mean_d[u]
    # Clip extreme span to avoid exploding extrapolation on 2-year gaps
    diff = np.clip(diff, -400.0, 400.0)
    dev = (np.sign(diff) * np.power(np.abs(diff), beta)).astype(np.float32)
    t_bin = np.clip(np.digitize(d, day_edges) - 1, 0, len(day_edges) - 1).astype(np.int64)
    return dev, t_bin


def _make_user_index(u_tr, i_tr, r_tr, dev_tr, tb_tr, n_users):
    order = np.argsort(u_tr, kind='mergesort')
    u_s = u_tr[order]
    i_s = i_tr[order].astype(np.int64)
    r_s = r_tr[order].astype(np.float32)
    d_s = dev_tr[order].astype(np.float32)
    tb_s = tb_tr[order].astype(np.int64)
    counts = np.bincount(u_s, minlength=n_users)
    ptrs = np.zeros(n_users + 1, dtype=np.int64)
    ptrs[1:] = np.cumsum(counts)
    return i_s, r_s, d_s, tb_s, ptrs, counts.astype(np.float32)


def _build_target_dict(df, dev_arr, tb_arr, n_users):
    u = df['u'].values
    i = df['i'].values.astype(np.int64)
    has_r = 'rating' in df.columns
    r = df['rating'].values.astype(np.float32) if has_r else None
    order = np.argsort(u, kind='mergesort')
    u_s, i_s, d_s, tb_s = u[order], i[order], dev_arr[order], tb_arr[order]
    r_s = r[order] if has_r else None
    counts = np.bincount(u_s, minlength=n_users)
    ptrs = np.zeros(n_users + 1, dtype=np.int64)
    ptrs[1:] = np.cumsum(counts)
    out = {
        'i': [i_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
        'dev': [d_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
        'tb': [tb_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
        'orig_order': [order[ptrs[k]:ptrs[k + 1]] for k in range(n_users)],
    }
    if has_r:
        out['r'] = [r_s[ptrs[k]:ptrs[k + 1]] for k in range(n_users)]
    return out


def _pack_users(user_ids, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                target_dict=None, include_y=True):
    hist_items_list = []
    hist_offsets = np.zeros(len(user_ids), dtype=np.int64)
    hist_counts = np.zeros(len(user_ids), dtype=np.float32)
    tgt_u_local_list, tgt_i_list, tgt_d_list, tgt_tb_list, tgt_r_list = [], [], [], [], []

    h_pos = 0
    for loc, uid in enumerate(user_ids):
        s, e = ptrs[uid], ptrs[uid + 1]
        n = e - s
        hist_offsets[loc] = h_pos
        hist_counts[loc] = float(n)
        if n > 0:
            hist_items_list.append(i_s[s:e])
            h_pos += n
        if target_dict is None:
            if n > 0:
                tgt_u_local_list.append(np.full(n, loc, dtype=np.int64))
                tgt_i_list.append(i_s[s:e])
                tgt_d_list.append(d_s[s:e])
                tgt_tb_list.append(tb_s[s:e])
                if include_y:
                    tgt_r_list.append(r_s[s:e])
        else:
            ti = target_dict['i'][uid]
            if len(ti) > 0:
                tgt_u_local_list.append(np.full(len(ti), loc, dtype=np.int64))
                tgt_i_list.append(ti)
                tgt_d_list.append(target_dict['dev'][uid])
                tgt_tb_list.append(target_dict['tb'][uid])
                if include_y and 'r' in target_dict:
                    tgt_r_list.append(target_dict['r'][uid])

    u_ids_t = torch.tensor(user_ids, dtype=torch.long)
    hi_t = torch.tensor(np.concatenate(hist_items_list), dtype=torch.long)
    ho_t = torch.tensor(hist_offsets, dtype=torch.long)
    hc_t = torch.tensor(hist_counts, dtype=torch.float32)
    tu_t = torch.tensor(np.concatenate(tgt_u_local_list), dtype=torch.long)
    ti_arr = np.concatenate(tgt_i_list)
    ti_t = torch.tensor(ti_arr, dtype=torch.long)
    td_t = torch.tensor(np.concatenate(tgt_d_list), dtype=torch.float32)
    ttb_t = torch.tensor(np.concatenate(tgt_tb_list), dtype=torch.long)
    g_t = torch.tensor(u_g[user_ids], dtype=torch.long)
    a_t = torch.tensor(u_a[user_ids], dtype=torch.long)
    o_t = torch.tensor(u_o[user_ids], dtype=torch.long)
    luc_t = torch.tensor(u_luc[user_ids], dtype=torch.float32)
    lic_t = torch.tensor(i_lic[ti_arr], dtype=torch.float32)
    tr_t = torch.tensor(np.concatenate(tgt_r_list), dtype=torch.float32) if include_y else None
    return (u_ids_t, hi_t, ho_t, hc_t, tu_t, ti_t, td_t, ttb_t, g_t, a_t, o_t, luc_t, lic_t), tr_t


def _predict_df(model, user_ids, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, target_dict, n_rows):
    model.eval()
    preds = np.zeros(n_rows, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(user_ids), 512):
            ub = [u for u in user_ids[s:s + 512] if len(target_dict['i'][u]) > 0]
            if not ub:
                continue
            args, _ = _pack_users(ub, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                                  target_dict=target_dict, include_y=False)
            p = model.forward_user_batch(*args, exclude_self=False).numpy()
            orig_idx = np.concatenate([target_dict['orig_order'][u] for u in ub])
            preds[orig_idx] = p
    return clip_preds(preds)


def train_and_predict(tr_df, pred_df, users_df, items_df, u2idx, i2idx,
                      k=64, lr=4e-3, lam_b=0.002, lam_t=0.02, lam_f=0.045, lam_y=0.045, lam_m=0.06,
                      epochs=20, user_batch_size=128, dropout=0.30, exclude_self=True,
                      seed=42, eval_val_df=None, logfile=None, verbose=False):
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

    u_mean_d, day_edges = _make_day_stats(tr_df, n_u)
    dev_tr, tb_tr = _compute_dev_and_bin(tr_df, u_mean_d, day_edges)
    dev_pr, tb_pr = _compute_dev_and_bin(pred_df, u_mean_d, day_edges)

    u_tr, i_tr = tr_df['u'].values, tr_df['i'].values
    r_tr = tr_df['rating'].values.astype(np.float32)
    i_s, r_s, d_s, tb_s, ptrs, u_cnt = _make_user_index(u_tr, i_tr, r_tr, dev_tr, tb_tr, n_u)
    i_cnt = np.bincount(i_tr, minlength=n_i).astype(np.float32)
    u_luc = np.log1p(u_cnt).astype(np.float32)
    i_lic = np.log1p(i_cnt).astype(np.float32)

    active_users = np.where(u_cnt > 0)[0]
    all_users = np.arange(n_u, dtype=np.int64)
    pr_td = _build_target_dict(pred_df, dev_pr, tb_pr, n_u)
    has_val = eval_val_df is not None
    if has_val:
        dev_va, tb_va = _compute_dev_and_bin(eval_val_df, u_mean_d, day_edges)
        val_td = _build_target_dict(eval_val_df, dev_va, tb_va, n_u)
        y_val = eval_val_df['rating'].values

    model = TimeMetaSVDPP(
        n_u, n_i, n_genders=2, n_ages=len(age_map), n_occs=len(occ_map),
        n_genres=genre_mat.shape[1], item_genres_mat=genre_mat,
        item_year_norm=item_year_mat, n_time_bins=len(day_edges),
        k=k, mu_init=float(r_tr.mean()), mlp_hidden=48, dropout=dropout
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.06)

    best_rmse, best_state, best_epoch = 99.0, None, epochs
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(active_users)
        tot_mse, tot_n = 0.0, 0
        for s in range(0, len(perm), user_batch_size):
            ub = perm[s:s + user_batch_size]
            args, yr_t = _pack_users(ub, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic,
                                     target_dict=None, include_y=True)
            optimizer.zero_grad(set_to_none=True)
            pred, rb, rt, rf, ry, rm = model.forward_user_batch(
                *args, exclude_self=exclude_self, return_reg_terms=True
            )
            mse = nn.functional.mse_loss(pred, yr_t)
            loss = mse + lam_b * rb + lam_t * rt + lam_f * rf + lam_y * ry + lam_m * rm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_mse += float(mse.item()) * len(yr_t)
            tot_n += len(yr_t)
        scheduler.step()
        tr_rmse = float(np.sqrt(tot_mse / tot_n))

        if has_val:
            pv = _predict_df(model, all_users, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, val_td, len(eval_val_df))
            val_s = rmse(y_val, pv)
            if verbose:
                log_line(f"  Epoch {ep:02d}/{epochs} | tr_rmse={tr_rmse:.5f} | val_rmse={val_s:.6f} ({time.time()-t_ep:.1f}s)", logfile)
            if val_s < best_rmse:
                best_rmse, best_epoch = val_s, ep
                best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    pr_out = _predict_df(model, all_users, i_s, r_s, d_s, tb_s, ptrs, u_g, u_a, u_o, u_luc, i_lic, pr_td, len(pred_df))
    return pr_out, best_rmse, best_epoch


if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_svdpp_v4.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Meta-SVD++ v4: Leave-One-Out Implicit + TimeSVD++ Drift ===", logfile)

    # First: clean ablation on seed=42 (LOO only vs LOO + Time vs v3 baseline 0.848006)
    configs = [
        {'name': 'v4_lam055_ep18', 'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_t': 0.02, 'lam_f': 0.055, 'lam_y': 0.055, 'lam_m': 0.07, 'epochs': 18, 'exclude_self': True},
        {'name': 'v4_lam045_ep18', 'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_t': 0.02, 'lam_f': 0.045, 'lam_y': 0.045, 'lam_m': 0.06, 'epochs': 18, 'exclude_self': True},
        {'name': 'v4_lam035_ep18', 'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_t': 0.02, 'lam_f': 0.035, 'lam_y': 0.035, 'lam_m': 0.05, 'epochs': 18, 'exclude_self': True},
        {'name': 'v4_lam045_ep22', 'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_t': 0.03, 'lam_f': 0.045, 'lam_y': 0.045, 'lam_m': 0.06, 'epochs': 22, 'exclude_self': True},
        {'name': 'v4_k96_lam050_ep20', 'k': 96, 'lr': 3.5e-3, 'lam_b': 0.002, 'lam_t': 0.03, 'lam_f': 0.050, 'lam_y': 0.050, 'lam_m': 0.07, 'epochs': 20, 'exclude_self': True},
    ]

    best_rmse, best_cfg = 99.0, None
    for cfg in configs:
        name = cfg.pop('name')
        p, vr, be = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                      eval_val_df=val, logfile=logfile, seed=42, verbose=False, **cfg)
        log_line(f"  {name:20s} -> val RMSE = {vr:.6f} at epoch {be}/{cfg['epochs']}", logfile)
        if vr < best_rmse:
            best_rmse = vr
            best_cfg = dict(cfg)

    # Run 7-seed ensemble on best config!
    seeds = [42, 101, 202, 303, 404, 1024, 2026]
    log_line(f"Running 7-seed ensemble on best config: {best_cfg}", logfile)
    preds_all, best_eps = [], []
    for sd in seeds:
        ps, vr, be = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                       eval_val_df=val, logfile=logfile, seed=sd, verbose=False, **best_cfg)
        preds_all.append(ps)
        best_eps.append(be)
        log_line(f"  seed={sd:4d} val RMSE = {vr:.6f} at epoch {be}", logfile)

    p_ens = np.mean(preds_all, axis=0)
    s_ens = rmse(y_val, p_ens)
    log_line(f"  7-seed avg val RMSE = {s_ens:.6f} (vs v3 0.845979)", logfile)

    if s_ens < 0.845979:
        save_preds('svdpp_v4', val_pred=p_ens, meta={
            'val_rmse': s_ens,
            'params': dict(best_cfg, seeds=seeds, best_epoch=int(round(np.mean(best_eps))))
        })
        save_preds('svdpp', val_pred=p_ens, meta={
            'val_rmse': s_ens,
            'params': dict(best_cfg, seeds=seeds, best_epoch=int(round(np.mean(best_eps))))
        })
        log_line(f"UPDATED svdpp -> {s_ens:.6f}", logfile)
    log_line(f"DONE svdpp_v4 in {time.time()-t0:.1f}s", logfile)
