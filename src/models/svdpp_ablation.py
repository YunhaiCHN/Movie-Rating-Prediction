import os, sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
import numpy as np
from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    rmse, save_preds, log_line, LOG_DIR
)
from src.models import svdpp as svdpp_v3
from src.models import svdpp_v4 as svdpp_v4

if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_svdpp_ablation.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Meta-SVD++ Clean Ablation (why v4 was 0.853 vs v3 0.848!) ===", logfile)

    # 1. Test LOO only (NO time params, huge lam_t=1e5 freezes alpha_u & b_i_bin at 0!)
    tests = [
        ('v4_LOO_only_lam055',     dict(k=64, lr=4e-3, lam_b=0.002, lam_t=1e5, lam_f=0.055, lam_y=0.055, lam_m=0.07, epochs=16, exclude_self=True)),
        ('v4_NO_LOO_global_only',  dict(k=64, lr=4e-3, lam_b=0.002, lam_t=1e5, lam_f=0.055, lam_y=0.055, lam_m=0.07, epochs=16, exclude_self=False)),
        ('v4_NO_LOO_light_time',   dict(k=64, lr=4e-3, lam_b=0.002, lam_t=5.0, lam_f=0.055, lam_y=0.055, lam_m=0.07, epochs=16, exclude_self=False)),
        ('v3_lam045_ep16',         dict(mode='v3', k=64, lr=4e-3, lam_b=0.002, lam_f=0.045, lam_y=0.045, lam_m=0.06, epochs=16)),
        ('v3_lam035_ep16',         dict(mode='v3', k=64, lr=4e-3, lam_b=0.002, lam_f=0.035, lam_y=0.035, lam_m=0.05, epochs=16)),
        ('v3_lam050_ep20',         dict(mode='v3', k=64, lr=4e-3, lam_b=0.002, lam_f=0.050, lam_y=0.050, lam_m=0.065, epochs=20)),
        ('v3_k96_lam050_ep16',     dict(mode='v3', k=96, lr=3.5e-3, lam_b=0.002, lam_f=0.050, lam_y=0.050, lam_m=0.065, epochs=16)),
        ('v3_k128_lam055_ep16',    dict(mode='v3', k=128, lr=3.0e-3, lam_b=0.002, lam_f=0.055, lam_y=0.055, lam_m=0.07, epochs=16)),
    ]

    best_rmse, best_name, best_cfg = 99.0, None, None
    for name, cfg in tests:
        c = dict(cfg)
        mode = c.pop('mode', 'v4')
        t1 = time.time()
        if mode == 'v3':
            p, vr, be = svdpp_v3.train_and_predict(
                tr, val, users, items, u2idx, i2idx,
                eval_val_df=val, logfile=logfile, seed=42, verbose=False, **c
            )
        else:
            p, vr, be = svdpp_v4.train_and_predict(
                tr, val, users, items, u2idx, i2idx,
                eval_val_df=val, logfile=logfile, seed=42, verbose=False, **c
            )
        log_line(f"  {name:24s} -> val RMSE = {vr:.6f} at ep {be}/{c['epochs']} ({time.time()-t1:.1f}s)", logfile)
        if vr < best_rmse:
            best_rmse, best_name, best_cfg = vr, name, (mode, c)

    # Also test 7-seed average on the winning config!
    mode, c = best_cfg
    seeds = [42, 101, 202, 303, 404, 1024, 2026]
    log_line(f"Running 7-seed ensemble on WINNER {best_name}: mode={mode}, cfg={c}", logfile)
    preds_all, eps = [], []
    for sd in seeds:
        if mode == 'v3':
            ps, vr, be = svdpp_v3.train_and_predict(
                tr, val, users, items, u2idx, i2idx,
                eval_val_df=val, logfile=logfile, seed=sd, verbose=False, **c
            )
        else:
            ps, vr, be = svdpp_v4.train_and_predict(
                tr, val, users, items, u2idx, i2idx,
                eval_val_df=val, logfile=logfile, seed=sd, verbose=False, **c
            )
        preds_all.append(ps)
        eps.append(be)
        log_line(f"  seed={sd:4d} val RMSE = {vr:.6f} at ep {be}", logfile)

    p_ens = np.mean(preds_all, axis=0)
    s_ens = rmse(y_val, p_ens)
    log_line(f"  7-seed avg val RMSE = {s_ens:.6f} (vs old v3 5-seed 0.845979)", logfile)
    if s_ens < 0.845979:
        save_preds('svdpp', val_pred=p_ens, meta={
            'val_rmse': s_ens,
            'params': dict(c, mode=mode, seeds=seeds, best_epoch=int(round(np.mean(eps))))
        })
        log_line(f"UPDATED svdpp -> {s_ens:.6f}", logfile)
    log_line(f"DONE svdpp_ablation in {time.time()-t0:.1f}s", logfile)
