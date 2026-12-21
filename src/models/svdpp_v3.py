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
from src.models.svdpp import train_and_predict

if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_svdpp_v3.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== Meta-SVD++ v3: Fast Cosine-Annealed Tuning (2.9s/epoch!) ===", logfile)
    best_rmse, best_cfg = 99.0, None

    configs = [
        {'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_f': 0.055, 'lam_y': 0.055, 'lam_m': 0.07, 'epochs': 16},
        {'k': 64, 'lr': 4e-3, 'lam_b': 0.002, 'lam_f': 0.070, 'lam_y': 0.070, 'lam_m': 0.09, 'epochs': 18},
        {'k': 64, 'lr': 4e-3, 'lam_b': 0.003, 'lam_f': 0.085, 'lam_y': 0.085, 'lam_m': 0.11, 'epochs': 18},
        {'k': 96, 'lr': 3.5e-3, 'lam_b': 0.002, 'lam_f': 0.075, 'lam_y': 0.075, 'lam_m': 0.10, 'epochs': 18},
        {'k': 96, 'lr': 3.5e-3, 'lam_b': 0.002, 'lam_f': 0.095, 'lam_y': 0.095, 'lam_m': 0.12, 'epochs': 20},
    ]

    for cfg in configs:
        log_line(f"Testing {cfg}", logfile)
        p, vr, be = train_and_predict(
            tr, val, users, items, u2idx, i2idx,
            eval_val_df=val, logfile=logfile, seed=42, verbose=False, **cfg
        )
        log_line(f"  => best val RMSE = {vr:.6f} at epoch {be}/{cfg['epochs']}", logfile)
        if vr < best_rmse:
            best_rmse = vr
            best_cfg = dict(cfg)

    # 5-seed average on the winning config!
    seeds5 = [42, 101, 202, 1024, 2026]
    log_line(f"Running 5-seed ensemble on best config: {best_cfg}", logfile)
    preds_all = []
    best_eps = []
    for sd in seeds5:
        p_s, vr_s, be_s = train_and_predict(
            tr, val, users, items, u2idx, i2idx,
            eval_val_df=val, logfile=logfile, seed=sd, verbose=False, **best_cfg
        )
        preds_all.append(p_s)
        best_eps.append(be_s)
        log_line(f"  seed={sd} val RMSE = {vr_s:.6f} at epoch {be_s}", logfile)

    p_ens = np.mean(preds_all, axis=0)
    s_ens = rmse(y_val, p_ens)
    log_line(f"  5-seed avg val RMSE = {s_ens:.6f}", logfile)

    if s_ens < 0.846331:
        save_preds('svdpp', val_pred=p_ens, meta={
            'val_rmse': s_ens,
            'params': dict(best_cfg, seeds=seeds5, best_epoch=int(round(np.mean(best_eps))))
        })
        log_line(f"UPDATED svdpp -> {s_ens:.6f} (beat v2 0.846331)", logfile)
    else:
        log_line(f"KEPT svdpp v2 (0.846331 <= v3 {s_ens:.6f})", logfile)
    log_line(f"DONE svdpp_v3 in {time.time()-t0:.1f}s", logfile)
