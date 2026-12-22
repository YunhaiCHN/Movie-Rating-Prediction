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
from src.models.bellkor import train_and_predict

if __name__ == '__main__':
    logfile = f'{LOG_DIR}/model_bellkor_v2.log'
    t0 = time.time()
    train, test, users, items, _ = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    tr, val = make_temporal_split(train, val_frac=0.2, seed=42)
    tr = add_indices(tr, u2idx, i2idx)
    val = add_indices(val, u2idx, i2idx)
    y_val = val['rating'].values

    log_line("=== BellKor v2: Exact Sweet-Spot Regularization (bracketed [1.5e-6, 5e-5]!) ===", logfile)
    configs = [
        {'lr': 5e-3, 'lam_wc': 5e-6,  'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 12},
        {'lr': 5e-3, 'lam_wc': 1.0e-5,'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 12},
        {'lr': 5e-3, 'lam_wc': 2.0e-5,'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 12},
        {'lr': 5e-3, 'lam_wc': 4.0e-6,'norm_power': 0.5, 'user_batch_size': 128, 'epochs': 12},
    ]
    best_rmse, best_pred, best_cfg = 99.0, None, None
    for cfg in configs:
        log_line(f"Testing {cfg}", logfile)
        p, vr, be = train_and_predict(tr, val, users, items, u2idx, i2idx,
                                      eval_val_df=val, logfile=logfile, verbose=True, seed=42, **cfg)
        log_line(f"  => best val RMSE = {vr:.6f} at epoch {be}/{cfg['epochs']}", logfile)
        if vr < best_rmse:
            best_rmse, best_pred, best_cfg = vr, p, dict(cfg, best_epoch=be)

    if best_rmse < 0.866934:
        save_preds('bellkor', val_pred=best_pred, meta={'val_rmse': best_rmse, 'params': best_cfg})
        log_line(f"UPDATED bellkor -> {best_rmse:.6f} (beat v1 0.866934)", logfile)
    log_line(f"DONE bellkor_v2 in {time.time()-t0:.1f}s | best={best_rmse:.6f}", logfile)
