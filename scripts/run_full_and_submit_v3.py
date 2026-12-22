import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    rmse, mae, clip_preds, save_preds, log_line,
    CACHE_DIR, OUT_DIR, LOG_DIR, PROJECT_DIR
)
from src.models import bellkor as model_bellkor
from src.models import svdpp_v5 as model_svdpp_v5
from scripts.run_ensemble_v3 import MODEL_ORDER_V3, build_stack_context_v3, load_models_v3


def load_meta(code):
    with open(os.path.join(CACHE_DIR, f'{code}_meta.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    logfile = f'{LOG_DIR}/run_full_and_submit_v3.log'
    t_all = time.time()

    train, test, users, items, sub = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    train_idx = add_indices(train, u2idx, i2idx)
    test_idx = add_indices(test, u2idx, i2idx)

    tr_in, val_in = make_temporal_split(train, val_frac=0.2, seed=42)
    tr_in = add_indices(tr_in, u2idx, i2idx)
    val_in = add_indices(val_in, u2idx, i2idx)

    with open(os.path.join(OUT_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        summary = json.load(f)

    log_line("=== v3 FULL-TRAIN UPDATE: Reuse 7 unchanged models + Retrain BellKor & Meta-SVD++ v5 ===", logfile)

    # Verify the 7 unchanged base test caches exist
    for c in ['bias', 'slope_one', 'user_knn', 'item_knn', 'ease', 'als_mf', 'gbdt']:
        p = os.path.join(CACHE_DIR, f'{c}_test.npy')
        assert os.path.exists(p), f"Missing cached full-train predictions: {p}"
        arr = np.load(p)
        log_line(f"  [reused] {c:10s} | mean={arr.mean():.4f} std={arr.std():.4f}", logfile)

    # Retrain [8/9] BellKor (Obs-Linear, 2-seed average on full 800k!)
    t1 = time.time()
    mb = load_meta('bellkor')['params']
    p_bk_list = []
    for sd in (42, 2026):
        pb, _, _ = model_bellkor.train_and_predict(
            train_idx, test_idx, users, items, u2idx, i2idx,
            lr=mb['lr'], lam_wc=mb['lam_wc'], norm_power=mb['norm_power'],
            epochs=mb.get('best_epoch', mb['epochs']),
            user_batch_size=mb.get('user_batch_size', 128),
            seed=sd, eval_val_df=None, verbose=False
        )
        p_bk_list.append(pb)
    p_bk = np.mean(p_bk_list, axis=0)
    save_preds('bellkor', test_pred=p_bk)
    log_line(f"  [8/9] bellkor (2-seed) done ({time.time()-t1:.1f}s) | mean={p_bk.mean():.4f} std={p_bk.std():.4f}", logfile)

    # Retrain [9/9] Meta-SVD++ v5 (LOO + light time + k=192, 7-seed average on full 800k!)
    t1 = time.time()
    ms = load_meta('svdpp')['params']
    seeds_svd = ms.get('seeds', [42, 101, 202, 303, 404, 1024, 2026])
    p_svd_list = []
    for sd in seeds_svd:
        ps, _, _ = model_svdpp_v5.train_and_predict(
            train_idx, test_idx, users, items, u2idx, i2idx,
            k=ms['k'], lr=ms['lr'], lam_b=ms.get('lam_b', 0.002),
            lam_t=ms.get('lam_t', 5.0), lam_f=ms['lam_f'], lam_y=ms['lam_y'], lam_m=ms['lam_m'],
            epochs=ms.get('best_epoch', ms['epochs']),
            exclude_self=ms.get('exclude_self', True),
            use_time_terms=ms.get('use_time_terms', True),
            seed=sd, eval_val_df=None
        )
        p_svd_list.append(ps)
        log_line(f"    svdpp_v5 seed={sd} done", logfile)
    p_svd = np.mean(p_svd_list, axis=0)
    save_preds('svdpp', test_pred=p_svd)
    log_line(f"  [9/9] svdpp_v5 (7-seed) done ({time.time()-t1:.1f}s) | mean={p_svd.mean():.4f} std={p_svd.std():.4f}", logfile)

    # === FIT HYBRID3 STACKER (Ridge + Conf-Aware Dual GBDT + Discrete Expected-Value Clf) ===
    log_line("\n=== FITTING VALIDATED v3 HYBRID3 STACKER & PREDICTING test.csv ===", logfile)
    names, labels, P_val, _ = load_models_v3('val')
    _, _, P_test, _ = load_models_v3('test')
    y_val = val_in['rating'].values.astype(np.float64)
    y_int = val_in['rating'].values.astype(np.int32)
    u_groups = val_in['u'].values

    iknn_conf_val = np.load(os.path.join(CACHE_DIR, 'iknn_conf_val.npy'))
    iknn_conf_test = np.load(os.path.join(CACHE_DIR, 'iknn_conf_test.npy'))

    X_val_s, cat_cols, _, _, _ = build_stack_context_v3(tr_in, val_in, users, items, u2idx, i2idx, P_val, names, iknn_conf_val)
    X_test_s, _, _, _, _ = build_stack_context_v3(train_idx, test_idx, users, items, u2idx, i2idx, P_test, names, iknn_conf_test)

    ridge_alpha = float(summary.get('ridge_alpha', 0.1))
    w3 = np.asarray(summary.get('hybrid3_weights', [0.2, 0.57, 0.23]), dtype=np.float64)

    rg_full = Ridge(alpha=ridge_alpha).fit(P_val, y_val)
    p_test_ridge = clip_preds(rg_full.predict(P_test))
    log_line(f"Full-val Ridge intercept={rg_full.intercept_:+.6f} | weights={dict(zip(names, np.round(rg_full.coef_, 4)))}", logfile)

    gkf = GroupKFold(n_splits=5)
    p_test_gbdt_res = np.zeros(len(test_idx), dtype=np.float64)
    p_test_ord = np.zeros(len(test_idx), dtype=np.float64)
    classes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    for fold, (tr_i, va_i) in enumerate(gkf.split(P_val, y_val, groups=u_groups)):
        rg_f = Ridge(alpha=ridge_alpha).fit(P_val[tr_i], y_val[tr_i])
        res_f = y_val[tr_i] - rg_f.predict(P_val[tr_i])

        gb1 = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=0.025, max_iter=500,
            max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=30.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25, random_state=42 + fold,
        ).fit(X_val_s[tr_i], res_f)
        gb2 = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=0.025, max_iter=500,
            max_leaf_nodes=63, min_samples_leaf=300, l2_regularization=50.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25, random_state=1042 + fold,
        ).fit(X_val_s[tr_i], res_f)
        p_test_gbdt_res += 0.5 * (gb1.predict(X_test_s) + gb2.predict(X_test_s)) / 5.0

        clf = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=250, l2_regularization=30.0,
            categorical_features=cat_cols, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=2026 + fold,
        ).fit(X_val_s[tr_i], y_int[tr_i])
        p_test_ord += (clf.predict_proba(X_test_s) @ classes) / 5.0

    p_test_gbdt = clip_preds(rg_full.predict(P_test) + p_test_gbdt_res)
    p_test_ord = clip_preds(p_test_ord)
    p_final = clip_preds(w3[0] * p_test_ridge + w3[1] * p_test_gbdt + w3[2] * p_test_ord)

    log_line(f"Applied Hybrid3 ({w3[0]:.3f}/{w3[1]:.3f}/{w3[2]:.3f}):", logfile)
    log_line(f"  p_ridge mean={p_test_ridge.mean():.4f} std={p_test_ridge.std():.4f}", logfile)
    log_line(f"  p_gbdt  mean={p_test_gbdt.mean():.4f} std={p_test_gbdt.std():.4f}", logfile)
    log_line(f"  p_ord   mean={p_test_ord.mean():.4f} std={p_test_ord.std():.4f}", logfile)
    log_line(f"  p_final mean={p_final.mean():.4f} std={p_final.std():.4f}", logfile)

    out_sub = pd.DataFrame({'id': test['id'].values, 'rating': p_final})
    assert len(out_sub) == len(sub)
    assert (out_sub['id'].values == sub['id'].values).all()
    assert np.isfinite(out_sub['rating'].values).all()
    assert out_sub['rating'].min() >= 1.0 and out_sub['rating'].max() <= 5.0

    sub_path = os.path.join(OUT_DIR, 'submission.csv')
    out_sub.to_csv(sub_path, index=False, encoding='utf-8')
    log_line(f"\nSAVED & VERIFIED {sub_path}", logfile)
    log_line(f"  rows={len(out_sub)} | min={out_sub['rating'].min():.5f} | mean={out_sub['rating'].mean():.5f} | std={out_sub['rating'].std():.5f} | max={out_sub['rating'].max():.5f}", logfile)
    log_line(f"  clipped_at_1={(out_sub['rating'] == 1.0).sum()} | clipped_at_5={(out_sub['rating'] == 5.0).sum()}", logfile)
    log_line(f"TOTAL TIME: {time.time()-t_all:.1f}s", logfile)


if __name__ == '__main__':
    main()
