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
from sklearn.ensemble import HistGradientBoostingRegressor

from src.utils import (
    load_raw_data, build_id_maps, make_temporal_split, add_indices,
    rmse, mae, clip_preds, save_preds, load_preds, log_line,
    CACHE_DIR, OUT_DIR, LOG_DIR, PROJECT_DIR
)
from src.models import bias as model_bias
from src.models import slope_one as model_slope_one
from src.models import item_knn as model_item_knn
from src.models import user_knn as model_user_knn
from src.models import ease as model_ease
from src.models import als_mf as model_als_mf
from src.models import gbdt as model_gbdt
from src.models import svdpp as model_svdpp
from scripts.run_ensemble_and_eval import MODEL_ORDER, build_stack_context, load_available_models


def load_meta(code):
    with open(os.path.join(CACHE_DIR, f'{code}_meta.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    logfile = f'{LOG_DIR}/run_full_and_submit.log'
    t_all = time.time()

    train, test, users, items, sub = load_raw_data()
    u2idx, i2idx, _, _ = build_id_maps(users, items)
    train_idx = add_indices(train, u2idx, i2idx)
    test_idx = add_indices(test, u2idx, i2idx)

    # Also keep exact inner temporal split solely to fit the Level-2 Stacker honestly on val!
    tr_in, val_in = make_temporal_split(train, val_frac=0.2, seed=42)
    tr_in = add_indices(tr_in, u2idx, i2idx)
    val_in = add_indices(val_in, u2idx, i2idx)

    with open(os.path.join(OUT_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
        summary = json.load(f)

    log_line("=== RETRAINING ALL 8 BASE MODELS ON FULL train.csv (800,193 rows) ===", logfile)

    # 1. Bias Baseline
    t1 = time.time()
    m = load_meta('bias')['params']
    p_bias, _ = model_bias.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        reg_u=m['reg_u'], reg_i=m['reg_i'], prior_reg=m['prior_reg'], prior_alpha=m['prior_alpha']
    )
    save_preds('bias', test_pred=p_bias)
    log_line(f"  [1/8] bias       done ({time.time()-t1:.1f}s) | mean={p_bias.mean():.4f} std={p_bias.std():.4f}", logfile)

    # 2. Weighted Slope One
    t1 = time.time()
    m = load_meta('slope_one')['params']
    p_s1 = model_slope_one.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        shrink=m['shrink'], weight_power=m['weight_power'], dev_alpha=m['dev_alpha']
    )
    save_preds('slope_one', test_pred=p_s1)
    log_line(f"  [2/8] slope_one  done ({time.time()-t1:.1f}s) | mean={p_s1.mean():.4f} std={p_s1.std():.4f}", logfile)

    # 3. UserKNN
    t1 = time.time()
    m = load_meta('user_knn')['params']
    p_uknn = model_user_knn.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        shrink=m['shrink'], beta=m['beta'], top_k=m['top_k'],
        sim_power=m['sim_power'], alpha=m['alpha'],
        denom_shrink=m['denom_shrink'], only_positive=m['only_positive']
    )
    save_preds('user_knn', test_pred=p_uknn)
    log_line(f"  [3/8] user_knn   done ({time.time()-t1:.1f}s) | mean={p_uknn.mean():.4f} std={p_uknn.std():.4f}", logfile)

    # 4. ItemKNN
    t1 = time.time()
    m = load_meta('item_knn')['params']
    p_iknn = model_item_knn.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        shrink=m['shrink'], beta=m['beta'], top_k=m['top_k'],
        sim_power=m['sim_power'], alpha=m['alpha'],
        denom_shrink=m['denom_shrink'], only_positive=m['only_positive']
    )
    save_preds('item_knn', test_pred=p_iknn)
    log_line(f"  [4/8] item_knn   done ({time.time()-t1:.1f}s) | mean={p_iknn.mean():.4f} std={p_iknn.std():.4f}", logfile)

    # 5. EASE^R (Implicit-augmented)
    t1 = time.time()
    m = load_meta('ease')['params']
    p_ease = model_ease.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        lam=m['lam'], use_implicit=m['use_implicit'],
        imp_weight=m.get('imp_weight', 0.4), alpha=m['alpha'],
        user_pow=m.get('user_pow', 0.0)
    )
    save_preds('ease', test_pred=p_ease)
    log_line(f"  [5/8] ease       done ({time.time()-t1:.1f}s) | mean={p_ease.mean():.4f} std={p_ease.std():.4f}", logfile)

    # 6. WR-ALS (MF, 5-seed average on full train!)
    t1 = time.time()
    m = load_meta('als_mf')['params']
    p_als = model_als_mf.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        rank=m['rank'], reg_f=m['reg_f'], reg_f0=m.get('reg_f0', 0.0),
        reg_u_b=m['reg_u_b'], reg_i_b=m['reg_i_b'],
        prior_reg=m['prior_reg'], n_iter=m['n_iter'],
        seeds=tuple(m.get('seeds', [42, 101, 202, 1024, 2026]))
    )
    save_preds('als_mf', test_pred=p_als)
    log_line(f"  [6/8] als_mf     done ({time.time()-t1:.1f}s) | mean={p_als.mean():.4f} std={p_als.std():.4f}", logfile)

    # 7. GBDT (HistGBM)
    t1 = time.time()
    m = load_meta('gbdt')['params']
    p_gbdt = model_gbdt.train_and_predict(
        train_idx, test_idx, users, items, u2idx, i2idx,
        n_folds=m['n_folds'], max_iter=m['max_iter'], learning_rate=m['learning_rate'],
        max_leaf_nodes=m['max_leaf_nodes'], min_samples_leaf=m['min_samples_leaf'],
        l2_regularization=m['l2_regularization'], seed=42
    )
    save_preds('gbdt', test_pred=p_gbdt)
    log_line(f"  [7/8] gbdt       done ({time.time()-t1:.1f}s) | mean={p_gbdt.mean():.4f} std={p_gbdt.std():.4f}", logfile)

    # 8. Meta-SVD++ (Single Deep/Neural Model, 5-seed average on full train!)
    t1 = time.time()
    m = load_meta('svdpp')['params']
    seeds_svd = m.get('seeds', [42, 101, 202, 1024, 2026])
    p_svd_list = []
    for sd in seeds_svd:
        ps, _, _ = model_svdpp.train_and_predict(
            train_idx, test_idx, users, items, u2idx, i2idx,
            k=m['k'], lr=m['lr'], lam_b=m['lam_b'], lam_f=m['lam_f'],
            lam_y=m['lam_y'], lam_m=m['lam_m'],
            epochs=m['epochs'], seed=sd, eval_val_df=None, verbose=False
        )
        p_svd_list.append(ps)
    p_svd = np.mean(p_svd_list, axis=0)
    save_preds('svdpp', test_pred=p_svd)
    log_line(f"  [8/8] svdpp      done ({time.time()-t1:.1f}s) | mean={p_svd.mean():.4f} std={p_svd.std():.4f}", logfile)

    # === FINAL FUSION (fit strictly on validation OOF predictions!) ===
    log_line("\n=== FITTING VALIDATED FUSION PIPELINE & PREDICTING test.csv ===", logfile)
    names, labels, P_val, _ = load_available_models('val')
    _, _, P_test, _ = load_available_models('test')
    y_val = val_in['rating'].values.astype(np.float64)
    u_groups = val_in['u'].values

    ridge_alpha = float(summary.get('ridge_alpha', 50.0))
    blend_alpha = float(summary.get('best_blend_alpha', 0.0))
    best_fusion_name = summary.get('best_fusion_name', 'Ridge Linear Stack')

    # Fit Ridge on full validation set
    rg_full = Ridge(alpha=ridge_alpha)
    rg_full.fit(P_val, y_val)
    p_test_ridge = clip_preds(rg_full.predict(P_test))

    log_line(f"Full-val Ridge intercept={rg_full.intercept_:+.6f} | weights={dict(zip(names, np.round(rg_full.coef_, 4)))}", logfile)

    if 'Hybrid' in best_fusion_name or 'GBDT Stack' in best_fusion_name:
        X_val_s, _, _, _ = build_stack_context(tr_in, val_in, users, items, u2idx, i2idx, P_val)
        X_test_s, _, _, _ = build_stack_context(train_idx, test_idx, users, items, u2idx, i2idx, P_test)
        if 'bias' in names:
            bi = names.index('bias')
            X_val_s = np.hstack([(P_val - P_val[:, bi:bi + 1]).astype(np.float32), X_val_s])
            X_test_s = np.hstack([(P_test - P_test[:, bi:bi + 1]).astype(np.float32), X_test_s])
        cat_cols = [X_val_s.shape[1] - 3, X_val_s.shape[1] - 2, X_val_s.shape[1] - 1]

        # 5-fold GroupKFold Level-2 GBDT ensemble predicting residual over Ridge
        gkf = GroupKFold(n_splits=5)
        p_test_gbdt_res = np.zeros(len(test_idx), dtype=np.float64)
        for fold, (tr_i, va_i) in enumerate(gkf.split(P_val, y_val, groups=u_groups)):
            rg_f = Ridge(alpha=ridge_alpha).fit(P_val[tr_i], y_val[tr_i])
            res_f = y_val[tr_i] - rg_f.predict(P_val[tr_i])
            gb = HistGradientBoostingRegressor(
                loss='squared_error', learning_rate=0.03, max_iter=400,
                max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=30.0,
                categorical_features=cat_cols, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=20, random_state=42 + fold,
            )
            gb.fit(X_val_s[tr_i], res_f)
            p_test_gbdt_res += gb.predict(X_test_s) / 5.0
        p_test_stack = clip_preds(rg_full.predict(P_test) + p_test_gbdt_res)
        if 'GBDT Stack' in best_fusion_name and 'Hybrid' not in best_fusion_name:
            p_final = p_test_stack
        else:
            p_final = clip_preds((1.0 - blend_alpha) * p_test_ridge + blend_alpha * p_test_stack)
        log_line(f"Applied {best_fusion_name}: p_ridge mean={p_test_ridge.mean():.4f}, p_stack mean={p_test_stack.mean():.4f}, p_final mean={p_final.mean():.4f}", logfile)
    else:
        p_final = p_test_ridge
        log_line(f"Applied Ridge Linear Stack: p_final mean={p_final.mean():.4f}", logfile)

    # Save submission matching sample_submission.csv exactly!
    out_sub = pd.DataFrame({'id': test['id'].values, 'rating': p_final})
    assert len(out_sub) == len(sub), f"Row count mismatch: {len(out_sub)} vs {len(sub)}"
    assert (out_sub['id'].values == sub['id'].values).all(), "ID order mismatch!"
    assert np.isfinite(out_sub['rating'].values).all(), "Non-finite predictions detected!"
    assert out_sub['rating'].min() >= 1.0 and out_sub['rating'].max() <= 5.0, "Out of [1, 5] range!"
    assert out_sub['id'].nunique() == len(sub), "Duplicate IDs!"

    sub_path = os.path.join(OUT_DIR, 'submission.csv')
    out_sub.to_csv(sub_path, index=False, encoding='utf-8')
    log_line(f"\nSAVED & VERIFIED {sub_path}", logfile)
    log_line(f"  rows={len(out_sub)} | min={out_sub['rating'].min():.5f} | mean={out_sub['rating'].mean():.5f} | std={out_sub['rating'].std():.5f} | max={out_sub['rating'].max():.5f}", logfile)
    log_line(f"  clipped_at_1={(out_sub['rating'] == 1.0).sum()} | clipped_at_5={(out_sub['rating'] == 5.0).sum()}", logfile)
    log_line(f"  val_target_mean={y_val.mean():.5f} | full_train_mean={train['rating'].mean():.5f}", logfile)
    log_line(f"TOTAL PIPELINE TIME: {time.time()-t_all:.1f}s", logfile)


if __name__ == '__main__':
    main()
