"""Reproducible course pipeline: multi-split evaluation, stacking, ablation, and submission."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    aligned_submission,
    load_data,
    make_time_validation_split,
    make_user_temporal_split,
    make_validation_split,
)
from src.metrics import error_summary, rmse
from src.models.als_mf import WRALSModel
from src.models.attribute_ridge import AttributeRidgeModel
from src.models.bias import BiasModel
from src.models.ease import EASEModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel
from src.models.temporal_bias import TemporalBiasModel
from src.models.user_knn import UserKNNModel
from src.stacking import (
    ContextStats,
    fit_gbdt_stacker,
    fit_ridge_stacker,
    fit_simplex_weights,
)

# Re-export for backward compatibility with tests/scripts.
fit_weights = fit_simplex_weights

MODEL_CONFIG = {
    "bias": {"reg_user": 5, "reg_item": 5, "epochs": 12},
    "temporal_bias": {
        "reg_user": 5,
        "reg_item": 5,
        "epochs": 12,
        "reg_session": 15,
        "decay_half_life": 30,
        "ewm_half_life": 12,
        "session_weight": 0.7,
        "ewm_weight": 0.3,
        "reg_drift": 20,
    },
    "item_knn": {
        "k": 100,
        "shrink": 50,
        "beta": 0.15,
        "positive_only": True,
        "reg_user": 5,
        "reg_item": 5,
        "epochs": 12,
    },
    "user_knn": {
        "k": 150,
        "shrink": 30,
        "beta": 0.25,
        "positive_only": True,
        "reg_user": 5,
        "reg_item": 5,
        "epochs": 12,
    },
    "ease": {
        "l2_reg": 6000,
        "norm_alpha": 0.5,
        "gain": "auto",
        "reg_user": 5,
        "reg_item": 5,
        "epochs": 12,
        "random_state": 42,
    },
    "matrix_factorization": {"factors": 48, "n_iter": 5, "gain": 1.0, "random_state": 42},
    "wr_als": {"factors": 48, "reg": 0.088, "reg_bias": 5.0, "epochs": 12, "random_state": 42},
    "attribute_ridge": {"alpha": 30, "include_ids": True, "include_interactions": True},
    "content_ridge": {"alpha": 50, "include_ids": False, "include_interactions": True},
}

FACTORIES = {
    "bias": BiasModel,
    "temporal_bias": TemporalBiasModel,
    "item_knn": ItemKNNModel,
    "user_knn": UserKNNModel,
    "ease": EASEModel,
    "matrix_factorization": MatrixFactorizationModel,
    "wr_als": WRALSModel,
    "attribute_ridge": AttributeRidgeModel,
    "content_ridge": AttributeRidgeModel,
}

QUERY_COLUMNS = ["id", "user_id", "item_id", "day"]
ENSEMBLE_CANDIDATES = ("equal_average", "blend", "ridge_stack", "gbdt_stack")


def checked_predict(model, query: pd.DataFrame, data):
    values = np.asarray(model.predict(query[QUERY_COLUMNS], data.users, data.items), dtype=float)
    if values.shape != (len(query),) or not np.isfinite(values).all():
        raise ValueError("Model predictions must be finite and match query row order/length")
    return np.clip(values, 1, 5)


def fit_predict_all(fit: pd.DataFrame, queries: dict[str, pd.DataFrame], data, phase: str, timings: list[dict]):
    result = {key: {} for key in queries}
    knn_mass = {key: None for key in queries}
    for name in MODEL_CONFIG:
        logging.info("%s | %s | training rows=%d", phase, name, len(fit))
        start = time.perf_counter()
        model = FACTORIES[name](**MODEL_CONFIG[name]).fit(fit, data.users, data.items)
        for key, query in queries.items():
            if name == "item_knn" and hasattr(model, "predict_with_confidence"):
                raw, mass = model.predict_with_confidence(query[QUERY_COLUMNS], data.users, data.items)
                if raw.shape != (len(query),) or not np.isfinite(raw).all():
                    raise ValueError("ItemKNN predictions must be finite and aligned")
                result[key][name] = np.clip(raw, 1, 5)
                knn_mass[key] = mass
            else:
                result[key][name] = checked_predict(model, query, data)
        elapsed = time.perf_counter() - start
        extra = ""
        if name == "ease":
            extra = f" | gain={model.fitted_gain:.3f}"
        logging.info("%s | %s | done in %.2fs%s", phase, name, elapsed, extra)
        timings.append({"phase": phase, "model": name, "seconds": elapsed})
        del model
        gc.collect()
    return result, knn_mass


def _make_inner_calibration(fit: pd.DataFrame, prefix: str, seed: int = 2026):
    if prefix == "user_temporal":
        return make_user_temporal_split(fit, validation_fraction=0.15, random_state=seed)
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(fit)), test_size=0.12, random_state=seed, stratify=fit["rating"])


def _temporal_group_summary(fit: pd.DataFrame, val: pd.DataFrame, predictions: dict[str, np.ndarray]):
    u_dmax = fit.groupby("user_id")["day"].max()
    same_mask = (val["day"] == val["user_id"].map(u_dmax)).to_numpy()
    rows = []
    for name, pred in predictions.items():
        for label, mask in [("same_day", same_mask), ("later_day", ~same_mask)]:
            if mask.any():
                rows.append({
                    "model": name,
                    "session_group": label,
                    "n": int(mask.sum()),
                    "rmse": rmse(val.loc[mask, "rating"], pred[mask]),
                })
    return rows


def evaluate_split(fit: pd.DataFrame, val: pd.DataFrame, data, outdir: Path, prefix: str, timings: list[dict]):
    names = list(MODEL_CONFIG)
    inner_fit, inner_cal = _make_inner_calibration(fit, prefix, seed=2026)
    core = fit.iloc[inner_fit].reset_index(drop=True)
    cal = fit.iloc[inner_cal].reset_index(drop=True)

    pd.DataFrame({"id": core["id"]}).to_csv(outdir / f"{prefix}_calibration_fit_ids.csv", index=False)
    pd.DataFrame({"id": cal["id"]}).to_csv(outdir / f"{prefix}_calibration_ids.csv", index=False)

    # 1. Calibration predictions on inner_cal
    cal_preds_all, cal_mass_all = fit_predict_all(core, {"cal": cal}, data, f"{prefix}_calibration", timings)
    cal_preds = cal_preds_all["cal"]
    cal_mass = cal_mass_all["cal"]
    xcal = np.column_stack([cal_preds[n] for n in names])
    ycal = cal["rating"].to_numpy(dtype=np.float64)
    pd.DataFrame({"id": cal["id"], **cal_preds}).to_csv(outdir / f"{prefix}_calibration_predictions.csv", index=False)

    # Fit ensemble meta-learners strictly on inner_cal
    weights = fit_simplex_weights(xcal, ycal)
    ridge_meta = fit_ridge_stacker(xcal, ycal, alpha=100.0)
    cal_ctx = ContextStats().fit(core, data.items)
    cal_feats = cal_ctx.build_features(cal, xcal, names, cal_mass)
    cal_blend = xcal @ weights
    t_gbdt = time.perf_counter()
    gbdt_meta = fit_gbdt_stacker(cal_feats, ycal - cal_blend, random_state=42)
    timings.append({"phase": f"{prefix}_meta", "model": "gbdt_stack", "seconds": time.perf_counter() - t_gbdt})
    logging.info("%s | gbdt_stack | n_iter=%d | best_val=%.6f", prefix, gbdt_meta.n_iter_, float(np.sqrt(-gbdt_meta.validation_score_[-1])))

    # 2. Refit all base learners on the entire outer training partition for fair comparison
    val_preds_all, val_mass_all = fit_predict_all(fit, {"val": val}, data, f"{prefix}_evaluation", timings)
    predictions = val_preds_all["val"]
    val_mass = val_mass_all["val"]
    matrix = np.column_stack([predictions[n] for n in names])

    predictions["equal_average"] = np.clip(matrix.mean(axis=1), 1, 5)
    predictions["blend"] = np.clip(matrix @ weights, 1, 5)
    predictions["ridge_stack"] = np.clip(ridge_meta.predict(matrix), 1, 5)

    val_ctx = ContextStats().fit(fit, data.items)
    val_feats = val_ctx.build_features(val, matrix, names, val_mass)
    predictions["gbdt_stack"] = np.clip(predictions["blend"] + gbdt_meta.predict(val_feats), 1, 5)

    scores, summaries, day_summaries = [], [], []
    for name, pred in predictions.items():
        score = rmse(val["rating"], pred)
        scores.append({"model": name, "rmse": score, "n": len(val), "n_fit": len(fit)})
        pd.DataFrame({"id": val["id"], "pred_rating": pred}).to_csv(
            outdir / f"{prefix}_{name}_predictions.csv", index=False
        )
        s = error_summary(fit, val, val["rating"], pred, data.users, data.items)
        s.insert(0, "model", name)
        summaries.append(s)
        for label, mask in [("day<=365", val["day"] <= 365), ("day>365", val["day"] > 365)]:
            if mask.any():
                day_summaries.append({
                    "model": name,
                    "day_group": label,
                    "n": int(mask.sum()),
                    "rmse": rmse(val.loc[mask, "rating"], pred[mask.to_numpy()]),
                })
        logging.info("%s | %-22s | RMSE %.6f", prefix, name, score)

    if prefix == "user_temporal":
        sess_rows = _temporal_group_summary(fit, val, predictions)
        pd.DataFrame(sess_rows).to_csv(outdir / f"{prefix}_error_by_session.csv", index=False)

    # 3. Leave-one-learner-out ablation (simplex weights refit strictly on calibration set)
    ablations = []
    full_score = rmse(val["rating"], predictions["blend"])
    for removed in names:
        keep = [i for i, n in enumerate(names) if n != removed]
        reduced_weights = fit_simplex_weights(xcal[:, keep], ycal)
        reduced_pred = np.clip(matrix[:, keep] @ reduced_weights, 1, 5)
        score = rmse(val["rating"], reduced_pred)
        record = {"removed_model": removed, "rmse": score, "delta_vs_full_blend": score - full_score}
        record.update({
            f"weight_{n}": float(reduced_weights[keep.index(i)]) if i in keep else 0.0
            for i, n in enumerate(names)
        })
        ablations.append(record)

    pd.DataFrame(scores).to_csv(outdir / f"{prefix}_rmse.csv", index=False)
    pd.DataFrame(ablations).to_csv(outdir / f"{prefix}_ablation.csv", index=False)
    pd.DataFrame({"model": names, "weight": weights}).to_csv(outdir / f"{prefix}_blend_weights.csv", index=False)
    pd.DataFrame({
        "model": ["intercept"] + names,
        "coef": [float(ridge_meta.intercept_)] + ridge_meta.coef_.tolist(),
    }).to_csv(outdir / f"{prefix}_ridge_coefs.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(outdir / f"{prefix}_error_by_group.csv", index=False)
    pd.DataFrame(day_summaries).to_csv(outdir / f"{prefix}_error_by_day.csv", index=False)

    return {
        "weights": weights,
        "ridge_meta": ridge_meta,
        "gbdt_meta": gbdt_meta,
        "scores": scores,
        "best_ensemble": min(
            [row for row in scores if row["model"] in ENSEMBLE_CANDIDATES],
            key=lambda r: r["rmse"],
        ),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = ROOT / "data" if (ROOT / "data" / "train.csv").exists() else ROOT.parent / "group_task1_rating_course"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--skip-submission", action="store_true")
    parser.add_argument("--skip-time", action="store_true", help="Skip the global day<=365 stress test")
    parser.add_argument("--skip-random", action="store_true", help="Skip the random 80/20 comparison split")
    args = parser.parse_args()

    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(str(outdir / "run.log"), mode="w", encoding="utf-8")],
    )
    started = time.perf_counter()
    data = load_data(args.data_dir)
    logging.info("Loaded train=%d test=%d users=%d items=%d", len(data.train), len(data.test), len(data.users), len(data.items))

    timings: list[dict] = []
    all_summaries: dict[str, dict] = {}
    with threadpool_limits(limits=1):
        # 1. PRIMARY: Per-user chronological last-20% split (mirrors test.csv)
        ut_fit_idx, ut_val_idx = make_user_temporal_split(data.train, validation_fraction=0.2, random_state=42)
        ut_fit = data.train.iloc[ut_fit_idx].reset_index(drop=True)
        ut_val = data.train.iloc[ut_val_idx].reset_index(drop=True)
        pd.DataFrame({"id": ut_fit["id"]}).to_csv(outdir / "shared_user_temporal_fit_ids.csv", index=False)
        pd.DataFrame({"id": ut_val["id"]}).to_csv(outdir / "shared_user_temporal_ids.csv", index=False)
        primary_res = evaluate_split(ut_fit, ut_val, data, outdir, "user_temporal", timings)
        all_summaries["user_temporal"] = primary_res

        # 2. Comparison: Original rating-stratified random 80/20 split (seed=42)
        if not args.skip_random:
            fit_idx, val_idx = make_validation_split(data.train)
            fit = data.train.iloc[fit_idx].reset_index(drop=True)
            val = data.train.iloc[val_idx].reset_index(drop=True)
            if set(fit["id"]) & set(val["id"]):
                raise ValueError("Validation ID leakage")
            pd.DataFrame({"id": fit["id"]}).to_csv(outdir / "shared_validation_fit_ids.csv", index=False)
            pd.DataFrame({"id": val["id"]}).to_csv(outdir / "shared_validation_ids.csv", index=False)
            all_summaries["validation"] = evaluate_split(fit, val, data, outdir, "validation", timings)

        # 3. Global temporal stress test (day<=365 -> day>365)
        if not args.skip_time:
            ti, tv = make_time_validation_split(data.train)
            tf = data.train.iloc[ti].reset_index(drop=True)
            tval = data.train.iloc[tv].reset_index(drop=True)
            pd.DataFrame({"id": tval["id"]}).to_csv(outdir / "shared_time_validation_ids.csv", index=False)
            all_summaries["time_validation"] = evaluate_split(tf, tval, data, outdir, "time_validation", timings)

        # 4. Full refit & test submission using the best primary (user_temporal) ensemble strategy
        selected_ensemble = primary_res["best_ensemble"]["model"]
        logging.info("Selected submission ensemble based on user_temporal: %s (RMSE %.6f)",
                     selected_ensemble, primary_res["best_ensemble"]["rmse"])
        if not args.skip_submission:
            test_preds_all, test_mass_all = fit_predict_all(data.train, {"test": data.test}, data, "full_refit", timings)
            test_preds = test_preds_all["test"]
            test_mass = test_mass_all["test"]
            names = list(MODEL_CONFIG)
            for name, pred in test_preds.items():
                pd.DataFrame({"id": data.test["id"], "pred_rating": pred}).to_csv(
                    outdir / f"test_{name}_predictions.csv", index=False
                )
            test_matrix = np.column_stack([test_preds[n] for n in names])
            test_blend = np.clip(test_matrix @ primary_res["weights"], 1, 5)
            test_ridge = np.clip(primary_res["ridge_meta"].predict(test_matrix), 1, 5)
            test_ctx = ContextStats().fit(data.train, data.items)
            test_feats = test_ctx.build_features(data.test, test_matrix, names, test_mass)
            test_gbdt = np.clip(test_blend + primary_res["gbdt_meta"].predict(test_feats), 1, 5)

            pd.DataFrame({"id": data.test["id"], "pred_rating": test_blend}).to_csv(outdir / "test_blend_predictions.csv", index=False)
            pd.DataFrame({"id": data.test["id"], "pred_rating": test_ridge}).to_csv(outdir / "test_ridge_stack_predictions.csv", index=False)
            pd.DataFrame({"id": data.test["id"], "pred_rating": test_gbdt}).to_csv(outdir / "test_gbdt_stack_predictions.csv", index=False)

            chosen_map = {
                "equal_average": np.clip(test_matrix.mean(axis=1), 1, 5),
                "blend": test_blend,
                "ridge_stack": test_ridge,
                "gbdt_stack": test_gbdt,
            }
            submission = aligned_submission(data.sample_submission, data.test, chosen_map[selected_ensemble])
            submission.to_csv(outdir / "submission.csv", index=False, float_format="%.8f")
            logging.info("Submission verified (%s): %d rows, id/rating, finite in [1,5]", selected_ensemble, len(submission))

    pd.DataFrame(timings).to_csv(outdir / "timings.csv", index=False)
    summary = {
        "primary_split": {"type": "user_temporal_last_fraction", "validation_fraction": 0.2, "seed": 42},
        "calibration": {
            "user_temporal": {"type": "user_temporal_last_fraction", "fraction_of_outer_fit": 0.15, "seed": 2026},
            "validation": {"type": "rating_stratified_random", "fraction_of_outer_fit": 0.12, "seed": 2026},
            "time_validation": {"type": "rating_stratified_random", "fraction_of_outer_fit": 0.12, "seed": 2026},
            "refit_on_entire_outer_fit_before_scoring": True,
        },
        "selected_submission_ensemble": selected_ensemble,
        "models": MODEL_CONFIG,
        "user_temporal_scores": primary_res["scores"],
        "user_temporal_blend_weights": dict(zip(MODEL_CONFIG, primary_res["weights"].tolist())),
        "validation_scores": all_summaries["validation"]["scores"] if "validation" in all_summaries else None,
        "blend_weights": dict(zip(MODEL_CONFIG, all_summaries["validation"]["weights"].tolist())) if "validation" in all_summaries else None,
        "time_validation_scores": all_summaries["time_validation"]["scores"] if "time_validation" in all_summaries else None,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "blas_threads": 1,
        },
        "input_sha256": {
            name: sha256(args.data_dir / name)
            for name in ("train.csv", "test.csv", "users.csv", "items.csv", "sample_submission.csv")
        },
        "total_seconds": time.perf_counter() - started,
        "submission_generated": not args.skip_submission,
    }
    (outdir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Finished in %.1f seconds", summary["total_seconds"])


if __name__ == "__main__":
    main()
