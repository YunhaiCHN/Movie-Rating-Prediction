"""Reproducible course pipeline: independent calibration, evaluation, refit."""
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
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data, make_validation_split, make_time_validation_split, make_validation_queries, aligned_submission
from src.metrics import rmse, error_summary
from src.models.bias import BiasModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel
from src.models.attribute_ridge import AttributeRidgeModel

MODEL_CONFIG = {
    "bias": {"reg_user": 10, "reg_item": 10, "epochs": 10},
    "item_knn": {"k": 40, "shrink": 20},
    "matrix_factorization": {"factors": 48, "n_iter": 5, "gain": 1.0, "random_state": 42},
    "attribute_ridge": {"alpha": 30},
}
FACTORIES = {"bias": BiasModel, "item_knn": ItemKNNModel,
             "matrix_factorization": MatrixFactorizationModel, "attribute_ridge": AttributeRidgeModel}
QUERY_COLUMNS = ["id", "user_id", "item_id", "day"]


def fit_weights(x, y):
    """Constrained least squares on the probability simplex, calibration only."""
    n = x.shape[1]
    result = minimize(
        lambda w: float(np.mean((x @ w - y) ** 2)),
        np.full(n, 1.0 / n),
        jac=lambda w: 2 * x.T @ (x @ w - y) / len(y),
        method="SLSQP", bounds=[(0., 1.)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.,
                      "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError("Blend optimization failed: " + result.message)
    weights = np.maximum(result.x, 0.)
    return weights / weights.sum()


def checked_predict(model, query, data):
    # No label is supplied to predict, including during validation.
    values = np.asarray(model.predict(query[QUERY_COLUMNS], data.users, data.items), dtype=float)
    if values.shape != (len(query),) or not np.isfinite(values).all():
        raise ValueError("Model predictions must be finite and match query row order/length")
    return np.clip(values, 1, 5)


def fit_predict_all(fit, queries, data, phase, timings):
    result = {key: {} for key in queries}
    for name in MODEL_CONFIG:
        logging.info("%s | %s | training rows=%d", phase, name, len(fit))
        start = time.perf_counter()
        model = FACTORIES[name](**MODEL_CONFIG[name]).fit(fit, data.users, data.items)
        for key, query in queries.items():
            result[key][name] = checked_predict(model, query, data)
        timings.append({"phase": phase, "model": name, "seconds": time.perf_counter() - start})
        del model
        gc.collect()
    return result


def evaluate_split(fit, val, data, outdir, prefix, timings):
    names = list(MODEL_CONFIG)
    inner_fit, inner_cal = train_test_split(
        np.arange(len(fit)), test_size=.12, random_state=2026, stratify=fit.rating)
    core = fit.iloc[inner_fit].reset_index(drop=True)
    cal = fit.iloc[inner_cal].reset_index(drop=True)
    pd.DataFrame({"id": core.id}).to_csv(outdir / (prefix + "_calibration_fit_ids.csv"), index=False)
    pd.DataFrame({"id": cal.id}).to_csv(outdir / (prefix + "_calibration_ids.csv"), index=False)
    predictions = fit_predict_all(core, {"cal": cal}, data, prefix + "_calibration", timings)["cal"]
    xcal = np.column_stack([predictions[n] for n in names])
    ycal = cal.rating.to_numpy(float)
    weights = fit_weights(xcal, ycal)
    pd.DataFrame({"id": cal.id, **predictions}).to_csv(outdir / (prefix + "_calibration_predictions.csv"), index=False)
    # All base learners are refit on the entire outer training partition for fair comparison.
    predictions = fit_predict_all(fit, {"val": val}, data, prefix + "_evaluation", timings)["val"]
    matrix = np.column_stack([predictions[n] for n in names])
    predictions["equal_average"] = matrix.mean(axis=1)
    predictions["blend"] = matrix @ weights
    scores, summaries, day_summaries = [], [], []
    for name, pred in predictions.items():
        score = rmse(val.rating, pred)
        scores.append({"model": name, "rmse": score, "n": len(val), "n_fit": len(fit)})
        pd.DataFrame({"id": val.id, "pred_rating": pred}).to_csv(outdir / (prefix + "_" + name + "_predictions.csv"), index=False)
        s = error_summary(fit, val, val.rating, pred, data.users, data.items)
        s.insert(0, "model", name); summaries.append(s)
        for label, mask in [("day<=365", val.day <= 365), ("day>365", val.day > 365)]:
            if mask.any():
                day_summaries.append({"model": name, "day_group": label, "n": int(mask.sum()),
                                      "rmse": rmse(val.loc[mask, "rating"], pred[mask.to_numpy()])})
        logging.info("%s | %s | RMSE %.6f", prefix, name, score)
    ablations = []
    full_score = rmse(val.rating, predictions["blend"])
    for removed in names:
        keep = [i for i, n in enumerate(names) if n != removed]
        # Refit weights for each ablation, never on outer validation labels.
        reduced_weights = fit_weights(xcal[:, keep], ycal)
        reduced_pred = matrix[:, keep] @ reduced_weights
        score = rmse(val.rating, reduced_pred)
        record = {"removed_model": removed, "rmse": score, "delta_vs_full_blend": score - full_score}
        record.update({"weight_" + n: float(reduced_weights[keep.index(i)]) if i in keep else 0.
                       for i, n in enumerate(names)})
        ablations.append(record)
    pd.DataFrame(scores).to_csv(outdir / (prefix + "_rmse.csv"), index=False)
    pd.DataFrame(ablations).to_csv(outdir / (prefix + "_ablation.csv"), index=False)
    pd.DataFrame({"model": names, "weight": weights}).to_csv(outdir / (prefix + "_blend_weights.csv"), index=False)
    pd.concat(summaries, ignore_index=True).to_csv(outdir / (prefix + "_error_by_group.csv"), index=False)
    pd.DataFrame(day_summaries).to_csv(outdir / (prefix + "_error_by_day.csv"), index=False)
    return weights, scores


def sha256(path):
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
    parser.add_argument("--skip-time", action="store_true", help="Skip the separate temporal evaluation")
    args = parser.parse_args()
    outdir = args.output_dir.resolve(); outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(str(outdir / "run.log"), mode="w", encoding="utf-8")])
    started = time.perf_counter()
    data = load_data(args.data_dir)
    logging.info("Loaded train=%d test=%d users=%d items=%d", len(data.train), len(data.test), len(data.users), len(data.items))
    fit_idx, val_idx = make_validation_split(data.train)
    fit, val = data.train.iloc[fit_idx].reset_index(drop=True), data.train.iloc[val_idx].reset_index(drop=True)
    fit_ids, val_ids = set(fit.id), set(val.id)
    if fit_ids & val_ids:
        raise ValueError("Validation ID leakage")
    pd.DataFrame({"id": fit.id}).to_csv(outdir / "shared_validation_fit_ids.csv", index=False)
    pd.DataFrame({"id": val.id}).to_csv(outdir / "shared_validation_ids.csv", index=False)
    timings = []
    with threadpool_limits(limits=1):
        weights, scores = evaluate_split(fit, val, data, outdir, "validation", timings)
        time_scores = None
        if not args.skip_time:
            ti, tv = make_time_validation_split(data.train)
            tf, tval = data.train.iloc[ti].reset_index(drop=True), data.train.iloc[tv].reset_index(drop=True)
            pd.DataFrame({"id": tval.id}).to_csv(outdir / "shared_time_validation_ids.csv", index=False)
            # Time weights are learned only inside day<=365; no late labels enter fitting.
            _, time_scores = evaluate_split(tf, tval, data, outdir, "time_validation", timings)
        if not args.skip_submission:
            predictions = fit_predict_all(data.train, {"test": data.test}, data, "full_refit", timings)["test"]
            for name, pred in predictions.items():
                pd.DataFrame({"id": data.test.id, "pred_rating": pred}).to_csv(outdir / ("test_" + name + "_predictions.csv"), index=False)
            test_blend = np.column_stack([predictions[n] for n in MODEL_CONFIG]) @ weights
            submission = aligned_submission(data.sample_submission, data.test, test_blend)
            submission.to_csv(outdir / "submission.csv", index=False, float_format="%.8f")
            logging.info("Submission verified: %d rows, id/rating, finite in [1,5]", len(submission))
    pd.DataFrame(timings).to_csv(outdir / "timings.csv", index=False)
    summary = {
        "primary_split": {"type": "rating_stratified_random", "validation_fraction": .2, "seed": 42},
        "calibration": {"fraction_of_outer_fit": .12, "seed": 2026, "rating_stratified": True,
                        "refit_on_entire_outer_fit_before_scoring": True},
        "blend_method": "simplex-constrained least squares (SLSQP), clipped base predictions",
        "models": MODEL_CONFIG, "validation_scores": scores,
        "blend_weights": dict(zip(MODEL_CONFIG, weights.tolist())),
        "time_validation_scores": time_scores,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "blas_threads": 1},
        "input_sha256": {name: sha256(args.data_dir / name) for name in
                         ("train.csv", "test.csv", "users.csv", "items.csv", "sample_submission.csv")},
        "total_seconds": time.perf_counter() - started,
        "submission_generated": not args.skip_submission,
    }
    (outdir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Finished in %.1f seconds", summary["total_seconds"])


if __name__ == "__main__":
    main()
