"""Independently audit split separation, reported scores and submission alignment."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data, make_validation_split, make_time_validation_split
from src.metrics import rmse
from scripts.run_team_pipeline import MODEL_CONFIG, fit_weights


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = ROOT / "data" if (ROOT / "data" / "train.csv").exists() else ROOT.parent / "group_task1_rating_course"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    data = load_data(args.data_dir); out = args.output_dir
    details = []
    for prefix, (fi, vi) in [("validation", make_validation_split(data.train)),
                              ("time_validation", make_time_validation_split(data.train))]:
        fit, val = data.train.iloc[fi], data.train.iloc[vi]
        core_ids = pd.read_csv(out / (prefix + "_calibration_fit_ids.csv")).id.tolist()
        cal_ids = pd.read_csv(out / (prefix + "_calibration_ids.csv")).id.tolist()
        core, cal, valid = set(core_ids), set(cal_ids), set(val.id)
        require(not (core & cal or core & valid or cal & valid), prefix + " split leakage")
        require(core | cal == set(fit.id), prefix + " calibration does not partition outer fit")
        require(len(core_ids) == len(core) and len(cal_ids) == len(cal), "Duplicate calibration IDs")
        rows = pd.read_csv(out / (prefix + "_rmse.csv"))
        predictions = {}
        for row in rows.itertuples(index=False):
            frame = pd.read_csv(out / (prefix + "_" + row.model + "_predictions.csv"))
            require(frame.id.tolist() == val.id.tolist(), prefix + " prediction ID mismatch: " + row.model)
            require(frame.pred_rating.between(1, 5).all(), "Prediction outside rating range")
            actual = rmse(val.rating, frame.pred_rating)
            require(abs(actual - row.rmse) < 1e-10, "Saved score does not match predictions")
            predictions[row.model] = frame.pred_rating.to_numpy()
        weights = pd.read_csv(out / (prefix + "_blend_weights.csv"))
        require(weights.model.tolist() == list(MODEL_CONFIG), "Weight model ordering mismatch")
        require((weights.weight >= 0).all() and abs(weights.weight.sum() - 1) < 1e-10, "Invalid simplex weights")
        cal_frame = pd.read_csv(out / (prefix + "_calibration_predictions.csv"))
        require(cal_frame.id.tolist() == cal_ids, "Calibration prediction ID mismatch")
        ycal = data.train.set_index("id").loc[cal_ids, "rating"].to_numpy(float)
        xcal = cal_frame[list(MODEL_CONFIG)].to_numpy(float)
        np.testing.assert_allclose(fit_weights(xcal, ycal), weights.weight.to_numpy(), atol=1e-7)
        matrix = np.column_stack([predictions[n] for n in MODEL_CONFIG])
        np.testing.assert_allclose(matrix @ weights.weight.to_numpy(), predictions["blend"], atol=1e-12)
        for ablation in pd.read_csv(out / (prefix + "_ablation.csv")).itertuples(index=False):
            remaining = [i for i, n in enumerate(MODEL_CONFIG) if n != ablation.removed_model]
            reduced = fit_weights(xcal[:, remaining], ycal)
            require(abs(rmse(val.rating, matrix[:, remaining] @ reduced) - ablation.rmse) < 1e-9,
                    "Ablation score mismatch")
        group = pd.read_csv(out / (prefix + "_error_by_group.csv"))
        for name in predictions:
            require(int(group.loc[group.model == name, "n"].sum()) == len(val), "Group counts do not cover validation")
        details.append({"split": prefix, "fit_n": len(fit), "calibration_n": len(cal_ids), "validation_n": len(val),
                        "checks": "disjoint splits, weights, prediction IDs/ranges, all RMSE, ablations, group counts"})
    sub = pd.read_csv(out / "submission.csv")
    require(sub.columns.tolist() == ["id", "rating"], "Submission columns invalid")
    require(sub.id.is_unique and sub.id.tolist() == data.sample_submission.id.tolist(), "Submission IDs invalid")
    require(sub.rating.between(1, 5).all(), "Submission predictions invalid")
    names = list(MODEL_CONFIG)
    predictions = []
    for name in names:
        pred = pd.read_csv(out / ("test_" + name + "_predictions.csv"))
        require(pred.id.tolist() == data.test.id.tolist(), "Test base prediction IDs invalid")
        require(pred.pred_rating.between(1, 5).all(), "Test base prediction range invalid")
        predictions.append(pred.pred_rating.to_numpy())
    weights = pd.read_csv(out / "validation_blend_weights.csv").weight.to_numpy()
    expected = pd.DataFrame({"id": data.test.id, "rating": np.column_stack(predictions) @ weights}).set_index("id")
    np.testing.assert_allclose(sub.rating, expected.loc[sub.id, "rating"], atol=5.1e-9, rtol=0)
    report = {"passed": True, "splits": details, "submission_rows": len(sub),
              "submission_checks": "unique/exact template order, finite [1,5], frozen primary weights, 8-decimal serialization"}
    (out / "audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
