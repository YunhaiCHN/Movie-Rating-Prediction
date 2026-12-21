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

from scripts.run_team_pipeline import MODEL_CONFIG, fit_weights
from src.data import load_data, make_time_validation_split, make_user_temporal_split, make_validation_split
from src.metrics import rmse


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = ROOT / "data" if (ROOT / "data" / "train.csv").exists() else ROOT.parent / "group_task1_rating_course"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    data = load_data(args.data_dir)
    out = args.output_dir

    split_defs = [
        ("user_temporal", make_user_temporal_split(data.train, validation_fraction=0.2, random_state=42)),
        ("validation", make_validation_split(data.train)),
        ("time_validation", make_time_validation_split(data.train)),
    ]
    details = []
    for prefix, (fi, vi) in split_defs:
        if not (out / f"{prefix}_rmse.csv").is_file():
            continue
        fit, val = data.train.iloc[fi], data.train.iloc[vi]
        core_ids = pd.read_csv(out / f"{prefix}_calibration_fit_ids.csv")["id"].tolist()
        cal_ids = pd.read_csv(out / f"{prefix}_calibration_ids.csv")["id"].tolist()
        core, cal, valid = set(core_ids), set(cal_ids), set(val["id"])
        require(not (core & cal or core & valid or cal & valid), f"{prefix} split leakage")
        require(core | cal == set(fit["id"]), f"{prefix} calibration does not partition outer fit")
        require(len(core_ids) == len(core) and len(cal_ids) == len(cal), "Duplicate calibration IDs")

        rows = pd.read_csv(out / f"{prefix}_rmse.csv")
        predictions = {}
        for row in rows.itertuples(index=False):
            frame = pd.read_csv(out / f"{prefix}_{row.model}_predictions.csv")
            require(frame["id"].tolist() == val["id"].tolist(), f"{prefix} prediction ID mismatch: {row.model}")
            require(frame["pred_rating"].between(1, 5).all(), f"Prediction outside rating range: {row.model}")
            actual = rmse(val["rating"], frame["pred_rating"])
            require(abs(actual - row.rmse) < 1e-9, f"Saved score mismatch for {prefix}/{row.model}")
            predictions[row.model] = frame["pred_rating"].to_numpy()

        weights = pd.read_csv(out / f"{prefix}_blend_weights.csv")
        require(weights["model"].tolist() == list(MODEL_CONFIG), "Weight model ordering mismatch")
        require((weights["weight"] >= 0).all() and abs(weights["weight"].sum() - 1) < 1e-9, "Invalid simplex weights")

        cal_frame = pd.read_csv(out / f"{prefix}_calibration_predictions.csv")
        require(cal_frame["id"].tolist() == cal_ids, "Calibration prediction ID mismatch")
        ycal = data.train.set_index("id").loc[cal_ids, "rating"].to_numpy(dtype=np.float64)
        xcal = cal_frame[list(MODEL_CONFIG)].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(fit_weights(xcal, ycal), weights["weight"].to_numpy(), atol=1e-6)

        matrix = np.column_stack([predictions[n] for n in MODEL_CONFIG])
        np.testing.assert_allclose(np.clip(matrix @ weights["weight"].to_numpy(), 1, 5), predictions["blend"], atol=1e-12)

        for ablation in pd.read_csv(out / f"{prefix}_ablation.csv").itertuples(index=False):
            remaining = [i for i, n in enumerate(MODEL_CONFIG) if n != ablation.removed_model]
            reduced = fit_weights(xcal[:, remaining], ycal)
            require(
                abs(rmse(val["rating"], np.clip(matrix[:, remaining] @ reduced, 1, 5)) - ablation.rmse) < 1e-9,
                f"Ablation score mismatch: {prefix}/{ablation.removed_model}",
            )

        group = pd.read_csv(out / f"{prefix}_error_by_group.csv")
        for name in predictions:
            require(int(group.loc[group["model"] == name, "n"].sum()) == len(val), f"Group counts do not cover {prefix}")

        details.append({
            "split": prefix,
            "fit_n": len(fit),
            "calibration_n": len(cal_ids),
            "validation_n": len(val),
            "checks": "disjoint splits, weights, prediction IDs/ranges, all RMSE, ablations, group counts",
        })

    sub = pd.read_csv(out / "submission.csv")
    require(sub.columns.tolist() == ["id", "rating"], "Submission columns invalid")
    require(sub["id"].is_unique and sub["id"].tolist() == data.sample_submission["id"].tolist(), "Submission IDs invalid")
    require(sub["rating"].between(1, 5).all(), "Submission predictions invalid")
    require(np.isfinite(sub["rating"].to_numpy(dtype=np.float64)).all(), "Submission contains NaN/inf")

    summary = json.loads((out / "pipeline_summary.json").read_text(encoding="utf-8"))
    selected = summary.get("selected_submission_ensemble", "blend")
    names = list(MODEL_CONFIG)
    if selected in ("blend", "ridge_stack", "gbdt_stack"):
        expected_df = pd.read_csv(out / f"test_{selected}_predictions.csv").set_index("id")
        np.testing.assert_allclose(sub["rating"], expected_df.loc[sub["id"], "pred_rating"], atol=5.1e-9, rtol=0)
    elif selected == "equal_average":
        preds = [pd.read_csv(out / f"test_{n}_predictions.csv")["pred_rating"].to_numpy() for n in names]
        expected = pd.DataFrame({"id": data.test["id"], "rating": np.clip(np.column_stack(preds).mean(axis=1), 1, 5)}).set_index("id")
        np.testing.assert_allclose(sub["rating"], expected.loc[sub["id"], "rating"], atol=5.1e-9, rtol=0)

    report = {
        "passed": True,
        "splits": details,
        "selected_submission_ensemble": selected,
        "submission_rows": len(sub),
        "submission_checks": "unique/exact template order, finite [1,5], matches selected primary ensemble, 8-decimal serialization",
    }
    (out / "audit_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
