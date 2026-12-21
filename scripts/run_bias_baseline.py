"""Run the shared holdout and regularized bias baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from data import load_data, make_time_validation_split, make_validation_queries, make_validation_split
from metrics import error_summary, rmse
from models.bias import BiasModel


def main() -> None:
    parser = argparse.ArgumentParser()
    default_data = PROJECT_DIR / "data" if (PROJECT_DIR / "data" / "train.csv").exists() else PROJECT_DIR.parent / "group_task1_rating_course"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    bundle = load_data(args.data_dir)
    fit_idx, val_idx = make_validation_split(bundle.train, args.validation_fraction, args.seed)
    fit = bundle.train.iloc[fit_idx].reset_index(drop=True)
    val = bundle.train.iloc[val_idx].reset_index(drop=True)
    query = make_validation_queries(bundle.train, val_idx)

    model = BiasModel(reg_user=10, reg_item=10, epochs=10).fit(fit, bundle.users, bundle.items)
    pred = model.predict(query, bundle.users, bundle.items)
    score = rmse(val["rating"], pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": bundle.train.iloc[val_idx]["id"].to_numpy()}).to_csv(
        args.output_dir / "shared_validation_ids.csv", index=False
    )
    pd.DataFrame({"id": query["id"], "pred_rating": pred}).to_csv(
        args.output_dir / "bias_validation_predictions.csv", index=False
    )
    error_summary(fit, query, val["rating"], pred, bundle.users, bundle.items).to_csv(
        args.output_dir / "bias_error_by_group.csv", index=False
    )
    result = {
        "model": "regularized_global_user_item_bias",
        "validation_split": "rating_stratified_random_holdout",
        "validation_fraction": args.validation_fraction,
        "random_state": args.seed,
        "n_fit": len(fit),
        "n_validation": len(val),
        "rmse_clipped_1_5": score,
        "global_mean_fit": model.global_mean,
        "reg_user": model.reg_user,
        "reg_item": model.reg_item,
        "epochs": model.epochs,
    }
    (args.output_dir / "bias_baseline_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    time_fit_idx, time_val_idx = make_time_validation_split(bundle.train, cutoff_day=365)
    time_fit = bundle.train.iloc[time_fit_idx].reset_index(drop=True)
    time_val = bundle.train.iloc[time_val_idx].reset_index(drop=True)
    time_query = make_validation_queries(bundle.train, time_val_idx)
    time_model = BiasModel(reg_user=10, reg_item=10, epochs=10).fit(time_fit, bundle.users, bundle.items)
    time_pred = time_model.predict(time_query, bundle.users, bundle.items)
    time_result = {
        "model": "regularized_global_user_item_bias",
        "validation_split": "rolling_time_holdout",
        "cutoff_day_inclusive": 365,
        "n_fit": len(time_fit),
        "n_validation": len(time_val),
        "rmse_clipped_1_5": rmse(time_val["rating"], time_pred),
    }
    pd.DataFrame({"id": bundle.train.iloc[time_val_idx]["id"].to_numpy()}).to_csv(
        args.output_dir / "shared_time_validation_ids.csv", index=False
    )
    pd.DataFrame({"id": time_query["id"], "pred_rating": time_pred}).to_csv(
        args.output_dir / "bias_time_validation_predictions.csv", index=False
    )
    (args.output_dir / "bias_time_validation_summary.json").write_text(
        json.dumps(time_result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(time_result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
