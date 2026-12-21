"""Generate standalone comparison, ablation, and session-group figures from measured results."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PRETTY_NAMES = {
    "bias": "Bias",
    "temporal_bias": "Temporal Bias",
    "item_knn": "Item KNN+",
    "user_knn": "User KNN+",
    "ease": "EASE^R",
    "matrix_factorization": "Trunc. SVD",
    "wr_als": "WR-ALS",
    "attribute_ridge": "Attr. Ridge",
    "content_ridge": "Content Ridge",
    "equal_average": "Equal Avg",
    "blend": "Simplex Blend",
    "ridge_stack": "Ridge Stack",
    "gbdt_stack": "GBDT Stack",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    out = args.output_dir
    target = ROOT / "doc" / "figures"
    target.mkdir(parents=True, exist_ok=True)

    # 1. Three-split RMSE comparison
    splits = []
    for prefix, label, color in [
        ("user_temporal", "User-Temporal (primary)", "#1b6ca8"),
        ("validation", "Random 80/20", "#2ca58d"),
        ("time_validation", "Global day>365", "#ed8b36"),
    ]:
        p = out / f"{prefix}_rmse.csv"
        if p.is_file():
            splits.append((pd.read_csv(p), label, color))

    order = [m for m in PRETTY_NAMES if m in splits[0][0]["model"].tolist()]
    x = np.arange(len(order))
    width = 0.8 / max(len(splits), 1)
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    for k, (frame, label, color) in enumerate(splits):
        vals = frame.set_index("model").loc[order, "rmse"].to_numpy()
        shift = (k - (len(splits) - 1) / 2) * width
        bars = ax.bar(x + shift, vals, width, label=label, color=color)
        for bar, score in zip(bars, vals):
            if len(splits) <= 3:
                ax.text(bar.get_x() + bar.get_width() / 2, score + 0.002, f"{score:.3f}",
                        ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY_NAMES[m] for m in order], fontsize=8.5, rotation=20, ha="right")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_ylim(0.80, max(float(f["rmse"].max()) for f, _, _ in splits) + 0.06)
    ax.set_title("Model and Stacking RMSE Across Validation Protocols")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(target / "rmse_comparison.png"), dpi=180)
    plt.close(fig)

    # 2. Primary user_temporal leave-one-out ablation
    ab_path = out / "user_temporal_ablation.csv"
    if not ab_path.is_file():
        ab_path = out / "validation_ablation.csv"
    ablation = pd.read_csv(ab_path).sort_values("delta_vs_full_blend", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    labels = [f"Without {PRETTY_NAMES.get(m, m)}" for m in ablation["removed_model"]]
    colors = ["#1b6ca8" if d >= 0 else "#d95f02" for d in ablation["delta_vs_full_blend"]]
    ax.barh(labels, ablation["delta_vs_full_blend"], color=colors)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_xlabel("RMSE increase vs full simplex blend (user-temporal holdout)")
    ax.set_title("Leave-One-Learner-Out Ablation (weights refit on calibration only)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(target / "random_ablation.png"), dpi=180)
    plt.close(fig)

    # 3. Same-day vs Later-day RMSE on user_temporal
    sess_path = out / "user_temporal_error_by_session.csv"
    if sess_path.is_file():
        sess = pd.read_csv(sess_path)
        pivot = sess.pivot(index="model", columns="session_group", values="rmse").reindex(order)
        fig, ax = plt.subplots(figsize=(11.5, 4.8))
        xs = np.arange(len(pivot))
        w = 0.38
        ax.bar(xs - w / 2, pivot["same_day"], w, label="Same day as user's last train day", color="#1b6ca8")
        ax.bar(xs + w / 2, pivot["later_day"], w, label="Strictly later day (> last train day)", color="#ed8b36")
        ax.set_xticks(xs)
        ax.set_xticklabels([PRETTY_NAMES[m] for m in pivot.index], fontsize=8.5, rotation=20, ha="right")
        ax.set_ylabel("RMSE (lower is better)")
        ax.set_ylim(0.80, float(sess["rmse"].max()) + 0.03)
        ax.set_title("User-Temporal Holdout: Same-Day vs Later-Day Error")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(str(target / "session_comparison.png"), dpi=180)
        plt.close(fig)

    print("Figures written to", target)


if __name__ == "__main__":
    main()
