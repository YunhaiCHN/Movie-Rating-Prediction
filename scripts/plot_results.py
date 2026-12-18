"""Generate standalone comparison/ablation figures from measured results."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    target = ROOT / "doc" / "figures"; target.mkdir(parents=True, exist_ok=True)
    random = pd.read_csv(args.output_dir / "validation_rmse.csv")
    temporal = pd.read_csv(args.output_dir / "time_validation_rmse.csv")
    labels = ["Bias", "Item KNN", "Residual SVD", "Attribute Ridge", "Equal average", "Weighted blend"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(labels)); width = .36
    for shift, frame, label, color in [(-width/2, random, "Random holdout", "#2364aa"),
                                       (width/2, temporal, "Temporal stress test", "#ed8b36")]:
        bars = ax.bar(x + shift, frame.rmse, width, label=label, color=color)
        for bar, score in zip(bars, frame.rmse):
            ax.text(bar.get_x()+bar.get_width()/2, score+.004, "%.4f" % score, ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("RMSE (lower is better)"); ax.set_ylim(0, 1.08)
    ax.set_title("Independent validation: base learners and blending")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(str(target / "rmse_comparison.png"), dpi=180); plt.close(fig)
    ablation = pd.read_csv(args.output_dir / "validation_ablation.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(["Without Bias", "Without Item KNN", "Without SVD", "Without Attribute Ridge"],
            ablation.delta_vs_full_blend, color="#2364aa")
    ax.set_xlabel("RMSE increase vs full weighted blend (random holdout)")
    ax.set_title("Leave-one-learner-out ablation; weights refit on calibration only")
    ax.grid(axis="x", alpha=.2); fig.tight_layout()
    fig.savefig(str(target / "random_ablation.png"), dpi=180); plt.close(fig)
    print("Figures written to", target)


if __name__ == "__main__":
    main()
