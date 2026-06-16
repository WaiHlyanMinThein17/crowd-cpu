"""Figure: predicted vs true count scatter with y=x reference.

Reveals systematic bias (points below the diagonal = underestimation). Reads the
per-image prediction CSV produced by evaluate_onnx.py.
"""

import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from configs import paths

PRECISION = "fp32"  # which eval CSV to visualize


def main():
    figstyle.apply()
    csv_path = paths.PRED_DIR / f"{PRECISION}_onnx_eval.csv"

    true, pred = [], []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            true.append(float(r["true_count"]))
            pred.append(float(r["pred_count"]))
    true, pred = np.array(true), np.array(pred)

    mae = np.mean(np.abs(pred - true))
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    bias = np.mean(pred - true)

    lim = max(true.max(), pred.max()) * 1.05
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, lim], [0, lim], "--", color=figstyle.COLORS["neutral"],
            label="perfect (y = x)", zorder=1)
    ax.scatter(true, pred, s=28, alpha=0.6, color=figstyle.COLORS[PRECISION],
               edgecolor="white", linewidth=0.4, zorder=2)

    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Ground-truth count")
    ax.set_ylabel("Predicted count")
    ax.set_title(f"Predicted vs true count ({PRECISION.upper()}, full resolution)")

    txt = f"MAE = {mae:.2f}\nRMSE = {rmse:.2f}\nbias = {bias:+.2f}"
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                   ec=figstyle.COLORS["neutral"], alpha=0.9))
    ax.legend(loc="lower right")

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / f"pred_vs_true_{PRECISION}.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()