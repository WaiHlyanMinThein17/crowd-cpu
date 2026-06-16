"""Figure: per-image signed error distribution.

Shows whether error is broadly spread or driven by a few large misses, and makes
the systematic-underestimation bias visible as a leftward shift from zero.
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

PRECISION = "fp32"


def main():
    figstyle.apply()
    csv_path = paths.PRED_DIR / f"{PRECISION}_onnx_eval.csv"

    errors = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            errors.append(float(r["error"]))
    errors = np.array(errors)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(errors, bins=30, color=figstyle.COLORS[PRECISION], alpha=0.75,
            edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=figstyle.COLORS["neutral"], linestyle="--",
               label="zero error")
    ax.axvline(errors.mean(), color=figstyle.COLORS["accent"], linestyle="-",
               linewidth=1.8, label=f"mean = {errors.mean():+.1f}")

    ax.set_xlabel("Signed error (predicted - true)")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Per-image error distribution ({PRECISION.upper()}, full resolution)")
    ax.legend()

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / f"error_hist_{PRECISION}.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()