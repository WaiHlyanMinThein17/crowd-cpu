"""Figure: MAE and RMSE vs input resolution, FP32 vs INT8.

Two panels (MAE, RMSE) make the non-monotonic accuracy effect legible: MAE dips
at 75% while RMSE rises, the divergence that signals dispersing errors.
"""

import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt

import figstyle
from configs import paths


def load(acc_csv):
    data = {}
    with open(acc_csv) as f:
        for r in csv.DictReader(f):
            data.setdefault(r["precision"], []).append(
                (float(r["scale"]), float(r["mae"]), float(r["rmse"])))
    for p in data:
        data[p].sort(key=lambda t: t[0])
    return data


def main():
    figstyle.apply()
    data = load(paths.BENCH_DIR / "accuracy_sweep.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for precision, pts in data.items():
        scales = [int(s * 100) for s, _, _ in pts]
        maes = [m for _, m, _ in pts]
        rmses = [r for _, _, r in pts]
        c = figstyle.COLORS[precision]
        ax1.plot(scales, maes, "-o", color=c, label=precision.upper())
        ax2.plot(scales, rmses, "-s", color=c, label=precision.upper())

    for ax, title, ylab in ((ax1, "MAE vs resolution", "Test MAE"),
                            (ax2, "RMSE vs resolution", "Test RMSE")):
        ax.set_xlabel("Input resolution (%)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xticks([50, 75, 100])
        ax.invert_xaxis()
        ax.legend()

    fig.suptitle("Accuracy across the resolution sweep (ShanghaiTech Part B)",
                 fontsize=13, y=1.02)

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / "resolution_curves.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()