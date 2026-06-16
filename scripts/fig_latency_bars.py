"""Figure: grouped p50 latency bars by resolution, FP32 vs INT8, with p95 caps."""

import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from configs import paths


def load(lat_csv):
    data = {}
    with open(lat_csv) as f:
        for r in csv.DictReader(f):
            data.setdefault(r["precision"], {})[r["scale"]] = (
                float(r["p50_ms"]), float(r["p95_ms"]))
    return data


def main():
    figstyle.apply()
    data = load(paths.BENCH_DIR / "latency.csv")
    scales = ["1.00", "0.75", "0.50"]
    labels = ["100%", "75%", "50%"]
    x = np.arange(len(scales))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, precision in enumerate(["fp32", "int8"]):
        p50 = [data[precision][s][0] for s in scales]
        p95 = [data[precision][s][1] for s in scales]
        err = [hi - lo for lo, hi in zip(p50, p95)]
        bars = ax.bar(x + (i - 0.5) * w, p50, w, color=figstyle.COLORS[precision],
                      label=precision.upper(), alpha=0.9,
                      yerr=[ [0]*len(p50), err ], capsize=4,
                      error_kw=dict(ecolor=figstyle.COLORS["neutral"], lw=1))
        for b, v in zip(bars, p50):
            ax.text(b.get_x() + b.get_width()/2, v, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Input resolution")
    ax.set_ylabel("CPU latency p50 (ms), cap = p95")
    ax.set_title("Inference latency by precision and resolution")
    ax.legend()

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / "latency_bars.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()