import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from configs import paths


def load_latency(lat_csv):
    d = {}
    with open(lat_csv) as f:
        for r in csv.DictReader(f):
            d[(r["precision"], r["scale"])] = float(r["p50_ms"])
    return d


def load_accuracy(acc_csv):
    d = {}
    with open(acc_csv) as f:
        for r in csv.DictReader(f):
            d[(r["precision"], r["scale"])] = float(r["mae"])
    return d


def pareto_front(points):
    pts = sorted(points, key=lambda p: p[0])
    front, best_mae = [], float("inf")
    for lat, mae, label in pts:
        if mae < best_mae:
            front.append((lat, mae, label))
            best_mae = mae
    return front


def main():
    lat_csv = paths.BENCH_DIR / "latency.csv"
    acc_csv = paths.BENCH_DIR / "accuracy_sweep.csv"
    out_png = paths.BENCH_DIR / "pareto.png"

    lat = load_latency(lat_csv)
    acc = load_accuracy(acc_csv)

    keys = sorted(set(lat) & set(acc))
    fig, ax = plt.subplots(figsize=(9, 6))

    styles = {"fp32": dict(marker="o", color="#c0392b"),
              "int8": dict(marker="s", color="#2980b9")}

    all_pts = []
    for precision in ("fp32", "int8"):
        xs, ys = [], []
        for (p, s) in keys:
            if p != precision:
                continue
            x, y = lat[(p, s)], acc[(p, s)]
            xs.append(x); ys.append(y)
            all_pts.append((x, y, f"{p} {int(float(s)*100)}%"))
            ax.annotate(f"{int(float(s)*100)}%", (x, y),
                        textcoords="offset points", xytext=(8, 5), fontsize=9)
        ax.scatter(xs, ys, s=90, label=precision.upper(),
                   **styles[precision], zorder=3)

    front = pareto_front(all_pts)
    fx = [p[0] for p in front]; fy = [p[1] for p in front]
    ax.plot(fx, fy, "--", color="gray", zorder=2, label="Pareto frontier")

    ax.set_xlabel("CPU inference latency p50 (ms, lower is better)")
    ax.set_ylabel("Test MAE (lower is better)")
    ax.set_title("Crowd counting on CPU: accuracy vs latency\n"
                 "FP32 vs INT8 across resolution (ShanghaiTech Part B)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()