"""Figure: qualitative prediction grid (the canonical crowd-counting figure).

For a few test images spanning sparse to dense, shows three columns:
  input image | ground-truth density (with true count) | predicted density (with
  predicted count). Predicted density comes from the trained model via ONNX.

Images are auto-selected to span the density range: sparsest, two middle, densest.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import onnxruntime as ort
from PIL import Image
import matplotlib.pyplot as plt

import figstyle
from configs import paths
from src.dataset import ShanghaiTechPartB, IMAGENET_MEAN, IMAGENET_STD
from src.density import generate_density_map

N_ROWS = 4  # number of example images
PRECISION = "fp32"


def denormalize(img_t):
    arr = img_t.numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr, 0, 1)


def main():
    figstyle.apply()
    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    sess = ort.InferenceSession(str(paths.ONNX_DIR / f"csrnet_{PRECISION}.onnx"),
                                providers=["CPUExecutionProvider"])

    # Rank images by true count, pick N spread across the range.
    # Uses the count returned by the dataset (third element of each sample).
    counts = [(i, ds[i][2]) for i in range(len(ds))]
    counts.sort(key=lambda t: t[1])
    picks = [counts[int(round(k))][0]
             for k in np.linspace(0, len(counts) - 1, N_ROWS)]

    fig, axes = plt.subplots(N_ROWS, 3, figsize=(11, 3.2 * N_ROWS))

    for row, idx in enumerate(picks):
        img_t, _, true_count = ds[idx]
        name = ds.images[idx].name

        rgb = denormalize(img_t)
        pts = ds._load_points(int(name.split('_')[-1].split('.')[0]))
        h, w = rgb.shape[:2]
        gt_density = generate_density_map((h, w), pts, sigma=15.0)

        x = img_t.unsqueeze(0).numpy().astype(np.float32)
        raw = sess.run(["density"], {"input": x})[0]
        pred_density = np.maximum(raw[0, 0], 0)
        pred_count = float(pred_density.sum())

        ax = axes[row, 0]
        ax.imshow(rgb)
        ax.set_ylabel(name, fontsize=9)
        if row == 0:
            ax.set_title("Input image")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

        ax = axes[row, 1]
        ax.imshow(gt_density, cmap="jet")
        ax.set_title("Ground truth" if row == 0 else "")
        ax.text(0.02, 0.96, f"count = {true_count:.0f}", transform=ax.transAxes,
                va="top", color="white", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.6))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

        ax = axes[row, 2]
        ax.imshow(pred_density, cmap="jet")
        ax.set_title("Prediction" if row == 0 else "")
        ax.text(0.02, 0.96, f"pred = {pred_count:.1f}", transform=ax.transAxes,
                va="top", color="white", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.6))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

    fig.suptitle(f"Qualitative results ({PRECISION.upper()}): input, ground-truth "
                 f"density, and prediction", fontsize=13, y=1.0)
    fig.tight_layout()

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / f"prediction_grid_{PRECISION}.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()