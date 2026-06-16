"""Figure: ground-truth density construction (method illustration).

One representative image shown three ways: raw image, image with head points
overlaid, and the resulting density map. Documents how targets are built.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import figstyle
from configs import paths
from src.density import generate_density_map
from scipy.io import loadmat

IMG_INDEX = 1  # which test image to illustrate


def load_points(idx):
    mat = loadmat(str(paths.TEST_GT / f"GT_IMG_{idx}.mat"))
    pts = mat["image_info"][0, 0][0, 0][0]
    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def main():
    figstyle.apply()
    img = Image.open(paths.TEST_IMG / f"IMG_{IMG_INDEX}.jpg").convert("RGB")
    arr = np.asarray(img)
    w, h = img.size
    pts = load_points(IMG_INDEX)
    density = generate_density_map((h, w), pts, sigma=15.0)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    axes[0].imshow(arr)
    axes[0].set_title("(a) Input image")

    axes[1].imshow(arr)
    axes[1].scatter(pts[:, 0], pts[:, 1], s=12,
                    c=figstyle.COLORS["fp32"], edgecolor="white", linewidth=0.3)
    axes[1].set_title(f"(b) Head annotations (N = {len(pts)})")

    im = axes[2].imshow(density, cmap="jet")
    axes[2].set_title(f"(c) Density map (sum = {density.sum():.1f})")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

    fig.suptitle("Ground-truth density construction via renormalized Gaussian "
                 "kernels", fontsize=13, y=1.02)
    fig.tight_layout()

    paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.FIG_DIR / "density_construction.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()