"""ShanghaiTech Part B dataset: image + 1/8-resolution density target.

The density map is built at native resolution (mass = head count) then
downsampled to 1/8 by 8x8 block-summing, which preserves total mass exactly so
the target sum still equals the count. Images are ImageNet-normalized.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.density import generate_density_map

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _block_sum_downsample(density, factor=8):
    """Downsample by summing factor x factor blocks. Preserves total mass."""
    h, w = density.shape
    h2, w2 = h // factor, w // factor
    cropped = density[: h2 * factor, : w2 * factor]
    return cropped.reshape(h2, factor, w2, factor).sum(axis=(1, 3))


class ShanghaiTechPartB(Dataset):
    def __init__(self, images_dir, gt_dir, sigma=15.0, downsample=8):
        self.images_dir = Path(images_dir)
        self.gt_dir = Path(gt_dir)
        self.sigma = sigma
        self.downsample = downsample

        imgs = [p for p in self.images_dir.iterdir() if p.suffix.lower() == ".jpg"]
        imgs.sort(key=lambda p: int(p.stem.split("_")[-1]))
        self.images = imgs

    def __len__(self):
        return len(self.images)

    def _load_points(self, idx):
        gt = self.gt_dir / f"GT_IMG_{idx}.mat"
        mat = loadmat(str(gt))
        pts = mat["image_info"][0, 0][0, 0][0]
        return np.asarray(pts, dtype=np.float32).reshape(-1, 2)

    def __getitem__(self, i):
        img_path = self.images[i]
        idx = int(img_path.stem.split("_")[-1])

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()

        pts = self._load_points(idx)
        density = generate_density_map((h, w), pts, sigma=self.sigma)
        target = _block_sum_downsample(density, self.downsample)
        target_t = torch.from_numpy(target).unsqueeze(0).contiguous()

        return img_t, target_t, float(len(pts))