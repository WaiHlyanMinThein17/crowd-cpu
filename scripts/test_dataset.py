import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ShanghaiTechPartB
from configs import paths

ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
print(f"dataset size: {len(ds)}")

for i in range(3):
    img_t, target_t, count = ds[i]
    print(f"sample {i}: image={tuple(img_t.shape)} target={tuple(target_t.shape)} "
          f"count={count:.0f} target_sum={float(target_t.sum()):.3f} "
          f"error={abs(float(target_t.sum())-count):.4f}")