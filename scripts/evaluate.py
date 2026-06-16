import sys
import csv
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.model import CSRNet
from src.dataset import ShanghaiTechPartB
from configs import paths

LOG_EVERY = 50


def main():
    ckpt = paths.MODELS_DIR / "csrnet_fp32.pth"
    out_csv = paths.PRED_DIR / "fp32_eval.csv"
    paths.PRED_DIR.mkdir(parents=True, exist_ok=True)

    model = CSRNet(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    print(f"loaded {ckpt}")

    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    print(f"test samples: {len(ds)}")

    rows, abs_errors, sq_errors = [], [], []
    t0 = time.time()

    with torch.no_grad():
        for i in range(len(ds)):
            img, _, true_count = ds[i]
            img_name = ds.images[i].name
            pred = torch.relu(model(img.unsqueeze(0)))
            pred_count = float(pred.sum())

            err = pred_count - true_count
            abs_errors.append(abs(err))
            sq_errors.append(err * err)
            rows.append((img_name, f"{true_count:.0f}", f"{pred_count:.4f}", f"{err:.4f}"))

            if (i + 1) % LOG_EVERY == 0:
                rate = (time.time() - t0) / (i + 1)
                print(f"  [{i+1}/{len(ds)}]  running MAE={np.mean(abs_errors):.2f}  "
                      f"{rate*1000:.0f}ms/img")

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(sq_errors)))

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_count", "pred_count", "error"])
        w.writerows(rows)

    print(f"\nFP32 test results over {len(ds)} images:")
    print(f"  MAE  = {mae:.2f}")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  per-image predictions saved to {out_csv}")


if __name__ == "__main__":
    main()