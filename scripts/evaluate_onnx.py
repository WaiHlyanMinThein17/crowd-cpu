import sys
import csv
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort

from src.dataset import ShanghaiTechPartB
from configs import paths

LOG_EVERY = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "int8"], required=True)
    args = ap.parse_args()

    model_path = paths.ONNX_DIR / f"csrnet_{args.precision}.onnx"
    out_csv = paths.PRED_DIR / f"{args.precision}_onnx_eval.csv"
    paths.PRED_DIR.mkdir(parents=True, exist_ok=True)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    print(f"loaded {model_path}")

    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    print(f"test samples: {len(ds)}")

    rows, abs_errors, sq_errors = [], [], []
    t0 = time.time()

    for i in range(len(ds)):
        img, _, true_count = ds[i]
        img_name = ds.images[i].name
        x = img.unsqueeze(0).numpy().astype(np.float32)
        raw = sess.run(["density"], {"input": x})[0]
        pred_count = float(np.maximum(raw, 0).sum())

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

    print(f"\n{args.precision.upper()} (ONNX) test results over {len(ds)} images:")
    print(f"  MAE  = {mae:.2f}")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  saved {out_csv}")


if __name__ == "__main__":
    main()