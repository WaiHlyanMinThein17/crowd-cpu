import sys
import csv
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.dataset import ShanghaiTechPartB
from configs import paths

SCALES = [1.0, 0.75, 0.50]
PRECISIONS = ["fp32", "int8"]


def resize_input(img_t, scale):
    arr = img_t.numpy()
    c, h, w = arr.shape
    if scale == 1.0:
        return arr[None].astype(np.float32)
    h2, w2 = int(round(h * scale)), int(round(w * scale))
    out = np.empty((c, h2, w2), dtype=np.float32)
    for ch in range(c):
        im = Image.fromarray(arr[ch], mode="F").resize((w2, h2), Image.BILINEAR)
        out[ch] = np.asarray(im, dtype=np.float32)
    return out[None]


def main():
    out_csv = paths.BENCH_DIR / "accuracy_sweep.csv"
    paths.BENCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    print(f"test samples: {len(ds)}")

    summary = []
    for precision in PRECISIONS:
        sess = ort.InferenceSession(str(paths.ONNX_DIR / f"csrnet_{precision}.onnx"),
                                    providers=["CPUExecutionProvider"])
        for scale in SCALES:
            abs_e, sq_e = [], []
            t0 = time.time()
            for i in range(len(ds)):
                img, _, true_count = ds[i]
                x = resize_input(img, scale).astype(np.float32)
                raw = sess.run(["density"], {"input": x})[0]
                pred = float(np.maximum(raw, 0).sum())
                err = pred - true_count
                abs_e.append(abs(err))
                sq_e.append(err * err)
            mae = float(np.mean(abs_e))
            rmse = float(np.sqrt(np.mean(sq_e)))
            dt = time.time() - t0
            print(f"{precision} scale={scale:.2f}: MAE={mae:.2f} RMSE={rmse:.2f} ({dt:.0f}s)")
            summary.append((precision, f"{scale:.2f}", f"{mae:.2f}", f"{rmse:.2f}"))

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["precision", "scale", "mae", "rmse"])
        w.writerows(summary)
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()