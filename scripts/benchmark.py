import sys
import csv
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import psutil
import onnxruntime as ort
from PIL import Image

from src.dataset import ShanghaiTechPartB
from configs import paths

SCALES = [1.0, 0.75, 0.50]
PRECISIONS = ["fp32", "int8"]
WARMUP = 5
ITERS = 30


def resize_input(img_t, scale):
    arr = img_t.numpy()  # (3,H,W), already normalized
    c, h, w = arr.shape
    if scale == 1.0:
        return arr[None].astype(np.float32)
    h2, w2 = int(round(h * scale)), int(round(w * scale))
    out = np.empty((c, h2, w2), dtype=np.float32)
    for ch in range(c):
        im = Image.fromarray(arr[ch], mode="F").resize((w2, h2), Image.BILINEAR)
        out[ch] = np.asarray(im, dtype=np.float32)
    return out[None]


def bench(sess, x):
    for _ in range(WARMUP):
        sess.run(["density"], {"input": x})
    times = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        sess.run(["density"], {"input": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return np.array(times)


def main():
    out_csv = paths.BENCH_DIR / "latency.csv"
    paths.BENCH_DIR.mkdir(parents=True, exist_ok=True)

    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    img_t, _, _ = ds[0]
    proc = psutil.Process()

    rows = []
    print(f"{'precision':>9} {'scale':>6} {'size':>11} "
          f"{'p50(ms)':>9} {'p95(ms)':>9} {'mem(MB)':>9}")

    for precision in PRECISIONS:
        sess = ort.InferenceSession(str(paths.ONNX_DIR / f"csrnet_{precision}.onnx"),
                                    providers=["CPUExecutionProvider"])
        for scale in SCALES:
            x = resize_input(img_t, scale).astype(np.float32)
            _, _, h, w = x.shape

            times = bench(sess, x)
            p50 = float(np.percentile(times, 50))
            p95 = float(np.percentile(times, 95))
            mem = proc.memory_info().rss / 1e6

            print(f"{precision:>9} {scale:>6.2f} {f'{w}x{h}':>11} "
                  f"{p50:>9.1f} {p95:>9.1f} {mem:>9.1f}")
            rows.append((precision, f"{scale:.2f}", w, h,
                         f"{p50:.2f}", f"{p95:.2f}", f"{mem:.1f}"))

    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["precision", "scale", "width", "height", "p50_ms", "p95_ms", "mem_mb"])
        wr.writerows(rows)
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    main()