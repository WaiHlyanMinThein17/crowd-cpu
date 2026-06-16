import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat,
)

from src.dataset import ShanghaiTechPartB
from configs import paths

N_CALIB = 30


class CrowdCalibrationReader(CalibrationDataReader):
    def __init__(self, n_calib):
        self.ds = ShanghaiTechPartB(paths.TRAIN_IMG, paths.TRAIN_GT)
        self.indices = list(range(min(n_calib, len(self.ds))))
        self.pos = 0
        print(f"calibration images: {len(self.indices)}")

    def get_next(self):
        if self.pos >= len(self.indices):
            return None
        img, _, _ = self.ds[self.indices[self.pos]]
        self.pos += 1
        return {"input": img.unsqueeze(0).numpy().astype(np.float32)}


def main():
    fp32_path = paths.ONNX_DIR / "csrnet_fp32.onnx"
    int8_path = paths.ONNX_DIR / "csrnet_int8.onnx"

    reader = CrowdCalibrationReader(N_CALIB)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    fp32_mb = fp32_path.stat().st_size / 1e6
    int8_mb = int8_path.stat().st_size / 1e6
    print(f"\nquantized model saved: {int8_path}")
    print(f"  FP32 size: {fp32_mb:.2f} MB")
    print(f"  INT8 size: {int8_mb:.2f} MB")
    print(f"  size reduction: {fp32_mb/int8_mb:.2f}x")


if __name__ == "__main__":
    main()