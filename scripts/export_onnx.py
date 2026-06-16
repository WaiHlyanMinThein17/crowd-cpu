import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import onnxruntime as ort

from src.model import CSRNet
from src.dataset import ShanghaiTechPartB
from configs import paths


def main():
    ckpt = paths.MODELS_DIR / "csrnet_fp32.pth"
    onnx_path = paths.ONNX_DIR / "csrnet_fp32.onnx"
    paths.ONNX_DIR.mkdir(parents=True, exist_ok=True)

    model = CSRNet(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    print(f"loaded {ckpt}")

    dummy = torch.randn(1, 3, 768, 1024)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["density"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                      "density": {0: "batch", 2: "out_h", 3: "out_w"}},
        opset_version=13,
        dynamo=False,
    )
    print(f"exported {onnx_path}")

    ds = ShanghaiTechPartB(paths.TEST_IMG, paths.TEST_GT)
    img, _, true_count = ds[0]
    x = img.unsqueeze(0)

    with torch.no_grad():
        torch_out = torch.relu(model(x)).sum().item()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_raw = sess.run(["density"], {"input": x.numpy()})[0]
    onnx_out = float(np.maximum(onnx_raw, 0).sum())

    print(f"\nverification on {ds.images[0].name} (true count {true_count:.0f}):")
    print(f"  PyTorch predicted count: {torch_out:.4f}")
    print(f"  ONNX    predicted count: {onnx_out:.4f}")
    print(f"  abs difference: {abs(torch_out - onnx_out):.6f}")
    if abs(torch_out - onnx_out) < 1e-2:
        print("  PASS: ONNX matches PyTorch")
    else:
        print("  WARNING: outputs diverge, investigate before proceeding")


if __name__ == "__main__":
    main()