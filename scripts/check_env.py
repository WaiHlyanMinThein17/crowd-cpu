"""Stage 1 environment sanity check."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REQUIRED_PACKAGES = [
    "torch", "torchvision", "numpy", "scipy", "PIL", "cv2",
    "onnx", "onnxruntime", "pandas", "matplotlib", "tqdm", "yaml", "psutil",
]


def main():
    print(f"python {sys.version.split()[0]}")
    failures = []
    for name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append((name, repr(exc)))
    if failures:
        print("FAIL: some packages did not import:")
        for name, err in failures:
            print(f"  - {name}: {err}")
        sys.exit(1)
    print("all packages imported")

    import onnxruntime as ort
    providers = ort.get_available_providers()
    print(f"ort providers: {providers}")
    if "CPUExecutionProvider" not in providers:
        print("FAIL: CPUExecutionProvider not available")
        sys.exit(1)

    from configs import paths
    print(f"dataset root: {paths.DATASET_ROOT}")
    print("\nStage 1 environment check: PASS")


if __name__ == "__main__":
    main()