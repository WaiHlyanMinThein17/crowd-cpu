"""Central path configuration for the crowd-cpu project."""

from pathlib import Path

DATASET_ROOT = Path(r"C:\Users\international\Downloads\shanghaitech\ShanghaiTech")

PART_B = DATASET_ROOT / "part_B"
TRAIN_IMG = PART_B / "train_data" / "images"
TRAIN_GT = PART_B / "train_data" / "ground-truth"
TEST_IMG = PART_B / "test_data" / "images"
TEST_GT = PART_B / "test_data" / "ground-truth"

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
ONNX_DIR = MODELS_DIR / "onnx"
RESULTS_DIR = REPO_ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
BENCH_DIR = RESULTS_DIR / "benchmarks"
FIG_DIR = RESULTS_DIR / "figures"