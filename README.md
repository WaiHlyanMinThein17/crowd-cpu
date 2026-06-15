# crowd-cpu

Crowd density estimation under CPU-only constraints: a systems and ML study of
how input resolution and post-training quantization (FP32 vs INT8) trade off
crowd-counting accuracy against inference latency on commodity CPUs.

## Research question

How do input resolution and FP32 vs INT8 quantization affect crowd-counting
accuracy (MAE/RMSE) versus CPU inference latency (p50/p95) and model size?

All numbers in this repository come from real local execution on CPU. Nothing is
estimated or assumed.

## Qualitative results

![Prediction grid](results/figures/prediction_grid_fp32.png)

Input image, ground-truth density, and model prediction for test images spanning
sparse to dense crowds. Predicted counts track ground truth, with a systematic
underestimation that grows on the densest scenes, analyzed below.

## Dataset

ShanghaiTech Part B (400 train, 316 test images, mostly 768x1024). Part B was
chosen over Part A because its near-uniform resolution makes a resolution sweep
clean and comparable across images, and its lower densities allow a simple,
understandable model, matching the project constraints. Part B MAE numbers are
therefore not directly comparable to Part A headline figures in the literature,
which is acceptable: this study measures relative tradeoffs, not state of the art.

## Method

The model is CSRNet: an ImageNet-pretrained VGG-16 frontend (first ten conv
layers, three pooling stages, output at 1/8 input resolution) followed by a
dilated-convolution backend and a 1x1 output head producing a single-channel
density map. The predicted count is the sum of the density map.

Ground-truth density maps use renormalized per-head Gaussian kernels (sigma 15):
each annotated head contributes a Gaussian that integrates to exactly 1 over its
in-frame footprint, so the map mass equals the head count regardless of border
proximity. This convention was verified count-invariant under 100/75/50%
resolution scaling, which protects the resolution experiment from target drift.

![Density construction](results/figures/density_construction.png)

Training ran for four epochs at learning rate 1e-6 (Adam, batch size 1, MSE loss
on density maps scaled by 1000), fine-tuning from the pretrained frontend. The
best checkpoint by training MAE was retained as the FP32 baseline.

The trained model was exported to ONNX with dynamic height and width axes (so one
graph serves every resolution) and verified to match PyTorch to within 1e-6 on
predicted count. INT8 was produced by ONNX Runtime static quantization (QDQ
format, per-channel, INT8 weights and activations) calibrated on 30 training
images. All inference, for both precisions, runs through ONNX Runtime on the CPU
execution provider.

Latency was measured per configuration with five warmup iterations discarded and
thirty timed iterations, reporting p50 and p95 over pure model execution
(excluding I/O). Accuracy was measured over the full 316-image test split with
per-image predictions stored to CSV for reproducibility.

## Results

| Precision | Resolution | MAE | RMSE | Latency p50 (ms) | Latency p95 (ms) |
|-----------|-----------|-------|-------|------------------|------------------|
| FP32 | 100% | 37.25 | 47.88 | 2770.0 | 2897.0 |
| FP32 | 75% | 34.25 | 49.60 | 1504.7 | 1630.1 |
| FP32 | 50% | 43.95 | 68.55 | 635.1 | 654.1 |
| INT8 | 100% | 36.60 | 47.31 | 768.9 | 813.3 |
| INT8 | 75% | 33.94 | 49.65 | 429.3 | 434.0 |
| INT8 | 50% | 44.17 | 69.33 | 190.6 | 193.2 |

Model size: FP32 ONNX 55.6 MB, INT8 ONNX 14.0 MB (3.97x reduction).

![Accuracy vs latency Pareto](results/benchmarks/pareto.png)

The Pareto frontier runs entirely through the INT8 configurations: no FP32 point
is optimal, since each is dominated by an INT8 point that is at least as accurate
and faster.

![Accuracy across resolution](results/figures/resolution_curves.png)

MAE dips at 75% resolution before degrading sharply at 50%, while RMSE rises
throughout. The divergence at 75% (MAE down, RMSE up) indicates errors becoming
more dispersed: some images improve while the worst misses on dense crowds grow.

### Findings

Quantization is nearly free. INT8 tracks FP32 within roughly 0.3 MAE at every
resolution while running about 3.6x faster at full resolution and shrinking the
model by 3.97x. The small accuracy differences are within run-to-run noise and do
not indicate INT8 is a better model; on a baseline that systematically
underestimates, quantization noise happens to nudge some predictions closer to
truth.

Resolution accuracy is non-monotonic. Both precisions show best MAE at 75%, not
100%, but RMSE rises monotonically with downscaling, so 75% is a genuine speed
sweet spot while 50% trades accuracy steeply for latency.

No FP32 configuration is Pareto-optimal. The recommended operating point is INT8
at 75% resolution: the lowest MAE in the study (33.94) at 429 ms p50, a 6.5x
speedup over the FP32 full-resolution baseline with marginally better accuracy.

## Reproducing

```
python -m venv .venv
# activate the venv
pip install -r requirements.txt
python scripts/check_env.py

# place ShanghaiTech Part B at the path configured in configs/paths.py, then:
python scripts/train.py                          # ~5.5 h CPU, produces csrnet_fp32.pth
python scripts/evaluate.py                        # FP32 baseline MAE/RMSE
python scripts/export_onnx.py                     # ONNX export + parity check
python scripts/quantize.py                        # INT8 static quantization
python scripts/evaluate_onnx.py --precision fp32  # ONNX parity on test set
python scripts/evaluate_onnx.py --precision int8  # INT8 accuracy
python scripts/benchmark.py                       # latency sweep p50/p95
python scripts/evaluate_sweep.py                  # accuracy across resolutions
python scripts/plot_pareto.py                     # Pareto figure

# figures
python scripts/fig_prediction_grid.py
python scripts/fig_density_construction.py
python scripts/fig_pred_vs_true.py
python scripts/fig_error_hist.py
python scripts/fig_resolution_curves.py
python scripts/fig_latency_bars.py
```

Per-image predictions are written to `results/predictions/`; benchmark tables to
`results/benchmarks/`; figures to `results/figures/`. Paths are centralized in
`configs/paths.py`; only `DATASET_ROOT` needs editing on a new machine.

## Limitations

The baseline is lightly trained (four epochs, no augmentation, CPU budget), so
absolute MAE is well above published CSRNet figures on Part B. This does not
affect the validity of the relative tradeoffs, which are the subject of the study.
Reported memory is total process resident size and is dominated by the interpreter
and runtime; the clean model-size comparison is the ONNX file size. Latency is
specific to the test machine's CPU and will vary on other hardware, though the
relative ordering across precisions and resolutions should hold.