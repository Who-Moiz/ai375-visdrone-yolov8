# Controlled Kaggle Tesla T4 Speed Benchmark (Completed)

## Hardware & Software Environment
- **GPU:** NVIDIA Tesla T4
- **PyTorch:** `2.11.0+cu130`
- **Ultralytics:** `8.4.249`
- **Precision:** `FP32`

## Benchmark Settings & Methodology
- **Images:** `200` held-out `test-dev` images (identical subset for both models)
- **Image size:** `640`
- **Batch size:** `1`
- **Warmup images:** `20`
- **Repetitions:** `3` runs per model
- **Timing:** Model-loading time excluded; same GPU, settings, and input images for both models. This is a speed-only benchmark.

## Verified Results

| Model | Weights | Mean Latency (ms) | Median Latency (ms) | FPS (from Mean) | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline** | `weights/yolov8n.pt` | `48.0579` | `40.4813` | `20.81` | `105.7883` | `19.2590` | `19.1264` |
| **Fine-tuned** | `weights/best.pt` | `18.3110` | `17.7941` | `54.61` | `18.1375` | `18.3446` | `18.4509` |

## Outlier & Interpretation Note
- **Baseline Run 1 Outlier:** The baseline model's first repetition averaged **`105.7883 ms`**, substantially slower than Runs 2 (`19.2590 ms`) and 3 (`19.1264 ms`). Run 1 has **not** been concealed or removed; both mean (`48.0579 ms`) and median (`40.4813 ms`) are reported transparently.
- **Comparison Summary:** Using mean latency across all 3 runs, the fine-tuned model shows a **`2.62×`** higher FPS (`54.61` vs `20.81`) and approximately **`61.9%`** lower mean latency (`18.31` vs `48.06 ms`).
- **Important Caveat:** This difference is driven primarily by the baseline Run 1 outlier. Runs 2 and 3 of the baseline (`19.26 ms`, `19.13 ms`) are very close to the fine-tuned model (`18.14–18.45 ms`). **Fine-tuning does not inherently make YOLOv8n faster**, as both models share the same YOLOv8n architecture.

## Output Files
- `t4_benchmark_results.json` — exact raw values & metadata
- `t4_benchmark_results.csv` — tabular results with individual run means
- `t4_benchmark_comparison.png` — latency (mean, median, per-run) & FPS comparison chart
