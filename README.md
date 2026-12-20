# AI 375 – Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model

**Repository:** https://github.com/Who-Moiz/ai375-visdrone-yolov8  
**Demo Videos (Google Drive):** https://drive.google.com/drive/folders/1plPAhGjhY5F2dAZx9Cty4fXOq4KWa0oA?usp=sharing  
**Course:** AI 375 – Computer Vision (Assignment 2)  
**Dataset:** VisDrone2019-DET  

---

## 1. Project Overview
This project evaluates **YOLOv8n (Nano)** on the **VisDrone2019-DET** aerial small-object detection benchmark. It compares the unmodified COCO-pretrained baseline model (`weights/yolov8n.pt`) against a model fine-tuned on VisDrone2019-DET (`weights/best.pt`) under identical test-set conditions.

## 2. Objectives
- Benchmark pretrained YOLOv8n on small, crowded, and occluded aerial objects without fine-tuning.
- Fine-tune the same YOLOv8n architecture on VisDrone2019-DET (`train` + `val` only).
- Compare baseline vs. fine-tuned performance fairly using a shared Common-6 category evaluator on all `1,610` `test-dev` images.
- Report the fine-tuned model's complete 10-class VisDrone evaluation separately.
- Analyze qualitative detection improvements, confidence scores, training dynamics, and domain-shift limitations.

## 3. Dataset Information
The full VisDrone2019-DET dataset is **not** stored in this repository. Download it from the official VisDrone repository or Kaggle:
- Official source: https://github.com/VisDrone/VisDrone-Dataset
- Kaggle mirror: https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data

| Split | Images | Valid YOLO Boxes | Role |
|---|---:|---:|---|
| `train` | `6,471` | `343,204` | Model fine-tuning |
| `val` | `548` | `38,759` | Validation monitoring & checkpoint selection |
| `test-dev` | `1,610` | `75,102` | Final evaluation only (never used for training) |
| **Total** | **`8,629`** | **`457,065`** | — |

Target classes (0–9): `0: pedestrian`, `1: people`, `2: bicycle`, `3: car`, `4: van`, `5: truck`, `6: tricycle`, `7: awning-tricycle`, `8: bus`, `9: motor`.

## 4. Dataset Preprocessing
- `scripts/extract_visdrone.py` safely extracts the three ZIP archives into `datasets/VisDrone/{train,val,test-dev}/{images,annotations}` with path-traversal protection and nested prefix normalization.
- `scripts/convert_visdrone.py` converts raw pixel annotations (`<left>,<top>,<width>,<height>,<score>,<category>,<truncation>,<occlusion>`) into normalized YOLO format inside separate `labels/` folders while preserving original `annotations/` untouched.
- Categories `0` (ignored regions) and `11` (others) are skipped during YOLO label generation.
- `scripts/dataset_check.py` verifies image/label counts, coordinate bounds, class IDs, and `0` filename overlap across splits.
- `configs/VisDrone.yaml` defines the dataset layout (regenerate absolute paths on any machine using `scripts/generate_visdrone_yaml.py`).

## 5. YOLOv8 Baseline Model
- **Weights:** `weights/yolov8n.pt` (`6.25 MiB`, `23` layers, `3,157,200` parameters, `80` COCO classes).
- Evaluated directly on `test-dev` (`1,610` images) with no fine-tuning.

## 6. Fine-Tuning Configuration
Fine-tuned from `weights/yolov8n.pt` (`weights/best.pt`: `6.19 MiB`, `23` layers, `3,140,190` parameters, `10` VisDrone classes). Full reconstructed parameters are saved in `results/training/training_args_reconstructed.yaml` *(reconstructed from the verified 60-epoch training log, not the original Kaggle `args.yaml`)*.

| Parameter | Value |
|---|---|
| Model | YOLOv8n (`yolov8n.pt`) |
| Epochs | `60` (best epoch by `mAP50-95`: `59`) |
| Batch size | `8` |
| Image size | `640` |
| Optimizer | `AdamW` |
| Learning rate (`lr0`) | `0.001` |
| Early stopping patience | `15` |
| Random seed | `42` |
| Max detections | `1000` |
| Total training time | `5,039.31 s` (~84 min on Tesla T4) |

## 7. Training Environment
- **Kaggle Training Environment:** `Tesla T4` GPU, Python `3.13.16`, PyTorch `2.11.0+cu130` (CUDA enabled), Ultralytics `8.4.249`.
- **Local Laptop Environment (Inspection, Baseline Eval & Webcam Demo):** Windows 11 Pro (64-bit), `Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz`, `16 GB` RAM, Intel UHD Graphics (CPU-only), Python `3.10.11`, PyTorch `2.11.0+cpu`, Ultralytics `8.4.46`, OpenCV `5.1.0`, NumPy `2.2.6`, Pandas `2.3.3`, Matplotlib `3.10.8`.

## 8. Evaluation Methodology
- **Common-6 Evaluator (`scripts/evaluate_common6.py`):** Maps incompatible COCO (80-class) and VisDrone (10-class) outputs onto 6 shared semantic categories on the exact same `1,610` `test-dev` images (`imgsz=640`, `iou=0.70`, `max_det=1000`, `conf_pr=0.25`, `conf_map=0.001`):
  - `0 Person` ← VisDrone `pedestrian` (1) + `people` (2) | COCO `person`
  - `1 Bicycle` ← VisDrone `bicycle` (3) | COCO `bicycle`
  - `2 Car` ← VisDrone `car` (4) | COCO `car`
  - `3 Truck` ← VisDrone `truck` (6) | COCO `truck`
  - `4 Bus` ← VisDrone `bus` (9) | COCO `bus`
  - `5 Motorcycle` ← VisDrone `motor` (10) | COCO `motorcycle`
  - Excluded from Common-6 GT: `van`, `tricycle`, `awning-tricycle`.
- **Ignore-Region Policy:** Annotations with `category == 0` or `score == 0` (`2,445` regions on `test-dev`) are treated as ignore regions. Predictions with `>= 50%` area overlap are excluded before matching (`5,792` baseline; `18,938` fine-tuned).
- **Unit Audit Tests:** `tests/test_evaluator_audit.py` verifies matching, duplicates, IoU thresholds, ignore-region filtering, and micro/macro aggregation.

## 9. Experimental Results

### A. Common-6 Baseline vs Fine-Tuned (`1,610` `test-dev` images)
| Metric | Baseline (`yolov8n.pt`) | Fine-Tuned (`best.pt`) |
|---|---:|---:|
| Precision (`conf=0.25`, micro) | `0.6571` | `0.6365` |
| Recall (`conf=0.25`, micro) | `0.0693` | `0.3871` |
| mAP@0.5 (macro) | `0.0531` | `0.3100` |
| mAP@0.5:0.95 (macro) | `0.0277` | `0.1759` |

### B. Per-Class Common-6 mAP@0.5
| Class | Baseline | Fine-Tuned |
|---|---:|---:|
| Person | `0.0746` | `0.2035` |
| Bicycle | `0.0009` | `0.0370` |
| Car | `0.1787` | `0.6489` |
| Truck | `0.0406` | `0.2995` |
| Bus | `0.0172` | `0.4554` |
| Motorcycle | `0.0067` | `0.2155` |

### C. Full 10-Class Fine-Tuned Evaluation (`test-dev`, `75,102` instances)
Stored in `results/finetuned_evaluation/test_dev_10class/metrics_summary.json` *(distinct from Common-6)*:
- **Precision:** `0.39066`
- **Recall:** `0.29340`
- **Ultralytics mAP@0.5:** `0.26587` *(separate `faster-coco-eval` reported AP50: `0.264`)*
- **mAP@0.5:0.95:** `0.14729`

### D. Inference Speed

#### 1. Controlled Fair Benchmark on Kaggle Tesla T4 (Same Hardware)
Measured on **NVIDIA Tesla T4** (`PyTorch 2.11.0+cu130`, `Ultralytics 8.4.249`, `FP32`, `200` images, `imgsz=640`, `batch=1`, `20` warmup images, `3` repetitions; full files in `results/speed_benchmark_t4/`):

| Model | Mean Latency (ms) | Median Latency (ms) | FPS (from Mean) | Run 1 / Run 2 / Run 3 (ms) |
|---|---:|---:|---:|---|
| Baseline (`yolov8n.pt`) | `48.06` | `40.48` | `20.81` | `105.79` / `19.26` / `19.13` |
| Fine-tuned (`best.pt`) | `18.31` | `17.79` | `54.61` | `18.14` / `18.34` / `18.45` |

- **Outlier Note:** Baseline Run 1 (`105.79 ms`) was an outlier compared to Runs 2 and 3 (`19.26 ms`, `19.13 ms`). Run 1 is retained (not removed), and both mean and median are reported.
- **Comparison:** Across all 3 runs, the fine-tuned model shows a **`2.62×`** FPS difference (`54.61` vs `20.81`) and approximately **`61.9%`** lower mean latency (`18.31` vs `48.06 ms`). This difference is driven primarily by the Baseline Run 1 outlier — Runs 2–3 are very similar across both models, and **fine-tuning does not inherently make YOLOv8n faster**.
- Chart: `results/speed_benchmark_t4/t4_benchmark_comparison.png`.

#### 2. Historical Evaluation Timings (Different Hardware — Not Directly Comparable)
- **Baseline (Laptop CPU `i7-10610U`):** End-to-end `70.83 ± 12.26 ms` (`14.12 FPS`).
- **Fine-tuned Common-6 (Kaggle `Tesla T4`):** End-to-end `13.14 ± 8.56 ms` (`76.08 FPS`).
- **Fine-tuned 10-class (Kaggle `Tesla T4`):** Preprocess `0.53 ms`, Inference `4.20 ms`, Postprocess `1.49 ms`.

## 10. Baseline vs Fine-Tuned Comparison
Fine-tuning dramatically improves small-object recall (`0.0693` → `0.3871`), `mAP@0.5` (`0.0531` → `0.3100`), and `mAP@0.5:0.95` (`0.0277` → `0.1759`) across every Common-6 class, with the largest gains on `Car` (`+0.4702`), `Bus` (`+0.4382`), and `Truck` (`+0.2589`). Slight micro-precision decrease (`0.6571` → `0.6365`) reflects expected trade-offs when detecting far more crowded/tiny objects. See `results/baseline_vs_finetuned_comparison.png`.

## 11. Detection Visualizations
- `comparisons/comparison_{1..5}_*.png` & `comparison_index.csv`: Five matched `test-dev` images showing Baseline, Fine-Tuned, and Ground Truth side by side.
- `comparisons/confidence_comparison_5images.csv` & `.png`: Actual confidence-score comparisons across those five matched images.
- `results/finetuned_evaluation/test_dev_10class/`: Confusion matrices, P/R/PR/F1 curves (SVG), and validation batch previews.

## 12. Training Curves
Generated directly from the real 60-epoch training log (`results/training/training_results.csv`, all 6 loss columns present with `0` nulls):
- `results/training/train_vs_val_loss_curves.png` (dedicated Training vs Validation Loss figure: box, classification, and DFL losses with minimum-validation epoch markers).
- `results/training/training_curves.png` (combined train/val losses + validation precision, recall, `mAP@0.5`, and `mAP@0.5:0.95`).

### Controlled Fair Speed Benchmark (Completed on Kaggle Tesla T4)
Verified results from `results/speed_benchmark_t4/t4_benchmark_results.json`, `.csv`, and `t4_benchmark_comparison.png` are summarized in Section 9D above (`scripts/benchmark_t4_fair.py`).

## 13. Repository Structure
```text
ai375-visdrone-yolov8/
├── configs/                # VisDrone.yaml dataset config
├── datasets/README.md      # Dataset placement guide (full dataset excluded)
├── scripts/                # Conversion, validation, training, eval, plotting & webcam scripts
├── tests/                  # Evaluator unit audit tests
├── weights/                # yolov8n.pt, best.pt, last.pt
├── results/
│   ├── baseline/           # Baseline Common-6 metrics & visualizations
│   ├── benchmarks/         # Pretrained CPU inference benchmark
│   ├── dataset_preview/    # 5 GT previews & class distribution chart
│   ├── training/           # training_results.csv, training_args_reconstructed.yaml, training_curves.png
│   ├── finetuned_evaluation/  # 10-class metrics/SVGs & Common-6 results
│   ├── baseline_vs_finetuned_comparison.png
│   └── dataset_preparation_report.md
├── comparisons/            # 5 matched comparison PNGs, index CSV & confidence comparison
├── demo/                   # Supplementary test-image demo (VisDrone_20s_Demo.mp4)
├── reports/                # Final 6-page Word (.docx) & PDF (.pdf) reports
├── notebooks/              # Source/reference Kaggle notebook (no retained outputs)
├── requirements.txt
├── README.md
├── README.txt
└── .gitignore
```

## 14. Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# CPU-only laptop:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Or CUDA GPU workstation:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 15. Usage Instructions
```powershell
# Update configs/VisDrone.yaml path for your machine
python scripts/generate_visdrone_yaml.py --dataset-root path/to/datasets/VisDrone

# Validate dataset
python scripts/dataset_check.py

# Single-image inference with best.pt
python -c "from ultralytics import YOLO; YOLO('weights/best.pt').predict('path/to/image.jpg', imgsz=640, save=True)"
```

## 16. Reproducing Results
```powershell
# 1. Convert raw VisDrone annotations to YOLO format
python scripts/convert_visdrone.py

# 2. Run evaluator unit tests
python tests/test_evaluator_audit.py

# 3. Evaluate baseline and fine-tuned models on test-dev (Common-6)
python scripts/evaluate_common6.py --model-type coco --weights weights/yolov8n.pt --output-dir results/baseline
python scripts/evaluate_common6.py --model-type visdrone --weights weights/best.pt --output-dir results/finetuned_evaluation/test_dev_common6

# 4. Regenerate training curves & comparison charts
python scripts/plot_training_curves.py
python scripts/generate_comparison_charts.py
```

## 17. Demo Instructions
- **Supplementary offline test-image demo (included):** `demo/VisDrone_20s_Demo.mp4` (`63.30 MiB`, 1280×720, 15 FPS, 300 frames, 20.00 s) is a **supplementary test-image inference demonstration** — it is **NOT** a live webcam recording.
- **Genuine live camera demo (external USB camera, index `1`):**
  - Connect the external USB camera (index `1`; built-in laptop webcam is index `0`) in good daylight lighting.
  - Run with Python 3.10:
    ```powershell
    py -3.10 scripts\webcam_demo.py
    ```
  - Press **`r`** to record an 18-second clip (auto-named `demo/VisDrone_Live_Demo_Take1.mp4`, `Take2`, … so earlier takes are never overwritten), or **`q`** to quit.
  - Displays bounding boxes, class labels, confidence scores, live FPS, and elapsed/remaining recording time.
  - Google Drive demo folder: https://drive.google.com/drive/folders/1plPAhGjhY5F2dAZx9Cty4fXOq4KWa0oA?usp=sharing

## 18. Limitations
1. **Aerial-to-Webcam Domain Shift:** `best.pt` was trained exclusively on overhead VisDrone drone imagery; ground-level webcam footage may yield weak or missed detections.
2. **Common-6 vs Official 10-Class:** Common-6 excludes `van`, `tricycle`, and `awning-tricycle` from ground truth, counting predictions on those objects as false positives.
3. **Evaluator Implementation:** Local Common-6 evaluation uses Ultralytics `ap_per_class` (101-point interpolation) with explicit `>= 50%` ignore-region IoA filtering because `pycocotools`/`faster-coco-eval` were not installed locally.
4. **Notebook & Reconstructed Config:** `notebooks/YOLOv8_VisDrone_Complete_Kaggle_Notebook.ipynb` is **source/reference code** with `0` retained execution outputs; actual saved outputs live in `results/`, `comparisons/`, and `reports/`. `results/training/training_args_reconstructed.yaml` is reconstructed from verified logs (not the original Kaggle `args.yaml`).
5. **Cross-Hardware Speed Comparison:** Baseline speed (laptop CPU) and fine-tuned speed (Tesla T4 GPU) must not be compared as a direct model speedup.
6. **Live Webcam Recording:** `demo/VisDrone_Live_Demo.mp4` is still **pending**.

## 19. References
1. P. Zhu et al., *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI, 2021. DOI: `10.1109/TPAMI.2021.3119563`.
2. Ultralytics YOLOv8 Documentation: https://docs.ultralytics.com/models/yolov8
3. VisDrone Dataset: https://github.com/VisDrone/VisDrone-Dataset
