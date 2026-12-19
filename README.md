# AI 375 – Computer Vision Assignment 2: Small Object Detection Using YOLOv8 (Baseline vs Fine-Tuned)

## 1. Project Overview & Objective
This project evaluates **YOLOv8n (Nano)** on the **VisDrone2019-DET** aerial small-object detection benchmark, comparing the original COCO-pretrained baseline model (`weights/yolov8n.pt`) against a model fine-tuned on VisDrone2019-DET (`weights/best.pt`).

---

## 2. Dataset Information & Preprocessing
- **Dataset:** VisDrone2019-DET (10 target classes: `0: pedestrian`, `1: people`, `2: bicycle`, `3: car`, `4: van`, `5: truck`, `6: tricycle`, `7: awning-tricycle`, `8: bus`, `9: motor`)
- **Splits:**
  - **Training:** `6,471` images (`343,204` valid YOLO boxes)
  - **Validation:** `548` images (`38,759` valid YOLO boxes)
  - **Test-dev:** `1,610` images (`75,102` valid YOLO boxes) — strictly excluded from training and model selection
- **Annotation Conversion (`scripts/convert_visdrone.py`):**
  - Converts original VisDrone pixel annotations (`<left>,<top>,<width>,<height>,<score>,<category>,<truncation>,<occlusion>`) into normalized YOLO format (`class_id x_center y_center width height`) inside separate `labels/` directories.
  - Original `annotations/` files are preserved untouched.
  - Categories `0` (ignored regions) and `11` (others) are skipped during YOLO conversion.
- **Ignore-Region Handling (Common-6 Evaluation):**
  - VisDrone annotations with `category == 0` or `score == 0` are treated as ignore regions (`2,445` regions on `test-dev`).
  - Any prediction with **>= 50%** of its area covered by an ignore region is excluded prior to TP/FP matching (`5,792` baseline predictions excluded; `18,938` fine-tuned predictions excluded).
- **Common-6 Mapping (Fair Baseline vs Fine-Tuned Comparison):**
  - `0 Person` ← VisDrone `pedestrian` (1) + `people` (2) | COCO `person`
  - `1 Bicycle` ← VisDrone `bicycle` (3) | COCO `bicycle`
  - `2 Car` ← VisDrone `car` (4) | COCO `car`
  - `3 Truck` ← VisDrone `truck` (6) | COCO `truck`
  - `4 Bus` ← VisDrone `bus` (9) | COCO `bus`
  - `5 Motorcycle` ← VisDrone `motor` (10) | COCO `motorcycle`
  - Excluded from Common-6 ground truth: `van`, `tricycle`, `awning-tricycle`.

---

## 3. Models & Training Configuration

- **Baseline Model:** Pretrained COCO `yolov8n.pt` (80 classes, unmodified).
- **Fine-Tuned Model:** `yolov8n.pt` fine-tuned on VisDrone2019-DET (`weights/best.pt`).

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 60 |
| Batch size | 8 |
| Image size | 640 |
| Optimizer | AdamW |
| Learning rate (`lr0`) | 0.001 |
| Patience | 15 |
| Random seed | 42 |
| Training images | 6,471 |
| Validation images | 548 |
| Test-dev images | 1,610 |
| Training GPU | Tesla T4 |

### Environments
- **Training Environment (Kaggle GPU):**
  - Python `3.13.16`
  - PyTorch `2.11.0+cu130` (CUDA enabled)
  - Ultralytics `8.4.249`
  - GPU: `Tesla T4`
- **Local Laptop Environment (CPU Inspection, Baseline Evaluation & Webcam Demo):**
  - OS: Windows 11 Pro (64-bit)
  - CPU: `Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz` (4 cores / 4 logical processors)
  - RAM: 16 GB
  - GPU: Intel UHD Graphics (no NVIDIA CUDA GPU)
  - Python `3.10.11`, PyTorch `2.11.0+cpu`, Ultralytics `8.4.46`, OpenCV `5.1.0`, NumPy `2.2.6`, Pandas `2.3.3`, Matplotlib `3.10.8`

---

## 4. Actual Experimental Results (`test-dev`, 1,610 images)

### A. Common-6 Baseline vs Fine-Tuned Comparison
Both models were evaluated on the exact same `1,610` VisDrone `test-dev` images using `scripts/evaluate_common6.py` (`imgsz=640`, `iou=0.70`, `max_det=1000`, `conf_pr=0.25`, `conf_map=0.001`).

| Metric | Baseline (`yolov8n.pt`) | Fine-tuned (`best.pt`) |
|---|---:|---:|
| Precision (`conf=0.25`) | `0.6571` | `0.6365` |
| Recall (`conf=0.25`) | `0.0693` | `0.3871` |
| mAP50 | `0.0531` | `0.3100` |
| mAP50-95 | `0.0277` | `0.1759` |

#### Per-Class Common-6 mAP50
| Class | Baseline | Fine-tuned |
|---|---:|---:|
| Person | `0.0746` | `0.2035` |
| Bicycle | `0.0009` | `0.0370` |
| Car | `0.1787` | `0.6489` |
| Truck | `0.0406` | `0.2995` |
| Bus | `0.0172` | `0.4554` |
| Motorcycle | `0.0067` | `0.2155` |

### B. Fine-Tuned Model Full 10-Class Evaluation (`test-dev`)
*(Distinct from the custom Common-6 evaluation above; includes `van`, `tricycle`, and `awning-tricycle`. Recorded in `results/finetuned_evaluation/test_dev_10class/metrics_summary.json`.)*

- **Images / Instances:** `1,610` images / `75,102` instances
- **Precision:** `0.39066`
- **Recall:** `0.29340`
- **Ultralytics mAP50:** `0.26587` *(note: separate `faster-coco-eval` reported AP50: `0.264`)*
- **mAP50-95:** `0.14729`

### C. Inference Speed Notes (Different Hardware)
- **Baseline (Laptop CPU `i7-10610U`):** End-to-end `70.83 ± 12.26 ms` (`14.12 FPS`).
- **Fine-tuned Common-6 (Kaggle `Tesla T4`):** End-to-end `13.14 ± 8.56 ms` (`76.08 FPS`).
- **Fine-tuned 10-class (Kaggle `Tesla T4`):** Preprocess `0.53 ms`, Inference `4.20 ms`, Postprocess `1.49 ms`.
- **Important:** Do **not** treat these as a direct hardware-normalized speed improvement because baseline speed was measured on a laptop CPU while fine-tuned evaluation speed was measured on a Tesla T4 GPU.

---

## 5. Repository Structure

```text
ai375-visdrone-yolov8/
├── configs/           # VisDrone.yaml dataset configuration
├── scripts/           # Conversion, validation, training, evaluation, plotting & webcam demo scripts
├── tests/             # Unit tests for Common-6 evaluator (test_evaluator_audit.py)
├── weights/           # yolov8n.pt (baseline), best.pt (fine-tuned), last.pt
├── results/
│   ├── baseline/      # Baseline Common-6 evaluation outputs & visualizations
│   ├── benchmarks/    # Pretrained CPU inference benchmark
│   ├── training/      # Real 60-epoch training_results.csv & regenerated training_curves.png
│   └── finetuned_evaluation/  # 10-class curves/confusion matrix & Common-6 evaluation outputs
├── comparisons/       # 5 matched Baseline vs Fine-Tuned vs Ground-Truth images + index CSV
├── demo/              # Supplementary test-image video (VisDrone_20s_Demo.mp4) & live webcam recording
├── reports/           # Final Word (.docx) and PDF (.pdf) reports
├── notebooks/         # Executed Kaggle training/evaluation notebook
├── requirements.txt
├── README.md
├── README.txt
└── .gitignore
```

---

## 6. Installation & Usage

### Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# For CPU-only laptop:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Or for CUDA GPU:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Run Common-6 Evaluation
```powershell
# Baseline COCO model:
python scripts/evaluate_common6.py --model-type coco --weights weights/yolov8n.pt --output-dir results/baseline
# Fine-tuned VisDrone model:
python scripts/evaluate_common6.py --model-type visdrone --weights weights/best.pt --output-dir results/finetuned_evaluation/test_dev_common6
```

### Run Inference on an Image
```powershell
python -c "from ultralytics import YOLO; YOLO('weights/best.pt').predict('path/to/image.jpg', imgsz=640, save=True)"
```

### Run Live Webcam Demo (`weights/best.pt`, CPU)
```powershell
python scripts/webcam_demo.py
```
- A live preview opens first so you can position objects in front of the camera.
- Press **`r`** to record an 18-second continuous clip to `demo/VisDrone_Live_Demo.mp4`.
- Press **`q`** to quit.

### Regenerate Training Curves from `training_results.csv`
```powershell
python scripts/plot_training_curves.py
```

---

## 7. Limitations & Reproducibility Notes
1. **Domain Shift (Webcam vs Aerial):** `best.pt` was trained exclusively on overhead/aerial VisDrone drone footage. Ordinary ground-level webcam scenes may produce weak or missed detections.
2. **Custom Common-6 vs Official 10-Class:** Common-6 excludes `van`, `tricycle`, and `awning-tricycle` from ground truth, so predictions on those objects (e.g., `van` predicted as `car`/`truck`) count as false positives in Common-6.
3. **Evaluator Implementation:** `pycocotools`/`faster-coco-eval` were unavailable during local evaluation, so `scripts/evaluate_common6.py` uses Ultralytics `ap_per_class` (101-point COCO-style interpolation over IoU `0.50:0.05:0.95`) with greedy per-class matching and explicit `>= 50%` ignore-region IoA filtering. In the full 10-class Kaggle evaluation, Ultralytics `mAP50` (`0.26587`) and separate `faster-coco-eval` `AP50` (`0.264`) are both documented in `metrics_summary.json`.
4. **Reconstructed Training Config:** Because Kaggle's original `args.yaml` was not included in the downloaded archive, `results/training/training_args_reconstructed.yaml` documents the verified training hyperparameters reconstructed from `results/training/training_results.csv` and the run configuration. It is explicitly labeled as reconstructed, not the original file.
5. **Notebook Source Reference:** `notebooks/YOLOv8_VisDrone_Complete_Kaggle_Notebook.ipynb` contains `14` code cells with `0` retained execution outputs and is included as **source/reference code**. All retained experimental evidence (metrics JSON/CSV, 60-epoch training CSV, real training/validation loss curves, 10-class SVGs/confusion matrices, 5 matched comparison images, confidence comparison CSV/chart, and final reports) is preserved in `results/`, `comparisons/`, and `reports/`.
6. **Hardware Speed Comparison:** Baseline and fine-tuned speeds were recorded on different hardware (laptop CPU vs Tesla T4 GPU) and must not be compared as a direct speed improvement.
7. **Demonstration Videos:** `demo/VisDrone_20s_Demo.mp4` (`63.30 MiB`, 1280×720, 15 FPS, 20 s) is a **supplementary test-image inference demonstration** (not a live webcam recording). The genuine live webcam recording (`demo/VisDrone_Live_Demo.mp4`) is **PENDING** and can be recorded locally via `python scripts/webcam_demo.py`.
8. **Reproducibility:** Fixed random seed `42` was used during training. Minor nondeterminism may still arise across different CUDA/PyTorch/Ultralytics minor versions (e.g., 1–2 box count variance on CPU vs Tesla T4 on the 5 matched images).
