# Project Audit Inventory — AI 375 Assignment 2 (Final Pre-Publish)

**Workspace:** `C:\Users\amoiz\Desktop\Computer Vision`  
**Audit Date:** 2026-12-20  
**Machine-Readable Manifest:** `FINAL_PROJECT_FILE_MANIFEST.csv` (`87` files; estimated GitHub repository size **`117.81 MB`**)

---

## 1. Model Checkpoints & Video Assets

| File | Size (bytes / MiB) | Status | GitHub Category | Purpose |
|---|---:|---|---|---|
| `weights/yolov8n.pt` | `6,549,796 B` (`6.25 MiB`) | PASS | A-REQUIRED | Original pretrained COCO baseline (80 classes, 23 layers, 3,157,200 params) |
| `weights/best.pt` | `6,488,682 B` (`6.19 MiB`) | PASS | A-REQUIRED | Fine-tuned VisDrone checkpoint (10 classes, 23 layers, 3,140,190 params; best epoch 59) |
| `weights/last.pt` | `6,488,682 B` (`6.19 MiB`) | PASS | B-USEFUL | Final epoch-60 checkpoint (distinct from `best.pt`) |
| `demo/VisDrone_20s_Demo.mp4` | `66,377,224 B` (`63.30 MiB`) | PASS | B-USEFUL | Supplementary 20 s test-image demo (1280×720, 15 FPS, 300 frames; authorized) |
| `demo/VisDrone_Live_Demo.mp4` | Not yet recorded | **PENDING** | A-REQUIRED (once recorded) | Genuine 15–20 s live webcam demo |

---

## 2. Newly Added Reproducibility Metadata

- `results/training/training_args_reconstructed.yaml` — Reconstructed from the verified 60-epoch training log and run configuration (**explicitly labeled as reconstructed, NOT the original Kaggle `args.yaml`**).
- `results/finetuned_evaluation/test_dev_10class/metrics_summary.json` — Actual full 10-class `test-dev` evaluation output (`1,610` images, `75,102` instances, Ultralytics `mAP50=0.2658723`, separate `faster-coco-eval` `AP50=0.264`, `mAP50-95=0.1472858`, T4 timings).

---

## 3. Archived / Excluded Items (Not Published to GitHub)

| Path | Location / Action | Reason |
|---|---|---|
| `_local_archive/preflight_report.md` | Moved locally & ignored | Outdated pre-dataset/pre-training report |
| `_local_archive/GPU_TRAINING_INSTRUCTIONS.md` | Moved locally & ignored | Completed pre-training transfer instructions |
| `_local_archive/README.md.bak` | Moved locally & ignored | Superseded README backup |
| `_local_archive/yolov8_visdrone_manifest.txt` | Moved locally & ignored | Obsolete pre-training ZIP manifest |
| `datasets/VisDrone/` | Preserved locally & ignored | Full 1.85 GB dataset (reproducible via scripts) |
| `results/baseline/predictions.json` | Preserved locally & ignored | Large raw baseline prediction dump (`6.59 MB`) |
| `yolov8_visdrone_project.zip` | Preserved locally & ignored | Old pre-training Kaggle upload ZIP (`12.46 MB`) |
| `scripts/__pycache__/`, `tests/__pycache__/` | Removed | Regenerable bytecode caches |
