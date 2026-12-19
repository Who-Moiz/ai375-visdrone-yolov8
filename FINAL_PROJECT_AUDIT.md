# Final Pre-Publish Audit Report — AI 375 Assignment 2

**Project:** Small Object Detection Using YOLOv8 – Baseline vs Fine-Tuned Model (VisDrone2019-DET)  
**Workspace:** `C:\Users\amoiz\Desktop\Computer Vision`  
**Audit Date:** 2026-12-20  
**Git Status:** **On hold — NOT staged, NOT committed, NOT pushed.**

---

## 1. Pre-Publish Corrections Completed

1. **Outdated documentation archived locally:** Moved `preflight_report.md`, `GPU_TRAINING_INSTRUCTIONS.md`, `README.md.bak`, and `yolov8_visdrone_manifest.txt` into `_local_archive/` and excluded them in `.gitignore`. `README.md` and `README.txt` are now the primary documentation.
2. **Reconstructed training metadata added:** Created `results/training/training_args_reconstructed.yaml` using only verified values (`epochs=60`, `batch=8`, `imgsz=640`, `optimizer=AdamW`, `lr0=0.001`, `patience=15`, `seed=42`, `device=0`, `workers=2`, `max_det=1000`, splits `6471/548/1610`). Explicitly marked as reconstructed from the saved training log, **not** the original Kaggle `args.yaml`.
3. **Full 10-class evaluation summary added:** Created `results/finetuned_evaluation/test_dev_10class/metrics_summary.json` recording the exact `1,610` images, `75,102` instances, precision (`0.3906622403443575`), recall (`0.29340117426584256`), Ultralytics `mAP50` (`0.2658723144198858`), `mAP50-95` (`0.14728580644288486`), T4 timings (`0.5279 / 4.1968 / 1.4923 ms`), and separate `faster-coco-eval` `AP50` (`0.264`).
4. **Report figure audit (no duplicates, preserved 6-page limit):**
   - `reports/AI375_VisDrone_YOLOv8_Final_Report_Updated.docx` & `.pdf` verified: **6 pages**, **Times New Roman**, **pure black (`#000000`)**.
   - Embedded media (`10` images) already includes **all 5 matched comparison PNGs** (`image6..10.png`), **Common-6 aggregate & per-class figures** (Figures 1–2, matching `results/baseline_vs_finetuned_comparison.png`), **10-class mAP** (Figure 3), **training losses** (Figure 4), and **validation mAP** (Figure 5).
   - **Standalone upgrades retained without overflowing past 6 pages:**
     - `results/training/training_curves.png` adds **real validation loss curves** (`val/box_loss`, `val/cls_loss`, `val/dfl_loss`) directly from `training_results.csv`.
     - `comparisons/confidence_comparison_5images.png` & `.csv` provide standalone real confidence-score comparisons across the 5 matched images.
   - *(When inserting the live GitHub URL after publishing, `confidence_comparison_5images.png` can optionally be added if layout stays within 6 pages.)*
5. **Notebook reproducibility review:**
   - `notebooks/YOLOv8_VisDrone_Complete_Kaggle_Notebook.ipynb` contains `14` code cells with `0` retained execution outputs.
   - Clearly documented in `README.md` and `README.txt` as **source/reference code**, while all retained experimental evidence is preserved in `scripts/`, `results/training/training_results.csv`, `results/training/training_curves.png`, `results/baseline/`, `results/finetuned_evaluation/`, `comparisons/`, and `reports/`.

---

## 2. Final Counts, Sizes & GitHub Warnings

- **Final repository file count:** **`87`** files (`FINAL_PROJECT_FILE_MANIFEST.csv`).
- **Estimated GitHub repository size:** **`117.81 MB`**.
- **Model & video file sizes:**
  - `weights/yolov8n.pt`: `6.25 MiB` (`6,549,796 B`)
  - `weights/best.pt`: `6.19 MiB` (`6,488,682 B`)
  - `weights/last.pt`: `6.19 MiB` (`6,488,682 B`)
  - `demo/VisDrone_20s_Demo.mp4`: **`63.30 MiB`** (`66,377,224 B`)
- **GitHub Upload Warnings:**
  - **`demo/VisDrone_20s_Demo.mp4` (`63.30 MiB`)** exceeds GitHub's `50 MiB` advisory warning, but is well under the `100 MiB` hard file-size limit. It will push successfully.
  - No files approach or exceed `100 MiB`.

---

## 3. Remaining Pending Items & Reproducibility Limitations

- **Pending:**
  1. Genuine live 15–20 s webcam demo (`demo/VisDrone_Live_Demo.mp4`) — run `scripts\webcam_demo.py` (press **`r`**).
  2. Live GitHub URL added to `reports/AI375_VisDrone_YOLOv8_Final_Report_Updated.docx` & `.pdf` after publishing.
- **Documented Limitations:**
  - Kaggle's original `args.yaml` is unavailable; `training_args_reconstructed.yaml` is reconstructed from verified logs.
  - Kaggle notebook has `0` retained execution outputs (included as source/reference code).
  - Baseline speed (laptop CPU `i7-10610U`) and fine-tuned speed (Kaggle `Tesla T4`) are **not** directly comparable.
  - Minor 1–2 detection count variance on the 5 matched images between laptop CPU (`torch 2.11.0+cpu`, `ultralytics 8.4.46`) and Kaggle T4 (`torch 2.11.0+cu130`, `ultralytics 8.4.249`).
  - `configs/VisDrone.yaml` uses the local Windows path; users reproducing elsewhere should run `python scripts/generate_visdrone_yaml.py`.
