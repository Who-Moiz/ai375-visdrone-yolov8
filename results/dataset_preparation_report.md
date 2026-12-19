# Dataset Preparation Report — VisDrone2019-DET

**Project:** AI 375 – Computer Vision Assignment 2: Small Object Detection Using YOLOv8  
**Workspace:** `c:\Users\amoiz\Desktop\Computer Vision`  
**Dataset Root:** `c:\Users\amoiz\Desktop\Computer Vision\datasets\VisDrone`  

---

## 1. ZIP Archive Inspection (`C:\Users\amoiz\Downloads`)

| Split | ZIP Filename | Compressed Size | Est. Extracted Size | Total Files | Images | Raw Annotations | Top-Level Structure | Status |
|---|---|---|---|---|---|---|---|---|
| `train` | `VisDrone2019-DET-train.zip` | `1478.08 MB` | `1483.99 MB` (`1.45 GB`) | `12,942` | `6,471` | `6,471` | Nested `VisDrone2019-DET-train/{annotations,images}` | PASS |
| `val` | `VisDrone2019-DET-val.zip` | `77.86 MB` | `78.33 MB` (`0.08 GB`) | `1,097` (incl. `.DS_Store`) | `548` | `548` | Nested `VisDrone2019-DET-val/{annotations,images}` | PASS |
| `test-dev` | `VisDrone2019-DET-test-dev.zip` | `296.64 MB` | `298.29 MB` (`0.29 GB`) | `3,220` | `1,610` | `1,610` | Flat `{annotations,images}` | PASS |

- **Total Compressed Size:** `1852.58 MB` (~1.81 GB)
- **Total Estimated Extracted Size:** `1860.61 MB` (~1.82 GB)
- Original ZIP archives remain untouched in `C:\Users\amoiz\Downloads`.

---

## 2. Extraction Results

- **Script:** `scripts/extract_visdrone.py`
- **Status:** `PASS`
- **Extracted Counts:**
  - `datasets/VisDrone/train`: `12,942` files (`6,471` images + `6,471` annotations; nested `VisDrone2019-DET-train/` prefix stripped)
  - `datasets/VisDrone/val`: `1,096` files (`548` images + `548` annotations; `.DS_Store` skipped; nested `VisDrone2019-DET-val/` prefix stripped)
  - `datasets/VisDrone/test-dev`: `3,220` files (`1,610` images + `1,610` annotations)
- Path-traversal protection and no-overwrite checks passed.

---

## 3. Actual Image Counts & Dataset Validation (`scripts/dataset_check.py`)

| Split | Expected Images | Actual Images | Raw Annotations | YOLO Labels | Missing Labels | Missing Images | Empty Labels | Invalid Class IDs | Invalid YOLO Boxes | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `train` | `6,471` | `6,471` | `6,471` | `6,471` | `0` | `0` | `0` | `0` | `0` | PASS |
| `val` | `548` | `548` | `548` | `548` | `0` | `0` | `0` | `0` | `0` | PASS |
| `test-dev` | `1,610` | `1,610` | `1,610` | `1,610` | `0` | `0` | `0` | `0` | `0` | PASS |

- **Split Integrity (Filename Overlap):**
  - `train` vs `val`: `0` overlaps (`PASS`)
  - `train` vs `test-dev`: `0` overlaps (`PASS`)
  - `val` vs `test-dev`: `0` overlaps (`PASS`)

---

## 4. Annotation Conversion Results (`scripts/convert_visdrone.py`)

- **Pre-conversion Raw Annotation Audit:** Verified across all three splits that `score == 0` with `object_category in 1..10` occurred `0` times, and `score != 0` with `object_category == 0` occurred `0` times.
- **Mapping:** VisDrone categories `1..10` mapped to YOLO `0..9`; `0` (ignored regions) and `11` (others) skipped. Original `annotations/` preserved untouched; YOLO labels written to separate `labels/` directories.

| Split | Valid YOLO Boxes | Ignored Regions (`cat=0`) | Others Skipped (`cat=11`) | Invalid Raw Boxes | Clipped Boxes | Malformed Lines | Status |
|---|---|---|---|---|---|---|---|
| `train` | `343,204` | `8,813` | `1,532` | `1` | `0` | `0` | PASS (with 1 invalid raw box skipped) |
| `val` | `38,759` | `1,378` | `32` | `0` | `0` | `0` | PASS |
| `test-dev` | `75,102` | `2,180` | `265` | `0` | `0` | `0` | PASS |

---

## 5. Class Distribution (YOLO Converted Boxes)

| YOLO ID | Class Name | `train` | `val` | `test-dev` |
|---|---|---|---|---|
| `0` | `pedestrian` | `79,337` | `8,844` | `21,006` |
| `1` | `people` | `27,059` | `5,125` | `6,376` |
| `2` | `bicycle` | `10,480` | `1,287` | `1,302` |
| `3` | `car` | `144,866` | `14,064` | `28,074` |
| `4` | `van` | `24,956` | `1,975` | `5,771` |
| `5` | `truck` | `12,875` | `750` | `2,659` |
| `6` | `tricycle` | `4,812` | `1,045` | `530` |
| `7` | `awning-tricycle` | `3,246` | `532` | `599` |
| `8` | `bus` | `5,926` | `251` | `2,940` |
| `9` | `motor` | `29,647` | `4,886` | `5,845` |

- **Class Imbalance Note (`WARNING`):** Strong class imbalance exists in `train` (`car`: `144,866` vs `awning-tricycle`: `3,246`, a ~44.6× ratio).
- **Visualizations Generated (`results/dataset_preview/`):**
  - `sample_1_0000002_00005_d_0000014.png` (82 boxes)
  - `sample_2_0000084_01959_d_0000006.png` (76 boxes)
  - `sample_3_0000143_00281_d_0000049.png` (284 boxes)
  - `sample_4_0000180_00213_d_0000020.png` (12 boxes)
  - `sample_5_0000221_00001_d_0000001.png` (73 boxes)
  - `class_distribution.png`

---

## 6. YAML Validation (`configs/VisDrone.yaml`)

- **Check:** `ultralytics.data.utils.check_det_dataset('configs/VisDrone.yaml')`
- **Status:** `PASS` (after updating `path:` from relative `../datasets/VisDrone` to `C:/Users/amoiz/Desktop/Computer Vision/datasets/VisDrone`, because Ultralytics `settings.json` pointed `datasets_dir` to another folder).
- **Resolved Paths:**
  - `path`: `C:\Users\amoiz\Desktop\Computer Vision\datasets\VisDrone`
  - `train`: `...\train\images`
  - `val`: `...\val\images`
  - `test`: `...\test-dev\images`
  - `nc`: `10` (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`)

---

## 7. Disk Space Remaining

- **Before extraction:** `15.66 GB` free on `C:`
- **After extraction, conversion, and previews:** **`13.74 GB` free** (`223.47 GB` used) on `C:` — `PASS` (sufficient for evaluation outputs, plots, and model checkpoints; note that if you transfer the project to the university RTX 3070 PC, update `path:` in `configs/VisDrone.yaml`).

---

## 8. Overall Dataset Readiness Status

- **Dataset Preparation Status:** **`PASS`** — All three splits are extracted, verified, converted to YOLO format with original annotations preserved, and validated with Ultralytics `check_det_dataset`. Ready for baseline evaluation on laptop and full 60-epoch training on the university RTX 3070 PC.
