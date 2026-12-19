# Common 6-Class Evaluation Report (VISDRONE)

- **Weights:** `/kaggle/working/visdrone_experiment/training/yolov8n_visdrone/weights/best.pt`
- **Split Evaluated:** `VisDrone2019-DET-test-dev` (`1610` images)
- **Settings:** `imgsz=640`, `iou=0.7`, `max_det=1000`, `conf_pr=0.25`, `conf_map=0.001`, `device=0`
- **Evaluator Note:** `pycocotools` / `faster-coco-eval` were not installed in the Python 3.10.11 environment; metrics were computed using Ultralytics `ap_per_class` (101-point COCO-style interpolation over IoU `0.50:0.05:0.95`) with greedy per-class IoU matching.
- **Ignore-Region Handling:** `2445` ignore regions (`category == 0` or `score == 0`) loaded from original VisDrone annotations; `18938` predictions with `>= 50%` area overlap were excluded prior to matching.
- **Limitation:** VisDrone `van`, `tricycle`, and `awning-tricycle` are excluded from Common-6 GT; predictions on those objects (e.g., `van` predicted as `car`/`truck`) count as False Positives in Common-6 evaluation.

## Overall Common-6 Metrics
| Metric | Value |
|---|---|
| **Precision (`conf=0.25`)** | `0.6365` |
| **Recall (`conf=0.25`)** | `0.3871` |
| **mAP@0.5** | `0.3100` |
| **mAP@0.5:0.95** | `0.1759` |

## Per-Class Results
| ID | Class | GT Boxes | Precision@0.25 | Recall@0.25 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| `0` | Person | `27382` | `0.5737` | `0.1745` | `0.2035` | `0.0757` |
| `1` | Bicycle | `1302` | `0.3386` | `0.0330` | `0.0370` | `0.0153` |
| `2` | Car | `28074` | `0.6815` | `0.6472` | `0.6489` | `0.3915` |
| `3` | Truck | `2659` | `0.4489` | `0.3483` | `0.2995` | `0.1876` |
| `4` | Bus | `2940` | `0.6628` | `0.4452` | `0.4554` | `0.3043` |
| `5` | Motorcycle | `5845` | `0.5063` | `0.2009` | `0.2155` | `0.0812` |

## Inference Speed (`0`)
- **Model Init Time:** `0.0443 s`
- **Preprocess Mean:** `1.68 ms`
- **Inference Mean ± Std:** `9.37 ± 8.53 ms` (`106.78 FPS`)
- **Postprocess Mean:** `1.57 ms`
- **End-to-End Mean ± Std:** `13.14 ± 8.56 ms` (`76.08 FPS`)

## Visualizations (`visualizations/`)
- `vis_1_9999938_00000_d_0000207.png`
- `vis_2_0000078_03171_d_0000009.png`
- `vis_3_9999938_00000_d_0000247.png`
- `vis_4_9999938_00000_d_0000285.png`
- `vis_5_9999952_00000_d_0000240.png`
