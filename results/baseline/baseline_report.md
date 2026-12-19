# Common 6-Class Evaluation Report (COCO)

- **Weights:** `weights\yolov8n.pt`
- **Split Evaluated:** `test-dev` (`1610` images)
- **Settings:** `imgsz=640`, `iou=0.7`, `max_det=1000`, `conf_pr=0.25`, `conf_map=0.001`, `device=cpu`
- **Evaluator Note:** `pycocotools` / `faster-coco-eval` were not installed in the Python 3.10.11 environment; metrics were computed using Ultralytics `ap_per_class` (101-point COCO-style interpolation over IoU `0.50:0.05:0.95`) with greedy per-class IoU matching.
- **Ignore-Region Handling:** `2445` ignore regions (`category == 0` or `score == 0`) loaded from original VisDrone annotations; `5792` predictions with `>= 50%` area overlap were excluded prior to matching.
- **Limitation:** VisDrone `van`, `tricycle`, and `awning-tricycle` are excluded from Common-6 GT; predictions on those objects (e.g., `van` predicted as `car`/`truck`) count as False Positives in Common-6 evaluation.

## Overall Common-6 Metrics
| Metric | Value |
|---|---|
| **Precision (`conf=0.25`)** | `0.6571` |
| **Recall (`conf=0.25`)** | `0.0693` |
| **mAP@0.5** | `0.0531` |
| **mAP@0.5:0.95** | `0.0277` |

## Per-Class Results
| ID | Class | GT Boxes | Precision@0.25 | Recall@0.25 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| `0` | Person | `27382` | `0.7673` | `0.0401` | `0.0746` | `0.0300` |
| `1` | Bicycle | `1302` | `0.0000` | `0.0000` | `0.0009` | `0.0003` |
| `2` | Car | `28074` | `0.6676` | `0.1237` | `0.1787` | `0.0977` |
| `3` | Truck | `2659` | `0.3064` | `0.0342` | `0.0406` | `0.0225` |
| `4` | Bus | `2940` | `0.2314` | `0.0180` | `0.0172` | `0.0129` |
| `5` | Motorcycle | `5845` | `0.3939` | `0.0022` | `0.0067` | `0.0026` |

## Inference Speed (`cpu`)
- **Model Init Time:** `0.0759 s`
- **Preprocess Mean:** `2.39 ms`
- **Inference Mean ± Std:** `66.11 ± 10.86 ms` (`15.13 FPS`)
- **Postprocess Mean:** `1.82 ms`
- **End-to-End Mean ± Std:** `70.83 ± 12.26 ms` (`14.12 FPS`)

## Visualizations (`visualizations/`)
- `vis_1_9999938_00000_d_0000207.png`
- `vis_2_0000078_03171_d_0000009.png`
- `vis_3_9999938_00000_d_0000247.png`
- `vis_4_9999938_00000_d_0000285.png`
- `vis_5_9999952_00000_d_0000240.png`
