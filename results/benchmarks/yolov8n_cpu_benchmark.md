# YOLOv8n Pretrained CPU Benchmark Report

## Environment & Test Setup
- **OS:** `Windows-10-10.0.26300-SP0`
- **Python:** `3.10.11` (`C:\Users\amoiz\AppData\Local\Programs\Python\Python310\python.exe`)
- **PyTorch:** `2.11.0+cpu` (CUDA available: `False`)
- **Model Weights:** `weights\yolov8n.pt` (6.25 MB)
- **Test Image:** `bus.jpg` (`810x1080` pixels)
- **Inference Settings:** `imgsz=640`, `device="cpu"`
- **Protocol:** `5` warmup iterations, `20` timed iterations

## Timing Results (Distinguished)

| Metric | Value | FPS |
|---|---|---|
| **Model Initialization Time** (`YOLO("weights/yolov8n.pt")`) | `0.053 s` | N/A |
| **Pure Inference Latency** (forward pass average) | `59.69 ± 5.00 ms` | `16.75 FPS` |
| **End-to-End Prediction Time** (preprocess + inference + postprocess) | `62.75 ± 4.99 ms` | `15.94 FPS` |

### End-to-End Stage Breakdown (20-run average)
- **Preprocess:** `2.10 ms`
- **Inference:** `59.69 ms`
- **Postprocess (NMS):** `0.75 ms`

## Detections on `bus.jpg` (6 objects)

| # | Class (COCO ID) | Confidence | Bounding Box `[x1, y1, x2, y2]` |
|---|---|---|---|
| 1 | `bus` (`5`) | `0.8734` | `[22.9, 231.3, 805.0, 756.8]` |
| 2 | `person` (`0`) | `0.8657` | `[48.6, 398.6, 245.3, 902.7]` |
| 3 | `person` (`0`) | `0.8528` | `[669.5, 392.2, 809.7, 877.0]` |
| 4 | `person` (`0`) | `0.8252` | `[221.5, 405.8, 345.0, 857.5]` |
| 5 | `person` (`0`) | `0.2611` | `[0.0, 550.5, 63.0, 873.4]` |
| 6 | `stop sign` (`11`) | `0.2551` | `[0.1, 254.5, 32.6, 324.9]` |

## Output Artifacts
- **Annotated Image:** `results\benchmarks\yolov8n_cpu_detection.jpg`
