"""
Benchmark pretrained YOLOv8n (yolov8n.pt) on CPU at 640x640 resolution.

Measures:
- Model initialization / load time
- Pure inference latency (model forward pass from Ultralytics speed dict)
- End-to-end prediction time (preprocess + inference + postprocess)
- FPS for both pure inference and end-to-end prediction
- Saves annotated detection image and markdown benchmark report
"""

import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.downloads import attempt_download_asset


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    weights_dir = project_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "yolov8n.pt"

    results_dir = project_root / "results" / "benchmarks"
    results_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = results_dir / "yolov8n_cpu_detection.jpg"
    report_path = results_dir / "yolov8n_cpu_benchmark.md"

    # 1. Ensure official pretrained yolov8n.pt is present in weights/
    if not weights_path.exists():
        print(f"Downloading official yolov8n.pt to {weights_path}...")
        downloaded = Path(attempt_download_asset("yolov8n.pt"))
        if downloaded.resolve() != weights_path.resolve() and downloaded.exists():
            shutil.move(str(downloaded), str(weights_path))
    else:
        print(f"Using existing weights: {weights_path}")

    # 2. Obtain actual test image (Ultralytics official bus.jpg)
    test_image_src = Path(ASSETS) / "bus.jpg"
    if not test_image_src.exists():
        raise FileNotFoundError(f"Test image not found: {test_image_src}")
    img = cv2.imread(str(test_image_src))
    if img is None:
        raise RuntimeError(f"Failed to read test image: {test_image_src}")
    h, w = img.shape[:2]

    # 3. Measure model initialization / load time
    t0 = time.perf_counter()
    model = YOLO(str(weights_path))
    init_time_s = time.perf_counter() - t0

    # 4. Warmup iterations (5)
    warmup_iters = 5
    for _ in range(warmup_iters):
        _ = model.predict(img, imgsz=640, device="cpu", verbose=False)

    # 5. Timed iterations (20)
    timed_iters = 20
    e2e_ms_list = []
    infer_ms_list = []
    pre_ms_list = []
    post_ms_list = []
    last_result = None

    for _ in range(timed_iters):
        t_start = time.perf_counter()
        results = model.predict(img, imgsz=640, device="cpu", verbose=False)
        t_end = time.perf_counter()

        res = results[0]
        last_result = res
        e2e_ms_list.append((t_end - t_start) * 1000.0)
        pre_ms_list.append(float(res.speed["preprocess"]))
        infer_ms_list.append(float(res.speed["inference"]))
        post_ms_list.append(float(res.speed["postprocess"]))

    # 6. Save annotated detection image
    annotated_img = last_result.plot()
    cv2.imwrite(str(annotated_path), annotated_img)

    # 7. Extract detections
    detections = []
    if last_result.boxes is not None and len(last_result.boxes) > 0:
        for box in last_result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            cls_name = last_result.names.get(cls_id, str(cls_id))
            xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            detections.append((cls_id, cls_name, conf, xyxy))

    avg_e2e_ms = statistics.mean(e2e_ms_list)
    std_e2e_ms = statistics.stdev(e2e_ms_list)
    avg_infer_ms = statistics.mean(infer_ms_list)
    std_infer_ms = statistics.stdev(infer_ms_list)
    avg_pre_ms = statistics.mean(pre_ms_list)
    avg_post_ms = statistics.mean(post_ms_list)

    infer_fps = 1000.0 / avg_infer_ms
    e2e_fps = 1000.0 / avg_e2e_ms

    # Print summary
    print(f"Weights: {weights_path} ({weights_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Test image: {test_image_src.name} ({w}x{h})")
    print(f"Model initialization time: {init_time_s:.3f} s")
    print(f"Pure inference (avg over {timed_iters}): {avg_infer_ms:.2f} +/- {std_infer_ms:.2f} ms ({infer_fps:.2f} FPS)")
    print(f"End-to-end prediction (avg over {timed_iters}): {avg_e2e_ms:.2f} +/- {std_e2e_ms:.2f} ms ({e2e_fps:.2f} FPS)")
    print(f"  Breakdown -> preprocess: {avg_pre_ms:.2f} ms, inference: {avg_infer_ms:.2f} ms, postprocess: {avg_post_ms:.2f} ms")
    print(f"Detections ({len(detections)}):")
    for cls_id, cls_name, conf, xyxy in detections:
        print(f"  - {cls_name} (id={cls_id}): conf={conf:.4f}, box={xyxy}")
    print(f"Annotated image saved to: {annotated_path}")

    # 8. Write markdown report
    det_rows = "\n".join(
        f"| {i+1} | `{cls_name}` (`{cls_id}`) | `{conf:.4f}` | `{xyxy}` |"
        for i, (cls_id, cls_name, conf, xyxy) in enumerate(detections)
    )
    report_md = f"""# YOLOv8n Pretrained CPU Benchmark Report

## Environment & Test Setup
- **OS:** `{platform.platform()}`
- **Python:** `{sys.version.split()[0]}` (`{sys.executable}`)
- **PyTorch:** `{torch.__version__}` (CUDA available: `{torch.cuda.is_available()}`)
- **Model Weights:** `{weights_path.relative_to(project_root)}` ({weights_path.stat().st_size / (1024*1024):.2f} MB)
- **Test Image:** `{test_image_src.name}` (`{w}x{h}` pixels)
- **Inference Settings:** `imgsz=640`, `device="cpu"`
- **Protocol:** `{warmup_iters}` warmup iterations, `{timed_iters}` timed iterations

## Timing Results (Distinguished)

| Metric | Value | FPS |
|---|---|---|
| **Model Initialization Time** (`YOLO("weights/yolov8n.pt")`) | `{init_time_s:.3f} s` | N/A |
| **Pure Inference Latency** (forward pass average) | `{avg_infer_ms:.2f} ± {std_infer_ms:.2f} ms` | `{infer_fps:.2f} FPS` |
| **End-to-End Prediction Time** (preprocess + inference + postprocess) | `{avg_e2e_ms:.2f} ± {std_e2e_ms:.2f} ms` | `{e2e_fps:.2f} FPS` |

### End-to-End Stage Breakdown (20-run average)
- **Preprocess:** `{avg_pre_ms:.2f} ms`
- **Inference:** `{avg_infer_ms:.2f} ms`
- **Postprocess (NMS):** `{avg_post_ms:.2f} ms`

## Detections on `{test_image_src.name}` ({len(detections)} objects)

| # | Class (COCO ID) | Confidence | Bounding Box `[x1, y1, x2, y2]` |
|---|---|---|---|
{det_rows}

## Output Artifacts
- **Annotated Image:** `{annotated_path.relative_to(project_root)}`
"""
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Benchmark report saved to: {report_path}")


if __name__ == "__main__":
    main()
