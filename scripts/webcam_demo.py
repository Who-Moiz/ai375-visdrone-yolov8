"""
Real-time webcam demonstration for the fine-tuned VisDrone YOLOv8n model (weights/best.pt).

Optimized for laptop CPU inference (Intel Core i7-10610U, Intel UHD Graphics, no CUDA).
Shows bounding boxes, class labels, confidence scores, and live FPS on screen.

Interactive mode (default):
  - Opens a live preview so you can position objects in front of the webcam.
  - Press 'r' to start recording a continuous 18-second video to demo/VisDrone_Live_Demo.mp4.
  - Press 'q' to quit early.

Auto-record mode:
  python scripts/webcam_demo.py --auto-record --duration 18
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Live webcam demo using fine-tuned YOLOv8n (best.pt).")
    parser.add_argument("--weights", type=Path, default=root / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=root / "demo" / "VisDrone_Live_Demo.mp4")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=416, help="Inference size (416 recommended for smooth CPU FPS; 640 also supported).")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--duration", type=float, default=18.0, help="Recording duration in seconds (15-20s recommended).")
    parser.add_argument("--auto-record", action="store_true", help="Start recording immediately without waiting for 'r' key.")
    parser.add_argument("--no-window", action="store_true", help="Run headless (no cv2.imshow window).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loading model: {args.weights} (device=cpu, imgsz={args.imgsz}, conf={args.conf})")
    model = YOLO(str(args.weights))

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}. Close other apps using the camera and retry.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ret, test_frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Webcam opened but failed to read a frame.")
    actual_h, actual_w = test_frame.shape[:2]
    print(f"Webcam ready: {actual_w}x{actual_h}")

    recording = args.auto_record
    rec_start_time = time.perf_counter() if recording else None
    writer = None
    recorded_frames = 0
    class_counts: Counter = Counter()
    fps_samples = []
    prev_time = time.perf_counter()

    if not args.auto_record and not args.no_window:
        print("Preview active. Position objects in front of the camera, then press 'r' to record or 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: failed to read frame from webcam.")
                break

            t0 = time.perf_counter()
            results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)
            res = results[0]
            annotated = res.plot()
            now = time.perf_counter()

            dt = max(now - prev_time, 1e-6)
            prev_time = now
            live_fps = 1.0 / dt
            fps_samples.append(live_fps)

            det_count = 0 if res.boxes is None else len(res.boxes)
            cv2.putText(
                annotated,
                f"FPS: {live_fps:.1f} | Dets: {det_count} | CPU imgsz={args.imgsz}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if recording:
                if writer is None:
                    target_fps = max(5.0, min(30.0, live_fps if len(fps_samples) > 2 else 10.0))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(args.output), fourcc, target_fps, (actual_w, actual_h))
                    rec_start_time = time.perf_counter()
                    print(f"Recording started -> {args.output} ({args.duration:.1f}s @ ~{target_fps:.1f} FPS)")

                elapsed = time.perf_counter() - rec_start_time
                cv2.putText(
                    annotated,
                    f"REC {elapsed:.1f}s / {args.duration:.0f}s",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
                recorded_frames += 1

                if res.boxes is not None and len(res.boxes) > 0:
                    for c in res.boxes.cls.tolist():
                        class_counts[res.names[int(c)]] += 1

                if elapsed >= args.duration:
                    print(f"Recording finished: {elapsed:.2f}s, {recorded_frames} frames.")
                    break
            else:
                cv2.putText(
                    annotated,
                    "PREVIEW: Press 'r' to record 18s | 'q' to quit",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            if not args.no_window:
                cv2.imshow("VisDrone YOLOv8n Live Demo (best.pt)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and not recording:
                    recording = True
            elif not recording:
                recording = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    if recorded_frames > 0:
        avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0
        print(f"Saved: {args.output} ({recorded_frames} frames, avg live FPS: {avg_fps:.2f})")
        print(f"Total detections across recorded frames: {dict(class_counts) if class_counts else 'None (0 detections)'}")
    else:
        print("No recording saved (exited before recording started).")


if __name__ == "__main__":
    main()
