"""
Real-time webcam demonstration for the fine-tuned VisDrone YOLOv8n model (weights/best.pt).

Optimized for laptop CPU inference (Intel Core i7-10610U, Intel UHD Graphics, no CUDA).
Default camera index: 1 (external USB camera; built-in webcam is index 0).

Features:
- Bounding boxes, class labels, confidence scores, and live FPS overlay on screen.
- Never overwrites earlier recordings: auto-generates unique take filenames
  (demo/VisDrone_Live_Demo_Take1.mp4, Take2, ...) unless --output is explicitly specified.
- Interactive mode (default): preview first, press 'r' to record 18 seconds, 'q' to quit.
- Post-recording verification of file size, duration, resolution, frame count, and readability.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def next_unique_take_path(demo_dir: Path, prefix: str = "VisDrone_Live_Demo_Take") -> Path:
    idx = 1
    while True:
        candidate = demo_dir / f"{prefix}{idx}.mp4"
        if not candidate.exists():
            return candidate
        idx += 1


def verify_recorded_video(video_path: Path) -> None:
    if not video_path.is_file() or video_path.stat().st_size == 0:
        print(f"[FAIL] Video file is missing or empty: {video_path}")
        return
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, _ = cap.read()
    cap.release()
    dur = fc / fps if fps > 0 else 0.0
    status = "PASS" if (ret and fc > 0 and dur >= 15.0) else "WARNING"
    print(f"[{status}] Verified video: {video_path}")
    print(f"       Size: {video_path.stat().st_size / (1024*1024):.2f} MiB | {w}x{h} | {fps:.2f} FPS | {fc} frames | {dur:.2f} s | readable={ret}")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Live webcam demo using fine-tuned YOLOv8n (best.pt).")
    parser.add_argument("--weights", type=Path, default=root / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=None, help="Optional explicit output MP4 path. Defaults to next unique Take filename in demo/.")
    parser.add_argument("--camera", type=int, default=1, help="Camera index (default: 1 = external USB camera; 0 = built-in laptop webcam).")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=416, help="Inference size (416 recommended for smooth CPU FPS; 640 also supported).")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--duration", type=float, default=18.0, help="Recording duration in seconds (15-20s required).")
    parser.add_argument("--auto-record", action="store_true", help="Start recording immediately without waiting for 'r' key.")
    parser.add_argument("--no-window", action="store_true", help="Run headless (no cv2.imshow window).")
    return parser.parse_args()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")

    demo_dir = root / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output if args.output is not None else next_unique_take_path(demo_dir)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing recording: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.weights} (device=cpu, imgsz={args.imgsz}, conf={args.conf})")
    model = YOLO(str(args.weights))

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}. Check USB connection and close other camera apps.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ret, test_frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Camera index {args.camera} opened but failed to read a frame.")
    actual_h, actual_w = test_frame.shape[:2]
    print(f"Camera {args.camera} ready: {actual_w}x{actual_h} | Next recording target: {output_path.name}")

    recording = args.auto_record
    rec_start_time = None
    writer = None
    recorded_frames = 0
    class_counts: Counter = Counter()
    fps_samples = []
    prev_time = time.perf_counter()

    if not args.auto_record and not args.no_window:
        print(f"Preview active. Press 'r' to record {args.duration:.0f}s to {output_path.name}, or 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: failed to read frame from camera.")
                break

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
                f"FPS: {live_fps:.1f} | Dets: {det_count} | Cam {args.camera} | imgsz={args.imgsz}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if recording:
                if writer is None:
                    target_fps = max(5.0, min(30.0, live_fps if len(fps_samples) > 2 else 10.0))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_path), fourcc, target_fps, (actual_w, actual_h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Failed to initialize VideoWriter for {output_path}")
                    rec_start_time = time.perf_counter()
                    print(f"Recording started -> {output_path} ({args.duration:.1f}s @ ~{target_fps:.1f} FPS)")

                elapsed = time.perf_counter() - rec_start_time
                remaining = max(0.0, args.duration - elapsed)
                cv2.putText(
                    annotated,
                    f"REC {elapsed:.1f}s / {args.duration:.0f}s (left {remaining:.1f}s)",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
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
                    f"PREVIEW: Press 'r' to record {args.duration:.0f}s | 'q' to quit",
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
        print(f"Average live FPS: {avg_fps:.2f}")
        print(f"Detections across recorded frames: {dict(class_counts) if class_counts else 'None (0 detections)'}")
        verify_recorded_video(output_path)
    else:
        print("No recording saved (exited before recording started).")


if __name__ == "__main__":
    main()
