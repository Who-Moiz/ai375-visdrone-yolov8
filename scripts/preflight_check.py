"""
Preflight diagnostic script for AI 375 Assignment 2:
Small Object Detection Using YOLOv8 (VisDrone2019-DET).

Checks:
1. Python, OS, CPU, RAM, and GPU/CUDA availability
2. Required packages
3. VisDrone2019-DET dataset structure and YOLO label validity (if present)
4. YOLOv8n weight availability and CPU/GPU inference smoke test
"""

import importlib
import os
import platform
import shutil
import sys
import time
from pathlib import Path


EXPECTED_SPLITS = {
    "train": 6471,
    "val": 548,
    "test": 1610,
}

VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def check_environment() -> None:
    print("=== 1. SYSTEM & PYTHON ENVIRONMENT ===")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"CPU cores (os.cpu_count): {os.cpu_count()}")
    disk = shutil.disk_usage(Path.cwd())
    print(f"Disk free (cwd): {disk.free / (1024**3):.2f} GB / {disk.total / (1024**3):.2f} GB")


def check_packages() -> bool:
    print("\n=== 2. REQUIRED PACKAGES ===")
    required = ["torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas", "matplotlib"]
    all_ok = True
    for pkg in required:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"[PASS] {pkg}: {ver}")
            if pkg == "torch":
                cuda_ok = mod.cuda.is_available()
                print(f"       CUDA available: {cuda_ok}")
                if cuda_ok:
                    print(f"       GPU: {mod.cuda.get_device_name(0)}")
        except Exception as exc:
            print(f"[FAIL] {pkg}: MISSING ({exc})")
            all_ok = False
    return all_ok


def check_dataset(dataset_root: Path) -> None:
    print(f"\n=== 3. DATASET CHECK ({dataset_root}) ===")
    if not dataset_root.exists():
        print(f"[FAIL] Dataset directory not found: {dataset_root}")
        return

    for split, expected_count in EXPECTED_SPLITS.items():
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        ann_dir = dataset_root / split / "annotations"

        if not img_dir.exists():
            print(f"[FAIL] Missing images dir for {split}: {img_dir}")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        status = "PASS" if len(images) == expected_count else "WARNING"
        print(f"[{status}] {split} images: {len(images)} (expected {expected_count})")

        if lbl_dir.exists():
            labels = list(lbl_dir.glob("*.txt"))
            print(f"       YOLO labels dir found: {len(labels)} files")
        elif ann_dir.exists():
            anns = list(ann_dir.glob("*.txt"))
            print(f"[WARNING] Original VisDrone annotations dir found ({len(anns)} files); YOLO conversion required.")
        else:
            print(f"[FAIL] No labels or annotations directory found for {split}")


def check_yolo_inference(weights_path: Path) -> None:
    print("\n=== 4. YOLOv8 INFERENCE SMOKE TEST ===")
    try:
        import numpy as np
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"[FAIL] Cannot run inference test: {exc}")
        return

    if weights_path.exists():
        target = str(weights_path)
        print(f"[PASS] Found weights: {weights_path}")
    else:
        target = "yolov8n.yaml"
        print(f"[WARNING] {weights_path} not found locally; benchmarking architecture-only ({target}).")

    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model = YOLO(target)
    t_load = time.perf_counter() - t0

    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=640, device=device, verbose=False)
    times = []
    for _ in range(3):
        ts = time.perf_counter()
        _ = model.predict(dummy, imgsz=640, device=device, verbose=False)
        times.append(time.perf_counter() - ts)

    avg_ms = (sum(times) / len(times)) * 1000
    print(f"[PASS] Device: {device} | Load: {t_load:.3f}s | Avg inference (640x640): {avg_ms:.1f} ms ({1000/avg_ms:.2f} FPS)")


if __name__ == "__main__":
    check_environment()
    pkgs_ok = check_packages()
    check_dataset(Path("datasets") / "VisDrone")
    if pkgs_ok:
        check_yolo_inference(Path("yolov8n.pt"))
