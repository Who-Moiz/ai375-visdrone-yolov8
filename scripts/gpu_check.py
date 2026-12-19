"""
GPU & CUDA readiness check for university RTX 3070 8GB workstation.

Checks:
- NVIDIA GPU model & driver (via nvidia-smi if available)
- PyTorch CUDA availability & CUDA version
- Available VRAM
- CUDA-compatible Ultralytics inference test with weights/yolov8n.pt
- Optional short training memory smoke test (batch 8, then batch 16) ONLY when --smoke-train is passed.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


def check_nvidia_smi() -> None:
    print("=== 1. NVIDIA-SMI CHECK ===")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[PASS] nvidia-smi: {out}")
    except Exception as exc:
        print(f"[FAIL] nvidia-smi unavailable: {exc}")


def check_cuda_torch() -> bool:
    print("\n=== 2. PYTORCH CUDA CHECK ===")
    print(f"PyTorch: {torch.__version__} | CUDA compiled: {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("[FAIL] torch.cuda.is_available() is False. Install CUDA-enabled PyTorch.")
        return False

    idx = 0
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    print(f"[PASS] GPU {idx}: {props.name}")
    print(f"       Total VRAM: {total_b / (1024**3):.2f} GB | Free VRAM: {free_b / (1024**3):.2f} GB")
    return True


def run_gpu_inference_test(weights_path: Path) -> None:
    print("\n=== 3. YOLOv8n GPU INFERENCE TEST ===")
    model = YOLO(str(weights_path))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=640, device=0, verbose=False)
    t0 = time.perf_counter()
    res = model.predict(dummy, imgsz=640, device=0, verbose=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] GPU inference (640x640): {dt_ms:.2f} ms | speed={res[0].speed}")


def run_smoke_train(weights_path: Path, data_yaml: Path, batch_size: int) -> bool:
    print(f"\n=== 4. TRAINING MEMORY SMOKE TEST (batch={batch_size}, 1 epoch, fraction=0.02) ===")
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        model = YOLO(str(weights_path))
        model.train(
            data=str(data_yaml),
            epochs=1,
            imgsz=640,
            batch=batch_size,
            device=0,
            workers=2,
            fraction=0.02,
            amp=True,
            project="runs/gpu_smoke",
            name=f"smoke_b{batch_size}",
            exist_ok=True,
            verbose=False,
        )
        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
        print(f"[PASS] batch={batch_size} succeeded! Peak allocated VRAM: {peak_gb:.2f} GB")
        return True
    except RuntimeError as exc:
        print(f"[FAIL] batch={batch_size} failed: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Check CUDA GPU readiness and optional training memory smoke test.")
    parser.add_argument("--weights", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--data", type=Path, default=Path("configs/VisDrone.yaml"))
    parser.add_argument("--smoke-train", action="store_true", help="Run 1-epoch 2%%-data memory smoke test (batch 8, then 16).")
    args = parser.parse_args()

    check_nvidia_smi()
    cuda_ok = check_cuda_torch()
    if not cuda_ok:
        return

    run_gpu_inference_test(args.weights)

    if args.smoke_train:
        ok8 = run_smoke_train(args.weights, args.data, batch_size=8)
        if ok8:
            run_smoke_train(args.weights, args.data, batch_size=16)
    else:
        print("\n[INFO] Smoke training skipped. Pass --smoke-train when explicitly ready to test batch 8 and 16 VRAM.")


if __name__ == "__main__":
    main()
