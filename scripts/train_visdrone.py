"""
Fine-tune YOLOv8n on VisDrone2019-DET (train + val only; test-dev is NEVER used).

Designed for the university NVIDIA RTX 3070 8 GB workstation.
Refuses to run on CPU unless --allow-cpu is explicitly passed.
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on VisDrone2019-DET.")
    parser.add_argument("--weights", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--data", type=Path, default=Path("configs/VisDrone.yaml"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU execution (not recommended).")
    args = parser.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        if not args.allow_cpu:
            raise RuntimeError(
                "CUDA GPU is not available on this machine. "
                "Run this script on the university RTX 3070 workstation (or pass --allow-cpu for debugging)."
            )
        args.device = "cpu"

    if not args.weights.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    model = YOLO(str(args.weights))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="AdamW",
        lr0=0.001,
        patience=15,
        seed=42,
        device=args.device,
        workers=args.workers,
        close_mosaic=10,
        plots=True,
        save=True,
        amp=True,
        resume=False,
        project="runs/visdrone",
        name="yolov8n_finetuned",
    )


if __name__ == "__main__":
    main()
