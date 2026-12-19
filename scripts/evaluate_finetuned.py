"""
Post-training evaluation runner for the fine-tuned VisDrone YOLOv8n model (best.pt).

Runs two evaluations on identical test-dev images (imgsz=640):
1. Full 10-class VisDrone evaluation via Ultralytics model.val(split='test', plots=True)
   -> saves confusion matrix, PR curves, and 10-class metrics under results/finetuned_10class/
2. Common 6-class evaluation via scripts/evaluate_common6.py (--model-type visdrone)
   -> saves per-class/per-image metrics, latency/FPS, and 5 visualizations under results/finetuned_common6/
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch
from ultralytics import YOLO


def run_10class_eval(weights: Path, data_yaml: Path, out_dir: Path, device: str) -> None:
    print("\n=== 1. FULL 10-CLASS VISDRONE EVALUATION (test-dev) ===")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        conf=0.001,
        iou=0.70,
        max_det=1000,
        device=device,
        plots=True,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
    )

    summary = {
        "weights": str(weights),
        "split": "test-dev",
        "num_classes": 10,
        "precision_mean": round(float(metrics.box.mp), 4),
        "recall_mean": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics_10class.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with open(out_dir / "per_class_10class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "precision", "recall", "mAP50", "mAP50_95"])
        for i, cls_id in enumerate(metrics.ap_class_index):
            cid = int(cls_id)
            p, r, ap50, ap = metrics.box.class_result(i)
            w.writerow([cid, model.names[cid], round(float(p), 4), round(float(r), 4), round(float(ap50), 4), round(float(ap), 4)])

    print(f"[PASS] 10-class results saved to {out_dir}")


def run_common6_eval(weights: Path, dataset_root: Path, out_dir: Path, device: str) -> None:
    print("\n=== 2. COMMON 6-CLASS EVALUATION (test-dev) ===")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "evaluate_common6.py"),
        "--model-type", "visdrone",
        "--weights", str(weights),
        "--dataset-root", str(dataset_root),
        "--split", "test-dev",
        "--output-dir", str(out_dir),
        "--device", device,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned best.pt on 10-class VisDrone and Common-6.")
    parser.add_argument("--weights", type=Path, default=Path("runs/visdrone/yolov8n_finetuned/weights/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("configs/VisDrone.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/VisDrone"))
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.weights.is_file():
        raise FileNotFoundError(f"Fine-tuned weights not found: {args.weights}")

    run_10class_eval(args.weights, args.data, Path("results/finetuned_10class"), args.device)
    run_common6_eval(args.weights, args.dataset_root, Path("results/finetuned_common6"), args.device)


if __name__ == "__main__":
    main()
