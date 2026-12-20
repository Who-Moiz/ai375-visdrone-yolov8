"""
Controlled, fair speed-only benchmark comparing pretrained COCO YOLOv8n (weights/yolov8n.pt)
and fine-tuned VisDrone YOLOv8n (weights/best.pt) on the SAME CUDA GPU (e.g. Kaggle Tesla T4).

Methodology:
- Identical GPU device, held-out test-dev image subset, image size (640), batch size (1),
  warmup iterations, and preprocessing/postprocessing settings.
- Excludes model-loading time from latency.
- Synchronizes CUDA before and after timed GPU operations.
- Reports repeated runs (mean +/- std) separately for:
    (a) pure inference latency (model forward pass)
    (b) end-to-end prediction latency (preprocess + inference + postprocess)
- Note: Speed-only benchmark. Do NOT interpret semantic detection accuracy without
  the Common-6 or 10-class evaluation protocol.
"""

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO


def select_subset(images_dir: Path, n_images: int) -> List[Path]:
    all_imgs = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if n_images <= 0 or n_images >= len(all_imgs):
        return all_imgs
    idxs = np.linspace(0, len(all_imgs) - 1, n_images, dtype=int)
    return [all_imgs[i] for i in idxs]


def benchmark_model(
    weights_path: Path,
    image_paths: List[Path],
    imgsz: int,
    warmup: int,
    runs: int,
    device: str,
) -> Dict[str, object]:
    use_cuda = device != "cpu" and torch.cuda.is_available()

    t_load0 = time.perf_counter()
    model = YOLO(str(weights_path))
    load_time_s = time.perf_counter() - t_load0

    # Pre-load images into memory so disk I/O does not bias GPU timing
    frames = [cv2.imread(str(p)) for p in image_paths]
    if any(f is None for f in frames):
        raise RuntimeError("One or more benchmark images failed to load.")

    # Warmup
    for i in range(warmup):
        _ = model.predict(frames[i % len(frames)], imgsz=imgsz, device=device, verbose=False)
    if use_cuda:
        torch.cuda.synchronize()

    run_rows = []
    for r_idx in range(1, runs + 1):
        infer_ms, pre_ms, post_ms, e2e_ms = [], [], [], []
        for img in frames:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model.predict(img, imgsz=imgsz, device=device, verbose=False)[0]
            if use_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            e2e_ms.append((t1 - t0) * 1000.0)
            pre_ms.append(float(res.speed["preprocess"]))
            infer_ms.append(float(res.speed["inference"]))
            post_ms.append(float(res.speed["postprocess"]))

        mean_inf = statistics.mean(infer_ms)
        mean_e2e = statistics.mean(e2e_ms)
        run_rows.append({
            "weights": weights_path.name,
            "run": r_idx,
            "num_images": len(frames),
            "preprocess_ms_mean": round(statistics.mean(pre_ms), 4),
            "inference_ms_mean": round(mean_inf, 4),
            "inference_ms_std": round(statistics.stdev(infer_ms), 4) if len(infer_ms) > 1 else 0.0,
            "postprocess_ms_mean": round(statistics.mean(post_ms), 4),
            "e2e_ms_mean": round(mean_e2e, 4),
            "e2e_ms_std": round(statistics.stdev(e2e_ms), 4) if len(e2e_ms) > 1 else 0.0,
            "inference_fps": round(1000.0 / mean_inf, 2),
            "e2e_fps": round(1000.0 / mean_e2e, 2),
        })

    return {
        "weights": str(weights_path),
        "model_load_time_s": round(load_time_s, 4),
        "runs": run_rows,
        "overall_inference_ms_mean": round(statistics.mean(r["inference_ms_mean"] for r in run_rows), 4),
        "overall_inference_ms_std": round(statistics.stdev(r["inference_ms_mean"] for r in run_rows), 4) if len(run_rows) > 1 else 0.0,
        "overall_e2e_ms_mean": round(statistics.mean(r["e2e_ms_mean"] for r in run_rows), 4),
        "overall_e2e_ms_std": round(statistics.stdev(r["e2e_ms_mean"] for r in run_rows), 4) if len(run_rows) > 1 else 0.0,
        "overall_inference_fps": round(1000.0 / statistics.mean(r["inference_ms_mean"] for r in run_rows), 2),
        "overall_e2e_fps": round(1000.0 / statistics.mean(r["e2e_ms_mean"] for r in run_rows), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled fair speed benchmark (Baseline vs Fine-Tuned YOLOv8n).")
    parser.add_argument("--baseline", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--finetuned", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--images-dir", type=Path, default=Path("datasets/VisDrone/test-dev/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/speed_benchmark_t4"))
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU dry-run (not valid as T4 benchmark).")
    args = parser.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        if not args.allow_cpu:
            raise RuntimeError("CUDA GPU not available. Run this script on Kaggle Tesla T4 (or pass --allow-cpu for dry-run).")
        args.device = "cpu"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = select_subset(args.images_dir, args.num_images)
    print(f"Benchmarking {len(image_paths)} held-out test-dev images | imgsz={args.imgsz} | warmup={args.warmup} | runs={args.runs} | device={args.device}")

    env_info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only",
        "device_arg": args.device,
        "imgsz": args.imgsz,
        "batch_size": 1,
        "warmup_iters": args.warmup,
        "num_runs": args.runs,
        "num_images": len(image_paths),
        "images_dir": str(args.images_dir),
    }

    res_base = benchmark_model(args.baseline, image_paths, args.imgsz, args.warmup, args.runs, args.device)
    res_fine = benchmark_model(args.finetuned, image_paths, args.imgsz, args.warmup, args.runs, args.device)

    all_rows = res_base["runs"] + res_fine["runs"]
    with open(args.output_dir / "benchmark_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary = {"environment": env_info, "baseline": res_base, "finetuned": res_fine}
    (args.output_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    # Plot latency & FPS comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    labels = ["Baseline\n(yolov8n.pt)", "Fine-Tuned\n(best.pt)"]
    x = np.arange(2)
    w_bar = 0.34

    inf_vals = [res_base["overall_inference_ms_mean"], res_fine["overall_inference_ms_mean"]]
    e2e_vals = [res_base["overall_e2e_ms_mean"], res_fine["overall_e2e_ms_mean"]]
    axes[0].bar(x - w_bar / 2, inf_vals, w_bar, label="Inference-only (ms)", color="#2b6cb0")
    axes[0].bar(x + w_bar / 2, e2e_vals, w_bar, label="End-to-end (ms)", color="#ed8936")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Latency (ms / image)")
    axes[0].set_title(f"Latency on {env_info['gpu_name']}")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    fps_inf = [res_base["overall_inference_fps"], res_fine["overall_inference_fps"]]
    fps_e2e = [res_base["overall_e2e_fps"], res_fine["overall_e2e_fps"]]
    axes[1].bar(x - w_bar / 2, fps_inf, w_bar, label="Inference-only FPS", color="#2b6cb0")
    axes[1].bar(x + w_bar / 2, fps_e2e, w_bar, label="End-to-end FPS", color="#ed8936")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("FPS")
    axes[1].set_title(f"FPS on {env_info['gpu_name']}")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(args.output_dir / "benchmark_comparison.png", dpi=150)
    plt.close(fig)
    print(f"[PASS] Saved controlled benchmark results to {args.output_dir}")


if __name__ == "__main__":
    main()
