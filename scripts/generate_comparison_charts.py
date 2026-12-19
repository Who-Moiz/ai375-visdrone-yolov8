"""
Generate genuine comparison and confidence-score charts from actual evaluation outputs
and real inference on the 5 matched test-dev comparison images.
"""

import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_common6 import build_model_class_map, filter_predictions_by_ignore_regions, parse_visdrone_raw_annotation


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Overall & Per-Class Common-6 Performance Comparison Graph (from actual metrics.json / CSV)
    b_m = json.loads((root / "results/baseline/metrics.json").read_text(encoding="utf-8"))
    f_m = json.loads((root / "results/finetuned_evaluation/test_dev_common6/metrics.json").read_text(encoding="utf-8"))
    b_pc = pd.read_csv(root / "results/baseline/per_class_metrics.csv")
    f_pc = pd.read_csv(root / "results/finetuned_evaluation/test_dev_common6/per_class_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    metric_labels = ["Precision\n(conf=0.25)", "Recall\n(conf=0.25)", "mAP@0.5", "mAP@0.5:0.95"]
    b_vals = [b_m["precision_025_micro"], b_m["recall_025_micro"], b_m["mAP50"], b_m["mAP50_95"]]
    f_vals = [f_m["precision_025_micro"], f_m["recall_025_micro"], f_m["mAP50"], f_m["mAP50_95"]]
    x = np.arange(len(metric_labels))
    w = 0.36
    bars1 = axes[0].bar(x - w / 2, b_vals, w, label="Baseline (COCO yolov8n.pt)", color="#718096")
    bars2 = axes[0].bar(x + w / 2, f_vals, w, label="Fine-tuned (VisDrone best.pt)", color="#2b6cb0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylim(0, 0.80)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Overall Common-6 Metrics (1,610 test-dev images)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()
    for bars in (bars1, bars2):
        for b in bars:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    cls_names = b_pc["class_name"].tolist()
    b_ap = b_pc["mAP50"].tolist()
    f_ap = f_pc["mAP50"].tolist()
    x2 = np.arange(len(cls_names))
    bars3 = axes[1].bar(x2 - w / 2, b_ap, w, label="Baseline", color="#718096")
    bars4 = axes[1].bar(x2 + w / 2, f_ap, w, label="Fine-tuned", color="#2b6cb0")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cls_names, rotation=25, ha="right")
    axes[1].set_ylim(0, 0.78)
    axes[1].set_ylabel("mAP@0.5")
    axes[1].set_title("Per-Class Common-6 mAP@0.5")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    for bars in (bars3, bars4):
        for b in bars:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    comp_chart = root / "results/baseline_vs_finetuned_comparison.png"
    fig.savefig(comp_chart, dpi=150)
    plt.close(fig)
    print(f"[PASS] Saved performance comparison chart: {comp_chart}")

    # 2. Real Confidence-Score Comparison on the 5 matched test-dev images
    idx_df = pd.read_csv(root / "comparisons/comparison_index.csv")
    img_dir = root / "datasets/VisDrone/test-dev/images"
    ann_dir = root / "datasets/VisDrone/test-dev/annotations"

    m_base = YOLO(str(root / "weights/yolov8n.pt"))
    m_fine = YOLO(str(root / "weights/best.pt"))
    cmap_base = build_model_class_map(m_base.names, "coco")
    cmap_fine = build_model_class_map(m_fine.names, "visdrone")

    rows = []
    for _, row in idx_df.iterrows():
        img_name = str(row["image"])
        img_path = img_dir / img_name
        ann_path = ann_dir / f"{Path(img_name).stem}.txt"
        img = cv2.imread(str(img_path))
        _, _, ignore_boxes = parse_visdrone_raw_annotation(ann_path)

        stats_pair = {}
        for tag, model, cmap in [("baseline", m_base, cmap_base), ("finetuned", m_fine, cmap_fine)]:
            res = model.predict(img, imgsz=640, conf=0.25, iou=0.70, max_det=1000, device="cpu", verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                rb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                rs = res.boxes.conf.cpu().numpy().astype(np.float32)
                rc = res.boxes.cls.cpu().numpy().astype(np.int64)
                km = np.isin(rc, list(cmap.keys()))
                pb, ps, pc = rb[km], rs[km], np.array([cmap[int(c)] for c in rc[km]], dtype=np.int64)
                _, ps, _, _ = filter_predictions_by_ignore_regions(pb, ps, pc, ignore_boxes, 0.50)
            else:
                ps = np.zeros((0,), dtype=np.float32)
            stats_pair[tag] = {
                "count": int(len(ps)),
                "mean": round(float(np.mean(ps)), 4) if len(ps) > 0 else 0.0,
                "max": round(float(np.max(ps)), 4) if len(ps) > 0 else 0.0,
            }

        rows.append({
            "image": img_name,
            "gt_common6": int(row["ground_truth_common6"]),
            "baseline_count": stats_pair["baseline"]["count"],
            "baseline_mean_conf": stats_pair["baseline"]["mean"],
            "baseline_max_conf": stats_pair["baseline"]["max"],
            "finetuned_count": stats_pair["finetuned"]["count"],
            "finetuned_mean_conf": stats_pair["finetuned"]["mean"],
            "finetuned_max_conf": stats_pair["finetuned"]["max"],
        })

    conf_csv = root / "comparisons/confidence_comparison_5images.csv"
    with open(conf_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[PASS] Saved confidence comparison CSV: {conf_csv}")

    # Plot confidence comparison
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    labels = [r["image"].replace("9999938_00000_d_", "d_") for r in rows]
    xc = np.arange(len(labels))
    b1 = ax.bar(xc - 0.18, [r["baseline_mean_conf"] for r in rows], 0.36, label="Baseline Mean Conf (conf>=0.25)", color="#718096")
    b2 = ax.bar(xc + 0.18, [r["finetuned_mean_conf"] for r in rows], 0.36, label="Fine-tuned Mean Conf (conf>=0.25)", color="#2b6cb0")
    ax.set_xticks(xc)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Mean Confidence Score")
    ax.set_title("Mean Detection Confidence on 5 Matched Test-Dev Images (Common-6, conf>=0.25)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars, count_key in [(b1, "baseline_count"), (b2, "finetuned_count")]:
        for bar, r in zip(bars, rows):
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}\n(n={r[count_key]})", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    conf_png = root / "comparisons/confidence_comparison_5images.png"
    fig.savefig(conf_png, dpi=150)
    plt.close(fig)
    print(f"[PASS] Saved confidence comparison chart: {conf_png}")


if __name__ == "__main__":
    main()
