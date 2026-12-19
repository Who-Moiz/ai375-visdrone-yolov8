"""
Generate visual dataset quality checks for VisDrone2019-DET:
1. Five side-by-side (Original | Ground-Truth Boxes + Class Labels) images from distinct training scenes
2. Class distribution bar chart across the 10 VisDrone classes
"""

from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = [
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

COLORS = [
    (255, 99, 71),
    (255, 165, 0),
    (50, 205, 50),
    (30, 144, 255),
    (138, 43, 226),
    (220, 20, 60),
    (0, 206, 209),
    (255, 20, 147),
    (255, 215, 0),
    (154, 205, 50),
]


def select_diverse_samples(images_dir: Path, count: int = 5) -> List[Path]:
    """Pick images from distinct sequence prefixes (first 7 chars of filename)."""
    all_imgs = sorted(images_dir.glob("*.jpg"))
    seen_seqs = set()
    chosen: List[Path] = []
    step = max(1, len(all_imgs) // 50)
    for img_path in all_imgs[::step]:
        seq_id = img_path.stem.split("_")[0]
        if seq_id not in seen_seqs:
            seen_seqs.add(seq_id)
            chosen.append(img_path)
            if len(chosen) == count:
                break
    return chosen


def draw_yolo_boxes(img: np.ndarray, label_path: Path) -> np.ndarray:
    annotated = img.copy()
    h, w = annotated.shape[:2]
    if not label_path.is_file():
        return annotated

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w - 1, int((xc + bw / 2.0) * w))
        y2 = min(h - 1, int((yc + bh / 2.0) * h))

        color = COLORS[cls_id % len(COLORS)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = CLASS_NAMES[cls_id]
        cv2.putText(
            annotated,
            label,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def count_classes(labels_dir: Path) -> Dict[int, int]:
    counts: Counter = Counter()
    for lbl_file in labels_dir.glob("*.txt"):
        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                counts[int(parts[0])] += 1
    return {i: counts.get(i, 0) for i in range(len(CLASS_NAMES))}


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    dataset_root = project_root / "datasets" / "VisDrone"
    preview_dir = project_root / "results" / "dataset_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    train_images = dataset_root / "train" / "images"
    train_labels = dataset_root / "train" / "labels"

    # 1. Generate 5 side-by-side previews
    samples = select_diverse_samples(train_images, count=5)
    print("Selected 5 diverse training samples:")
    for idx, img_path in enumerate(samples, start=1):
        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        lbl_path = train_labels / f"{img_path.stem}.txt"
        gt_bgr = draw_yolo_boxes(img_bgr, lbl_path)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        box_count = len([ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(img_rgb)
        axes[0].set_title(f"Original: {img_path.name}")
        axes[0].axis("off")

        axes[1].imshow(gt_rgb)
        axes[1].set_title(f"Ground Truth ({box_count} boxes)")
        axes[1].axis("off")

        plt.tight_layout()
        out_path = preview_dir / f"sample_{idx}_{img_path.stem}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  [{idx}] {img_path.name} ({box_count} boxes) -> {out_path.name}")

    # 2. Class distribution across splits
    train_counts = count_classes(dataset_root / "train" / "labels")
    val_counts = count_classes(dataset_root / "val" / "labels")
    test_counts = count_classes(dataset_root / "test-dev" / "labels")

    print("\nClass distribution (YOLO converted boxes):")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"  {i} ({name:15s}): train={train_counts[i]:6d} | val={val_counts[i]:5d} | test-dev={test_counts[i]:5d}"
        )

    fig, ax = plt.subplots(figsize=(11, 5.5))
    vals = [train_counts[i] for i in range(len(CLASS_NAMES))]
    bars = ax.bar(CLASS_NAMES, vals, color="#2b6cb0")
    ax.set_title("VisDrone2019-DET Training Set Class Distribution (YOLO Labels)")
    ax.set_ylabel("Number of Annotations")
    ax.set_xlabel("Class")
    plt.xticks(rotation=30, ha="right")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1500, f"{v:,}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    chart_path = preview_dir / "class_distribution.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"\nClass distribution chart saved to: {chart_path}")


if __name__ == "__main__":
    main()
