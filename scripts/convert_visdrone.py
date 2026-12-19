"""
Convert VisDrone2019-DET annotations to YOLO format without modifying originals.

VisDrone annotation line format:
  <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

Categories:
  0: ignored regions (skipped)
  1..10: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor -> mapped to 0..9
  11: others (skipped)

Writes converted .txt files into a separate `labels/` directory per split.
Never mixes test-dev into train or val.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2


SPLIT_DIR_CANDIDATES: Dict[str, List[str]] = {
    "train": ["train", "VisDrone2019-DET-train"],
    "val": ["val", "VisDrone2019-DET-val"],
    "test-dev": ["test-dev", "VisDrone2019-DET-test-dev", "test"],
}

VISDRONE_CLASSES = [
    "pedestrian",       # 1 -> 0
    "people",           # 2 -> 1
    "bicycle",          # 3 -> 2
    "car",              # 4 -> 3
    "van",              # 5 -> 4
    "truck",            # 6 -> 5
    "tricycle",         # 7 -> 6
    "awning-tricycle",  # 8 -> 7
    "bus",              # 9 -> 8
    "motor",            # 10 -> 9
]

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def find_split_dir(dataset_root: Path, split: str) -> Optional[Path]:
    for candidate in SPLIT_DIR_CANDIDATES[split]:
        p = dataset_root / candidate
        if p.is_dir():
            return p
    return None


def convert_box(
    x: float, y: float, w: float, h: float, img_w: int, img_h: int
) -> Tuple[Optional[Tuple[float, float, float, float]], bool]:
    """Convert pixel (x, y, w, h) to normalized YOLO (xc, yc, nw, nh). Returns (box, was_clipped)."""
    if img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0:
        return None, False

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)
    was_clipped = (x1 != x) or (y1 != y) or (x2 != x + w) or (y2 != y + h)

    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0 or clipped_h <= 0:
        return None, was_clipped

    xc = (x1 + clipped_w / 2.0) / img_w
    yc = (y1 + clipped_h / 2.0) / img_h
    nw = clipped_w / img_w
    nh = clipped_h / img_h

    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        return None, was_clipped

    return (xc, yc, nw, nh), was_clipped


def convert_split(split_dir: Path, output_labels_dir: Optional[Path] = None) -> Dict[str, int]:
    images_dir = split_dir / "images"
    annotations_dir = split_dir / "annotations"
    labels_dir = output_labels_dir if output_labels_dir is not None else (split_dir / "labels")

    stats = {
        "images_found": 0,
        "annotations_found": 0,
        "missing_annotations": 0,
        "missing_images": 0,
        "empty_raw_annotations": 0,
        "empty_yolo_labels": 0,
        "valid_boxes": 0,
        "ignored_regions": 0,
        "others_skipped": 0,
        "invalid_category": 0,
        "invalid_boxes": 0,
        "clipped_boxes": 0,
        "malformed_lines": 0,
    }

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    labels_dir.mkdir(parents=True, exist_ok=True)

    image_files = {
        p.stem: p for p in sorted(images_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    ann_files = {
        p.stem: p for p in sorted(annotations_dir.iterdir()) if p.is_file() and p.suffix.lower() == ".txt"
    }

    stats["images_found"] = len(image_files)
    stats["annotations_found"] = len(ann_files)

    for stem in ann_files:
        if stem not in image_files:
            stats["missing_images"] += 1

    for stem, img_path in image_files.items():
        if stem not in ann_files:
            stats["missing_annotations"] += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Unable to read image: {img_path}")
        img_h, img_w = img.shape[:2]

        raw_lines = ann_files[stem].read_text(encoding="utf-8").splitlines()
        if not any(line.strip() for line in raw_lines):
            stats["empty_raw_annotations"] += 1

        yolo_lines: List[str] = []
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.rstrip(",").split(",")]
            if len(parts) < 6:
                stats["malformed_lines"] += 1
                continue
            try:
                x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                category = int(parts[5])
            except ValueError:
                stats["malformed_lines"] += 1
                continue

            if category == 0:
                stats["ignored_regions"] += 1
                continue
            if category == 11:
                stats["others_skipped"] += 1
                continue
            if not (1 <= category <= 10):
                stats["invalid_category"] += 1
                continue

            yolo_cls = category - 1
            box, was_clipped = convert_box(x, y, w, h, img_w, img_h)
            if box is None:
                stats["invalid_boxes"] += 1
                continue
            if was_clipped:
                stats["clipped_boxes"] += 1

            xc, yc, nw, nh = box
            yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            stats["valid_boxes"] += 1

        if not yolo_lines:
            stats["empty_yolo_labels"] += 1

        out_file = labels_dir / f"{stem}.txt"
        out_file.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VisDrone2019-DET annotations to YOLO format.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/VisDrone"),
        help="Root directory containing train, val, and test-dev VisDrone folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional separate root for converted labels/<split>/. Defaults to <split_dir>/labels/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test-dev"],
        choices=["train", "val", "test-dev"],
        help="Splits to convert (test-dev is kept strictly separate from train/val).",
    )
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {args.dataset_root}. "
            "Place VisDrone2019-DET splits under datasets/VisDrone/ first."
        )

    for split in args.splits:
        split_dir = find_split_dir(args.dataset_root, split)
        if split_dir is None:
            print(f"[SKIP] Split '{split}' not found under {args.dataset_root}")
            continue

        out_labels = (args.output_root / split / "labels") if args.output_root else None
        print(f"\nConverting split '{split}' from {split_dir}...")
        stats = convert_split(split_dir, out_labels)
        for k, v in stats.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
