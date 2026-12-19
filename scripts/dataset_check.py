"""
Validate VisDrone2019-DET dataset integrity in YOLO format.

Checks:
- Actual image counts vs expected (train=6471, val=548, test-dev=1610)
- Actual label counts
- Class IDs (must be integers in 0..9)
- Normalized bounding box coordinates (0 <= xc, yc <= 1 and 0 < w, h <= 1)
- Missing labels (image without .txt)
- Missing images (label without image)
- Empty annotation files
- Split integrity (no duplicate filenames across train/val/test-dev)
"""

import argparse
from pathlib import Path
from typing import Dict, List, Set

EXPECTED_COUNTS: Dict[str, int] = {
    "train": 6471,
    "val": 548,
    "test-dev": 1610,
}

VALID_CLASS_IDS = set(range(10))
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def validate_split(dataset_root: Path, split: str) -> Dict[str, object]:
    split_dir = dataset_root / split
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    ann_dir = split_dir / "annotations"

    result: Dict[str, object] = {
        "split": split,
        "exists": split_dir.is_dir(),
        "images_count": 0,
        "labels_count": 0,
        "raw_annotations_count": 0,
        "missing_labels": 0,
        "missing_images": 0,
        "empty_labels": 0,
        "invalid_class_ids": 0,
        "invalid_bboxes": 0,
        "malformed_lines": 0,
        "total_boxes": 0,
        "stems": set(),
    }

    if not split_dir.is_dir():
        return result

    if img_dir.is_dir():
        img_stems = {
            p.stem for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
    else:
        img_stems = set()
    result["images_count"] = len(img_stems)
    result["stems"] = img_stems

    if ann_dir.is_dir():
        result["raw_annotations_count"] = sum(
            1 for p in ann_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
        )

    if not lbl_dir.is_dir():
        result["missing_labels"] = len(img_stems)
        return result

    lbl_files = {
        p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
    }
    result["labels_count"] = len(lbl_files)
    result["missing_labels"] = len(img_stems - set(lbl_files.keys()))
    result["missing_images"] = len(set(lbl_files.keys()) - img_stems)

    for stem, lbl_path in lbl_files.items():
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            result["empty_labels"] += 1
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                result["malformed_lines"] += 1
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                result["malformed_lines"] += 1
                continue

            if cls_id not in VALID_CLASS_IDS:
                result["invalid_class_ids"] += 1
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                result["invalid_bboxes"] += 1
            result["total_boxes"] += 1

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate converted VisDrone YOLO dataset.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/VisDrone"),
        help="Path to VisDrone dataset root (default: datasets/VisDrone)",
    )
    args = parser.parse_args()

    print(f"Checking dataset root: {args.dataset_root.resolve()}")
    if not args.dataset_root.is_dir():
        print(f"[FAIL] Dataset root does not exist: {args.dataset_root}")
        print("Actual counts: 0 images across all splits (dataset not yet downloaded/placed).")
        return

    split_stems: Dict[str, Set[str]] = {}
    for split, expected in EXPECTED_COUNTS.items():
        res = validate_split(args.dataset_root, split)
        split_stems[split] = res["stems"]  # type: ignore[assignment]
        print(f"\n--- Split: {split} (expected {expected} images) ---")
        if not res["exists"]:
            print(f"[FAIL] Missing split directory: {args.dataset_root / split}")
            continue
        status = "PASS" if res["images_count"] == expected else "WARNING"
        print(f"[{status}] Actual images: {res['images_count']} (expected {expected})")
        print(f"  YOLO labels: {res['labels_count']} | Raw annotations: {res['raw_annotations_count']}")
        print(f"  Missing labels: {res['missing_labels']} | Missing images: {res['missing_images']}")
        print(f"  Empty label files: {res['empty_labels']} | Total valid-format boxes: {res['total_boxes']}")
        print(
            f"  Invalid class IDs: {res['invalid_class_ids']} | "
            f"Invalid bboxes: {res['invalid_bboxes']} | Malformed lines: {res['malformed_lines']}"
        )

    # Split integrity check (no overlapping stems)
    print("\n--- Split Integrity (Filename Overlap Check) ---")
    pairs: List[tuple] = [("train", "val"), ("train", "test-dev"), ("val", "test-dev")]
    for a, b in pairs:
        overlap = split_stems.get(a, set()) & split_stems.get(b, set())
        status = "PASS" if not overlap else "FAIL"
        print(f"[{status}] {a} vs {b} overlap: {len(overlap)}")


if __name__ == "__main__":
    main()
