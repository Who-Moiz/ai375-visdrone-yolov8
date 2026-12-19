"""
Common 6-Class Evaluator for Baseline (COCO) and Fine-Tuned (VisDrone) YOLOv8 Models.

Common Categories (0..5):
  0: Person      (VisDrone: 1 pedestrian, 2 people | COCO: 'person')
  1: Bicycle     (VisDrone: 3 bicycle             | COCO: 'bicycle')
  2: Car         (VisDrone: 4 car                 | COCO: 'car')
  3: Truck       (VisDrone: 6 truck               | COCO: 'truck')
  4: Bus         (VisDrone: 9 bus                 | COCO: 'bus')
  5: Motorcycle  (VisDrone: 10 motor              | COCO: 'motorcycle')

Excluded from VisDrone GT in this 6-class comparison:
  5 (van), 7 (tricycle), 8 (awning-tricycle), 11 (others)

Ignore-Region Policy:
  VisDrone annotations with category == 0 or score == 0 are treated as ignore regions.
  Any prediction whose intersection area with an ignore region is >= 50% of the
  prediction's area is ignored prior to TP/FP matching.
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou


COMMON6_NAMES: Dict[int, str] = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Truck",
    4: "Bus",
    5: "Motorcycle",
}

COCO_SEMANTIC_TO_COMMON6: Dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "motorcycle": 5,
}

VISDRONE_RAW_TO_COMMON6: Dict[int, int] = {
    1: 0,   # pedestrian -> Person
    2: 0,   # people -> Person
    3: 1,   # bicycle -> Bicycle
    4: 2,   # car -> Car
    6: 3,   # truck -> Truck
    9: 4,   # bus -> Bus
    10: 5,  # motor -> Motorcycle
}

VISDRONE_YOLO_TO_COMMON6: Dict[int, int] = {
    0: 0,  # pedestrian -> Person
    1: 0,  # people -> Person
    2: 1,  # bicycle -> Bicycle
    3: 2,  # car -> Car
    5: 3,  # truck -> Truck
    8: 4,  # bus -> Bus
    9: 5,  # motor -> Motorcycle
}

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def build_model_class_map(model_names: Dict[int, str], model_type: str) -> Dict[int, int]:
    """Build mapping from model class ID -> common-6 class ID by inspecting model.names."""
    mapping: Dict[int, int] = {}
    if model_type == "coco":
        for cls_id, name in model_names.items():
            norm = str(name).strip().lower()
            if norm in COCO_SEMANTIC_TO_COMMON6:
                mapping[int(cls_id)] = COCO_SEMANTIC_TO_COMMON6[norm]
        if len(mapping) != 6:
            raise ValueError(f"Expected 6 semantic COCO classes in model.names, got: {mapping}")
    elif model_type == "visdrone":
        visdrone_semantic = {
            "pedestrian": 0,
            "people": 0,
            "bicycle": 1,
            "car": 2,
            "truck": 3,
            "bus": 4,
            "motor": 5,
        }
        for cls_id, name in model_names.items():
            norm = str(name).strip().lower()
            if norm in visdrone_semantic:
                mapping[int(cls_id)] = visdrone_semantic[norm]
        if not mapping:
            mapping = dict(VISDRONE_YOLO_TO_COMMON6)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return mapping


def parse_visdrone_raw_annotation(ann_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse original VisDrone annotation file.

    Returns:
      gt_boxes: (N, 4) xyxy float32
      gt_classes: (N,) int64 common-6 IDs
      ignore_boxes: (M, 4) xyxy float32 (category == 0 or score == 0)
    """
    gt_boxes: List[List[float]] = []
    gt_classes: List[int] = []
    ignore_boxes: List[List[float]] = []

    if not ann_path.is_file():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float32),
        )

    for line in ann_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.rstrip(",").split(",")]
        if len(parts) < 6:
            continue
        x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
        score = int(float(parts[4]))
        cat = int(parts[5])
        if w <= 0 or h <= 0:
            continue
        xyxy = [x, y, x + w, y + h]

        if cat == 0 or score == 0:
            ignore_boxes.append(xyxy)
        elif cat in VISDRONE_RAW_TO_COMMON6:
            gt_boxes.append(xyxy)
            gt_classes.append(VISDRONE_RAW_TO_COMMON6[cat])

    return (
        np.array(gt_boxes, dtype=np.float32).reshape(-1, 4),
        np.array(gt_classes, dtype=np.int64),
        np.array(ignore_boxes, dtype=np.float32).reshape(-1, 4),
    )


def filter_predictions_by_ignore_regions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    ignore_boxes: np.ndarray,
    ioa_threshold: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Remove predictions where intersection(pred, ignore) / area(pred) >= ioa_threshold.
    Returns filtered (boxes, scores, classes, ignored_count).
    """
    if len(pred_boxes) == 0 or len(ignore_boxes) == 0:
        return pred_boxes, pred_scores, pred_classes, 0

    px1 = pred_boxes[:, 0:1]
    py1 = pred_boxes[:, 1:2]
    px2 = pred_boxes[:, 2:3]
    py2 = pred_boxes[:, 3:4]
    pred_areas = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)

    ix1 = np.maximum(px1, ignore_boxes[:, 0][None, :])
    iy1 = np.maximum(py1, ignore_boxes[:, 1][None, :])
    ix2 = np.minimum(px2, ignore_boxes[:, 2][None, :])
    iy2 = np.minimum(py2, ignore_boxes[:, 3][None, :])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    ioa = inter / np.maximum(pred_areas, 1e-9)
    keep = np.max(ioa, axis=1) < ioa_threshold
    ignored_count = int(np.sum(~keep))
    return pred_boxes[keep], pred_scores[keep], pred_classes[keep], ignored_count


def match_predictions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS,
) -> np.ndarray:
    """
    Greedy per-class IoU matching (sorted by descending confidence).
    Returns boolean array `tp` of shape (len(pred_boxes), len(iou_thresholds)).
    """
    correct = np.zeros((len(pred_boxes), len(iou_thresholds)), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return correct

    # Sort predictions by descending confidence
    order = np.argsort(-pred_scores)
    iou_matrix = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_boxes)).numpy()

    for t_idx, thr in enumerate(iou_thresholds):
        matched_gt = set()
        for p_idx in order:
            p_cls = pred_classes[p_idx]
            best_gt = -1
            best_iou = thr
            for g_idx in range(len(gt_boxes)):
                if g_idx in matched_gt or gt_classes[g_idx] != p_cls:
                    continue
                iou_val = iou_matrix[g_idx, p_idx]
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_gt = g_idx
            if best_gt >= 0:
                matched_gt.add(best_gt)
                correct[p_idx, t_idx] = True

    return correct


def compute_fixed_conf_pr(
    all_tp05: np.ndarray,
    all_conf: np.ndarray,
    all_pred_cls: np.ndarray,
    all_target_cls: np.ndarray,
    conf_thresh: float = 0.25,
) -> Dict[int, Dict[str, float]]:
    """Compute per-class TP, FP, FN, Precision, Recall at fixed conf_thresh and IoU=0.50."""
    mask = all_conf >= conf_thresh
    tp_sel = all_tp05[mask]
    cls_sel = all_pred_cls[mask]

    per_cls: Dict[int, Dict[str, float]] = {}
    for c in range(6):
        c_mask = cls_sel == c
        tp_c = int(np.sum(tp_sel[c_mask]))
        fp_c = int(np.sum(~tp_sel[c_mask]))
        gt_c = int(np.sum(all_target_cls == c))
        fn_c = max(0, gt_c - tp_c)
        prec = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        rec = tp_c / gt_c if gt_c > 0 else 0.0
        per_cls[c] = {
            "gt_count": gt_c,
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "precision_025": prec,
            "recall_025": rec,
        }
    return per_cls


def run_unit_tests() -> None:
    """Verify mapping, ignore-region policy, and metric calculation on synthetic cases."""
    # 1. COCO semantic mapping test
    fake_coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
    cmap = build_model_class_map(fake_coco_names, "coco")
    assert cmap == {0: 0, 1: 1, 2: 2, 3: 5, 5: 4, 7: 3}, f"Unexpected COCO map: {cmap}"

    # 2. Ignore-region 50% area policy test
    preds = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)  # areas 100, 100
    scores = np.array([0.9, 0.8], dtype=np.float32)
    classes = np.array([2, 2], dtype=np.int64)
    ignores = np.array([[0, 0, 6, 10], [20, 20, 24, 30]], dtype=np.float32)  # overlaps 60% and 40%
    fb, fs, fc, ign_cnt = filter_predictions_by_ignore_regions(preds, scores, classes, ignores, 0.50)
    assert ign_cnt == 1 and len(fb) == 1 and fb[0][0] == 20, "Ignore-region 50% filter failed"

    # 3. Synthetic matching + PR@0.25 + AP test
    gt_b = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32)
    gt_c = np.array([2, 0], dtype=np.int64)
    pr_b = np.array([[10, 10, 50, 50], [200, 200, 220, 220]], dtype=np.float32)
    pr_s = np.array([0.90, 0.10], dtype=np.float32)
    pr_c = np.array([2, 0], dtype=np.int64)
    tp = match_predictions(pr_b, pr_s, pr_c, gt_b, gt_c)
    assert tp[0].all() and not tp[1].any(), "Synthetic IoU matching failed"

    pr025 = compute_fixed_conf_pr(tp[:, 0], pr_s, pr_c, gt_c, conf_thresh=0.25)
    assert pr025[2]["precision_025"] == 1.0 and pr025[2]["recall_025"] == 1.0
    assert pr025[0]["tp"] == 0 and pr025[0]["fn"] == 1

    print("[PASS] All synthetic unit tests passed (COCO mapping, ignore-region >=50% IoA, IoU matching, PR@0.25).")


def save_visualizations(
    vis_records: List[Dict[str, object]],
    vis_dir: Path,
    conf_thresh: float = 0.25,
) -> List[str]:
    """Generate 5 side-by-side GT vs Baseline Prediction visualizations."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    # Pick 5 diverse images: high GT count, small objects, high vehicle count, mixed classes
    if len(vis_records) <= 5:
        chosen = vis_records
    else:
        by_gt = sorted(vis_records, key=lambda r: int(r["gt_count"]), reverse=True)
        by_classes = sorted(vis_records, key=lambda r: int(r["num_unique_gt_classes"]), reverse=True)
        by_small = sorted(vis_records, key=lambda r: float(r["median_gt_area"]))
        candidates = [by_gt[0], by_classes[0], by_small[0], vis_records[len(vis_records) // 3], vis_records[(2 * len(vis_records)) // 3]]
        seen = set()
        chosen = []
        for c in candidates:
            if c["image_name"] not in seen:
                seen.add(c["image_name"])
                chosen.append(c)
        for c in vis_records:
            if len(chosen) == 5:
                break
            if c["image_name"] not in seen:
                seen.add(c["image_name"])
                chosen.append(c)

    saved_files: List[str] = []
    for idx, rec in enumerate(chosen, start=1):
        img_bgr = cv2.imread(str(rec["image_path"]))
        gt_img = img_bgr.copy()
        pred_img = img_bgr.copy()

        for box, cls_id in zip(rec["gt_boxes"], rec["gt_classes"]):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(gt_img, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(gt_img, COMMON6_NAMES[int(cls_id)], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)

        for box, score, cls_id in zip(rec["pred_boxes"], rec["pred_scores"], rec["pred_classes"]):
            if float(score) < conf_thresh:
                continue
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(pred_img, (x1, y1), (x2, y2), (0, 140, 255), 2)
            txt = f"{COMMON6_NAMES[int(cls_id)]} {float(score):.2f}"
            cv2.putText(pred_img, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1, cv2.LINE_AA)

        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
        axes[0].imshow(cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Ground Truth (Common-6): {rec['image_name']} ({rec['gt_count']} boxes)")
        axes[0].axis("off")

        pred_cnt_025 = int(np.sum(np.array(rec["pred_scores"]) >= conf_thresh))
        axes[1].imshow(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Baseline Predictions (conf >= {conf_thresh}): {pred_cnt_025} boxes")
        axes[1].axis("off")

        plt.tight_layout()
        out_name = f"vis_{idx}_{Path(str(rec['image_name'])).stem}.png"
        fig.savefig(vis_dir / out_name, dpi=150)
        plt.close(fig)
        saved_files.append(out_name)

    return saved_files


def evaluate(args: argparse.Namespace) -> None:
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    dataset_root = Path(args.dataset_root)
    images_dir = dataset_root / args.split / "images"
    anns_dir = dataset_root / args.split / "annotations"
    if not images_dir.is_dir() or not anns_dir.is_dir():
        raise FileNotFoundError(f"Missing images or annotations dir under {dataset_root / args.split}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.max_images and args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    # Model initialization (timed separately from inference)
    t_init0 = time.perf_counter()
    model = YOLO(str(weights_path))
    init_time_s = time.perf_counter() - t_init0

    class_map = build_model_class_map(model.names, args.model_type)
    print(f"Loaded {weights_path} ({args.model_type}) in {init_time_s:.3f}s")
    print(f"Mapped model classes -> Common-6: { {k: f'{model.names[k]} -> {COMMON6_NAMES[v]}' for k, v in class_map.items()} }")

    # Warmup iterations
    warmup_img = cv2.imread(str(image_paths[0]))
    for _ in range(args.warmup):
        _ = model.predict(warmup_img, imgsz=args.imgsz, conf=args.conf_map, iou=args.iou, max_det=args.max_det, device=args.device, verbose=False)

    all_tp: List[np.ndarray] = []
    all_conf: List[np.ndarray] = []
    all_pred_cls: List[np.ndarray] = []
    all_target_cls: List[np.ndarray] = []

    pre_ms, infer_ms, post_ms, e2e_ms = [], [], [], []
    per_image_rows = []
    predictions_export = []
    vis_records = []
    total_ignored_preds = 0
    total_ignore_regions = 0

    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        results = model.predict(
            img,
            imgsz=args.imgsz,
            conf=args.conf_map,
            iou=args.iou,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
        )
        t1 = time.perf_counter()

        res = results[0]
        e2e_ms.append((t1 - t0) * 1000.0)
        pre_ms.append(float(res.speed["preprocess"]))
        infer_ms.append(float(res.speed["inference"]))
        post_ms.append(float(res.speed["postprocess"]))

        # Extract & map model predictions
        if res.boxes is not None and len(res.boxes) > 0:
            raw_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            raw_scores = res.boxes.conf.cpu().numpy().astype(np.float32)
            raw_cls = res.boxes.cls.cpu().numpy().astype(np.int64)
            keep_mask = np.isin(raw_cls, list(class_map.keys()))
            pred_boxes = raw_boxes[keep_mask]
            pred_scores = raw_scores[keep_mask]
            pred_classes = np.array([class_map[int(c)] for c in raw_cls[keep_mask]], dtype=np.int64)
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_scores = np.zeros((0,), dtype=np.float32)
            pred_classes = np.zeros((0,), dtype=np.int64)

        ann_path = anns_dir / f"{img_path.stem}.txt"
        gt_boxes, gt_classes, ignore_boxes = parse_visdrone_raw_annotation(ann_path)
        total_ignore_regions += len(ignore_boxes)

        pred_boxes, pred_scores, pred_classes, ignored_cnt = filter_predictions_by_ignore_regions(
            pred_boxes, pred_scores, pred_classes, ignore_boxes, ioa_threshold=0.50
        )
        total_ignored_preds += ignored_cnt

        tp_img = match_predictions(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes)

        all_tp.append(tp_img)
        all_conf.append(pred_scores)
        all_pred_cls.append(pred_classes)
        all_target_cls.append(gt_classes)

        # Per-image PR@0.25
        m025 = pred_scores >= args.conf_pr
        tp025 = int(np.sum(tp_img[m025, 0])) if np.any(m025) else 0
        fp025 = int(np.sum(~tp_img[m025, 0])) if np.any(m025) else 0
        fn025 = max(0, len(gt_boxes) - tp025)
        per_image_rows.append({
            "image": img_path.name,
            "gt_count": len(gt_boxes),
            "ignore_regions": len(ignore_boxes),
            "preds_total_0001": len(pred_boxes),
            "preds_ignored_by_region": ignored_cnt,
            "preds_025": int(np.sum(m025)),
            "tp_025": tp025,
            "fp_025": fp025,
            "fn_025": fn025,
            "e2e_ms": round(e2e_ms[-1], 2),
        })

        # Export compact predictions at conf >= 0.05 (or all >= conf_pr) to keep JSON manageable
        exp_mask = pred_scores >= 0.05
        predictions_export.append({
            "image": img_path.name,
            "detections": [
                {
                    "class_id": int(c),
                    "class_name": COMMON6_NAMES[int(c)],
                    "confidence": round(float(s), 4),
                    "bbox_xyxy": [round(float(v), 2) for v in b],
                }
                for b, s, c in zip(pred_boxes[exp_mask], pred_scores[exp_mask], pred_classes[exp_mask])
            ],
        })

        if len(gt_boxes) > 0:
            areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
            vis_records.append({
                "image_name": img_path.name,
                "image_path": str(img_path),
                "gt_count": len(gt_boxes),
                "num_unique_gt_classes": len(set(gt_classes.tolist())),
                "median_gt_area": float(np.median(areas)),
                "gt_boxes": gt_boxes.tolist(),
                "gt_classes": gt_classes.tolist(),
                "pred_boxes": pred_boxes.tolist(),
                "pred_scores": pred_scores.tolist(),
                "pred_classes": pred_classes.tolist(),
            })

        if idx % 200 == 0 or idx == len(image_paths):
            print(f"Processed {idx}/{len(image_paths)} images | avg e2e={statistics.mean(e2e_ms):.1f} ms")

    # Aggregate metrics
    tp_cat = np.concatenate(all_tp, axis=0) if all_tp else np.zeros((0, 10), dtype=bool)
    conf_cat = np.concatenate(all_conf, axis=0) if all_conf else np.zeros((0,), dtype=np.float32)
    pcls_cat = np.concatenate(all_pred_cls, axis=0) if all_pred_cls else np.zeros((0,), dtype=np.int64)
    tcls_cat = np.concatenate(all_target_cls, axis=0) if all_target_cls else np.zeros((0,), dtype=np.int64)

    _, _, _, _, _, ap, unique_classes, *_ = ap_per_class(
        tp_cat, conf_cat, pcls_cat, tcls_cat, plot=False, names=COMMON6_NAMES
    )
    ap_by_cls = {int(c): ap[i] for i, c in enumerate(unique_classes)}

    pr025 = compute_fixed_conf_pr(tp_cat[:, 0], conf_cat, pcls_cat, tcls_cat, conf_thresh=args.conf_pr)

    total_tp = sum(pr025[c]["tp"] for c in range(6))
    total_fp = sum(pr025[c]["fp"] for c in range(6))
    total_fn = sum(pr025[c]["fn"] for c in range(6))
    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    map50 = float(np.mean([ap_by_cls[c][0] if c in ap_by_cls else 0.0 for c in range(6)]))
    map50_95 = float(np.mean([float(np.mean(ap_by_cls[c])) if c in ap_by_cls else 0.0 for c in range(6)]))

    per_class_rows = []
    for c in range(6):
        ap50_c = float(ap_by_cls[c][0]) if c in ap_by_cls else 0.0
        ap50_95_c = float(np.mean(ap_by_cls[c])) if c in ap_by_cls else 0.0
        per_class_rows.append({
            "common_id": c,
            "class_name": COMMON6_NAMES[c],
            "gt_count": pr025[c]["gt_count"],
            "tp_025": pr025[c]["tp"],
            "fp_025": pr025[c]["fp"],
            "fn_025": pr025[c]["fn"],
            "precision_025": round(pr025[c]["precision_025"], 4),
            "recall_025": round(pr025[c]["recall_025"], 4),
            "mAP50": round(ap50_c, 4),
            "mAP50_95": round(ap50_95_c, 4),
        })

    metrics_summary = {
        "model_type": args.model_type,
        "weights": str(weights_path),
        "split": args.split,
        "num_images": len(image_paths),
        "imgsz": args.imgsz,
        "conf_for_pr": args.conf_pr,
        "conf_for_map": args.conf_map,
        "nms_iou": args.iou,
        "max_det": args.max_det,
        "total_gt_boxes_common6": int(len(tcls_cat)),
        "total_ignore_regions": total_ignore_regions,
        "predictions_ignored_by_ignore_regions": total_ignored_preds,
        "precision_025_micro": round(overall_prec, 4),
        "recall_025_micro": round(overall_rec, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "model_class_names": {str(k): v for k, v in model.names.items()},
        "common6_mapping": {str(k): COMMON6_NAMES[v] for k, v in class_map.items()},
    }

    avg_e2e = statistics.mean(e2e_ms)
    std_e2e = statistics.stdev(e2e_ms) if len(e2e_ms) > 1 else 0.0
    avg_infer = statistics.mean(infer_ms)
    std_infer = statistics.stdev(infer_ms) if len(infer_ms) > 1 else 0.0
    speed_summary = {
        "device": args.device,
        "warmup_iterations": args.warmup,
        "timed_images": len(image_paths),
        "model_init_time_s": round(init_time_s, 4),
        "preprocess_ms_mean": round(statistics.mean(pre_ms), 2),
        "inference_ms_mean": round(avg_infer, 2),
        "inference_ms_std": round(std_infer, 2),
        "postprocess_ms_mean": round(statistics.mean(post_ms), 2),
        "e2e_ms_mean": round(avg_e2e, 2),
        "e2e_ms_std": round(std_e2e, 2),
        "inference_fps": round(1000.0 / avg_infer, 2),
        "e2e_fps": round(1000.0 / avg_e2e, 2),
    }

    # Save JSON and CSV outputs
    (output_dir / "metrics.json").write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    (output_dir / "inference_speed.json").write_text(json.dumps(speed_summary, indent=2), encoding="utf-8")
    (output_dir / "predictions.json").write_text(json.dumps(predictions_export, indent=2), encoding="utf-8")

    with open(output_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model_type", "num_images", "precision_025_micro", "recall_025_micro", "mAP50", "mAP50_95", "e2e_ms_mean", "e2e_fps"])
        w.writeheader()
        w.writerow({
            "model_type": args.model_type,
            "num_images": len(image_paths),
            "precision_025_micro": metrics_summary["precision_025_micro"],
            "recall_025_micro": metrics_summary["recall_025_micro"],
            "mAP50": metrics_summary["mAP50"],
            "mAP50_95": metrics_summary["mAP50_95"],
            "e2e_ms_mean": speed_summary["e2e_ms_mean"],
            "e2e_fps": speed_summary["e2e_fps"],
        })

    with open(output_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    with open(output_dir / "per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        w.writeheader()
        w.writerows(per_image_rows)

    vis_files = save_visualizations(vis_records, output_dir / "visualizations", conf_thresh=args.conf_pr)

    # Write report
    per_cls_md = "\n".join(
        f"| `{r['common_id']}` | {r['class_name']} | `{r['gt_count']}` | `{r['precision_025']:.4f}` | `{r['recall_025']:.4f}` | `{r['mAP50']:.4f}` | `{r['mAP50_95']:.4f}` |"
        for r in per_class_rows
    )
    report_name = "baseline_report.md" if args.model_type == "coco" else "eval_report.md"
    report_md = f"""# Common 6-Class Evaluation Report ({args.model_type.upper()})

- **Weights:** `{weights_path}`
- **Split Evaluated:** `{args.split}` (`{len(image_paths)}` images)
- **Settings:** `imgsz={args.imgsz}`, `iou={args.iou}`, `max_det={args.max_det}`, `conf_pr={args.conf_pr}`, `conf_map={args.conf_map}`, `device={args.device}`
- **Evaluator Note:** `pycocotools` / `faster-coco-eval` were not installed in the Python 3.10.11 environment; metrics were computed using Ultralytics `ap_per_class` (101-point COCO-style interpolation over IoU `0.50:0.05:0.95`) with greedy per-class IoU matching.
- **Ignore-Region Handling:** `{total_ignore_regions}` ignore regions (`category == 0` or `score == 0`) loaded from original VisDrone annotations; `{total_ignored_preds}` predictions with `>= 50%` area overlap were excluded prior to matching.
- **Limitation:** VisDrone `van`, `tricycle`, and `awning-tricycle` are excluded from Common-6 GT; predictions on those objects (e.g., `van` predicted as `car`/`truck`) count as False Positives in Common-6 evaluation.

## Overall Common-6 Metrics
| Metric | Value |
|---|---|
| **Precision (`conf=0.25`)** | `{metrics_summary['precision_025_micro']:.4f}` |
| **Recall (`conf=0.25`)** | `{metrics_summary['recall_025_micro']:.4f}` |
| **mAP@0.5** | `{metrics_summary['mAP50']:.4f}` |
| **mAP@0.5:0.95** | `{metrics_summary['mAP50_95']:.4f}` |

## Per-Class Results
| ID | Class | GT Boxes | Precision@0.25 | Recall@0.25 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
{per_cls_md}

## Inference Speed (`{args.device}`)
- **Model Init Time:** `{speed_summary['model_init_time_s']} s`
- **Preprocess Mean:** `{speed_summary['preprocess_ms_mean']} ms`
- **Inference Mean ± Std:** `{speed_summary['inference_ms_mean']} ± {speed_summary['inference_ms_std']} ms` (`{speed_summary['inference_fps']} FPS`)
- **Postprocess Mean:** `{speed_summary['postprocess_ms_mean']} ms`
- **End-to-End Mean ± Std:** `{speed_summary['e2e_ms_mean']} ± {speed_summary['e2e_ms_std']} ms` (`{speed_summary['e2e_fps']} FPS`)

## Visualizations (`visualizations/`)
{chr(10).join(f'- `{vf}`' for vf in vis_files)}
"""
    (output_dir / report_name).write_text(report_md, encoding="utf-8")
    print(f"\nSaved all results to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Common 6-class evaluator for COCO baseline and VisDrone fine-tuned YOLOv8.")
    parser.add_argument("--run-tests", action="store_true", help="Run synthetic unit tests and exit.")
    parser.add_argument("--model-type", choices=["coco", "visdrone"], default="coco")
    parser.add_argument("--weights", type=str, default="weights/yolov8n.pt")
    parser.add_argument("--dataset-root", type=str, default="datasets/VisDrone")
    parser.add_argument("--split", type=str, default="test-dev")
    parser.add_argument("--output-dir", type=str, default="results/baseline")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-pr", type=float, default=0.25)
    parser.add_argument("--conf-map", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-images", type=int, default=0, help="Optional limit for quick debug (0 = all).")
    args = parser.parse_args()

    if args.run_tests:
        run_unit_tests()
        return

    evaluate(args)


if __name__ == "__main__":
    main()
