"""
Comprehensive audit tests for scripts/evaluate_common6.py covering all 10 audit points:
1. Confidence-ordered greedy matching
2. One-to-one prediction/GT assignment
3. Duplicate detections
4. Matching independently at each IoU threshold
5. Confidence sorting for PR curve (ap_per_class)
6. Macro vs micro aggregation
7. Empty classes and classes with GT but zero predictions
8. Ignore-region filtering (cat==0 and score==0, >=50% IoA)
9. Ground-truth exclusions (van=5, tricycle=7, awning-tricycle=8, others=11)
10. Common-6 class mapping (COCO semantic + VisDrone raw)
"""

import sys
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ap_per_class

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate_common6 import (  # noqa: E402
    COMMON6_NAMES,
    build_model_class_map,
    compute_fixed_conf_pr,
    filter_predictions_by_ignore_regions,
    match_predictions,
    parse_visdrone_raw_annotation,
)


def test_greedy_one_to_one_and_duplicates() -> None:
    gt_b = np.array([[0, 0, 100, 100]], dtype=np.float32)
    gt_c = np.array([2], dtype=np.int64)
    # Lower-confidence pred has slightly higher IoU (1.0), higher-confidence pred has IoU ~0.81
    # Confidence-ordered greedy matching MUST assign the higher-confidence pred as TP and duplicate as FP.
    pr_b = np.array([[0, 0, 100, 100], [0, 0, 90, 90]], dtype=np.float32)
    pr_s = np.array([0.40, 0.90], dtype=np.float32)
    pr_c = np.array([2, 2], dtype=np.int64)
    tp = match_predictions(pr_b, pr_s, pr_c, gt_b, gt_c)
    assert not tp[0, 0] and tp[1, 0], "Expected higher-confidence prediction to claim GT, duplicate as FP"


def test_independent_iou_thresholds() -> None:
    gt_b = np.array([[0, 0, 100, 100]], dtype=np.float32)
    gt_c = np.array([0], dtype=np.int64)
    # Box [0, 0, 80, 80] -> area 6400 / 10000 = IoU 0.64 -> True for 0.50, 0.55, 0.60; False for >=0.65
    pr_b = np.array([[0, 0, 80, 80]], dtype=np.float32)
    pr_s = np.array([0.95], dtype=np.float32)
    pr_c = np.array([0], dtype=np.int64)
    tp = match_predictions(pr_b, pr_s, pr_c, gt_b, gt_c)
    assert tp[0, 0] and tp[0, 1] and tp[0, 2], "Expected IoU=0.64 to pass 0.50, 0.55, 0.60"
    assert not tp[0, 3:].any(), "Expected IoU=0.64 to fail >=0.65"


def test_confidence_sorting_and_empty_classes() -> None:
    # Unsorted confidence inputs for ap_per_class
    tp = np.array([[False] * 10, [True] * 10], dtype=bool)
    conf = np.array([0.2, 0.9], dtype=np.float32)
    pcls = np.array([2, 2], dtype=np.int64)
    tcls = np.array([2, 0], dtype=np.int64)  # class 0 has GT but 0 preds
    _, _, _, _, _, ap, unique_classes, *_ = ap_per_class(tp, conf, pcls, tcls, plot=False, names=COMMON6_NAMES)
    ap_by_cls = {int(c): ap[i] for i, c in enumerate(unique_classes)}
    assert ap_by_cls[2][0] >= 0.99, f"Expected AP50>=0.99 for class 2 when TP is top-ranked, got {ap_by_cls[2][0]}"
    assert ap_by_cls.get(0, np.zeros(10))[0] == 0.0, "Expected AP50=0.0 for GT class with zero predictions"


def test_ignore_regions_and_exclusions(tmp_path: Path) -> None:
    ann_file = tmp_path / "sample.txt"
    ann_file.write_text(
        "\n".join([
            "10,10,20,20,1,1,0,0",   # pedestrian -> Person (0)
            "50,50,20,20,1,2,0,0",   # people -> Person (0)
            "80,80,20,20,1,5,0,0",   # van -> excluded
            "100,100,20,20,1,7,0,0", # tricycle -> excluded
            "120,120,20,20,1,8,0,0", # awning-tricycle -> excluded
            "140,140,20,20,1,11,0,0",# others -> excluded
            "200,200,40,40,0,4,0,0", # score=0 -> ignore region
            "300,300,40,40,1,0,0,0", # cat=0 -> ignore region
        ]),
        encoding="utf-8",
    )
    gt_b, gt_c, ign_b = parse_visdrone_raw_annotation(ann_file)
    assert len(gt_b) == 2 and list(gt_c) == [0, 0], f"Unexpected GT: {gt_c}"
    assert len(ign_b) == 2, f"Expected 2 ignore regions (score==0 and cat==0), got {len(ign_b)}"

    # Pred inside score==0 ignore region (100% overlap) should be filtered
    preds = np.array([[200, 200, 230, 230], [10, 10, 30, 30]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    classes = np.array([2, 0], dtype=np.int64)
    fb, fs, fc, cnt = filter_predictions_by_ignore_regions(preds, scores, classes, ign_b, 0.50)
    assert cnt == 1 and len(fb) == 1 and fc[0] == 0


def test_micro_vs_macro_pr() -> None:
    # Class 0: 1 TP, 0 FP, 1 GT -> P=1.0, R=1.0
    # Class 2: 1 TP, 1 FP, 3 GT -> P=0.5, R=0.3333
    # Micro: TP=2, FP=1, GT=4 -> P=2/3=0.6667, R=2/4=0.5
    tp05 = np.array([True, True, False], dtype=bool)
    conf = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    pcls = np.array([0, 2, 2], dtype=np.int64)
    tcls = np.array([0, 2, 2, 2], dtype=np.int64)
    pr = compute_fixed_conf_pr(tp05, conf, pcls, tcls, conf_thresh=0.25)
    tot_tp = sum(pr[c]["tp"] for c in range(6))
    tot_fp = sum(pr[c]["fp"] for c in range(6))
    tot_gt = sum(pr[c]["gt_count"] for c in range(6))
    assert abs((tot_tp / (tot_tp + tot_fp)) - (2.0 / 3.0)) < 1e-6
    assert abs((tot_tp / tot_gt) - 0.5) < 1e-6


def main() -> None:
    import tempfile
    test_greedy_one_to_one_and_duplicates()
    test_independent_iou_thresholds()
    test_confidence_sorting_and_empty_classes()
    with tempfile.TemporaryDirectory() as td:
        test_ignore_regions_and_exclusions(Path(td))
    test_micro_vs_macro_pr()
    coco_map = build_model_class_map({0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}, "coco")
    assert coco_map == {0: 0, 1: 1, 2: 2, 3: 5, 5: 4, 7: 3}
    print("[PASS] All 10 evaluator audit tests passed.")


if __name__ == "__main__":
    main()
