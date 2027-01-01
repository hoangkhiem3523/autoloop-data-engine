"""Unit tests for slice AP50 evaluation, regression gate, yolo_infer, and mining ablation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoloop.config import load_project_config
from autoloop.core.schemas import Box2D, Detection2D
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    parse_kitti_tracking_labels,
)
from autoloop.eval.slice_eval import (
    calibrate_operating_conf_threshold,
    check_regression_gate,
    compute_ap50,
    evaluate_mining_ablation,
    evaluate_predictions_by_slice,
)
from autoloop.eval.yolo_infer import format_ultralytics_boxes, validate_model_class_names


def test_compute_ap50_exact_cases() -> None:
    gt = {("0000", 0): [Box2D(0.0, 0.0, 100.0, 100.0)]}

    perfect = compute_ap50(gt, {("0000", 0): [(0.9, Box2D(0.0, 0.0, 100.0, 100.0))]})
    assert perfect["ap50"] == pytest.approx(1.0)
    assert perfect["recall"] == pytest.approx(1.0)
    assert perfect["precision"] == pytest.approx(1.0)

    miss = compute_ap50(gt, {("0000", 0): [(0.9, Box2D(200.0, 200.0, 300.0, 300.0))]})
    assert miss["ap50"] == pytest.approx(0.0)
    assert miss["fp"] == 1
    assert miss["fn"] == 1

    half = compute_ap50(
        gt,
        {
            ("0000", 0): [
                (0.95, Box2D(300.0, 300.0, 400.0, 400.0)),
                (0.80, Box2D(0.0, 0.0, 100.0, 100.0)),
            ]
        },
    )
    assert half["ap50"] == pytest.approx(0.5)
    assert half["recall"] == pytest.approx(1.0)


def test_evaluate_predictions_by_slice_perfect_match(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0013"], num_frames=4, seed=42, inject_defects=False
    )
    frames, _ = parse_kitti_tracking_labels(
        root / "training" / "label_02" / "0013.txt",
        cfg.dataset.class_map,
        set(cfg.dataset.ignore_classes),
    )
    preds = {
        ("0013", fid): [
            Detection2D(canonical_class=o.canonical_class, score=0.95, box2d=o.box2d) for o in objs
        ]
        for fid, objs in frames.items()
    }
    report = evaluate_predictions_by_slice(root, preds, cfg.dataset, split="golden_test")
    assert report["overall"]["mAP50"] == pytest.approx(1.0)
    assert report["slices"]["easy"]["gt_count"] > 0
    assert report["slices"]["easy"]["mAP50"] == pytest.approx(1.0)
    assert report["slices"]["far"]["gt_count"] > 0
    assert report["slices"]["occluded"]["gt_count"] > 0


def test_check_regression_gate_easy_and_per_class_floor() -> None:
    base = {
        "split": "golden_test",
        "iou_threshold": 0.5,
        "overall": {
            "mAP50": 0.700,
            "per_class": {
                "car": {"ap50": 0.80, "gt_count": 100},
                "cyclist": {"ap50": 0.50, "gt_count": 20},
            },
        },
        "slices": {
            "easy": {"mAP50": 0.850, "gt_count": 100},
            "moderate": {"mAP50": 0.680, "gt_count": 50},
            "hard": {"mAP50": 0.550, "gt_count": 30},
            "occluded": {"mAP50": 0.520, "gt_count": 40},
            "truncated": {"mAP50": 0.500, "gt_count": 10},
            "far": {"mAP50": 0.450, "gt_count": 25},
            "small": {"mAP50": 0.400, "gt_count": 20},
        },
    }
    cand_ok = {
        **base,
        "overall": {
            "mAP50": 0.730,
            "per_class": {
                "car": {"ap50": 0.83, "gt_count": 100},
                "cyclist": {"ap50": 0.49, "gt_count": 20},
            },
        },
        "slices": {
            **base["slices"],
            "easy": {"mAP50": 0.848, "gt_count": 100},
            "hard": {"mAP50": 0.610, "gt_count": 30},
        },
    }
    gate_ok = check_regression_gate(base, cand_ok, max_easy_map_drop=0.005)
    assert gate_ok["passed"] is True
    assert gate_ok["deltas"]["hard"] == pytest.approx(0.06)

    cand_easy_drop = {
        **cand_ok,
        "slices": {**base["slices"], "easy": {"mAP50": 0.835, "gt_count": 100}},
    }
    gate_easy = check_regression_gate(base, cand_easy_drop, max_easy_map_drop=0.005)
    assert gate_easy["passed"] is False
    assert "FAIL" in gate_easy["reason"]

    # Easy improves, but scarce cyclist collapses > 0.030 -> must fail closed!
    cand_cyc_drop = {
        **cand_ok,
        "overall": {
            "mAP50": 0.720,
            "per_class": {
                "car": {"ap50": 0.85, "gt_count": 100},
                "cyclist": {"ap50": 0.45, "gt_count": 20},
            },
        },
    }
    gate_cls = check_regression_gate(
        base, cand_cyc_drop, max_easy_map_drop=0.005, max_per_class_map_drop=0.030
    )
    assert gate_cls["passed"] is False
    assert "per-class collapse" in gate_cls["reason"]


def test_format_ultralytics_boxes_and_class_validation() -> None:
    xyxy = np.array([[10.0, 20.0, 110.0, 220.0], [50.0, 50.0, 40.0, 90.0], [0.0, 0.0, 10.0, 10.0]])
    confs = np.array([0.876543, 0.9, 0.7])
    cls_ids = np.array([0, 1, 9])
    out = format_ultralytics_boxes(xyxy, confs, cls_ids, ["car", "pedestrian", "cyclist"])
    assert len(out) == 1
    assert out[0]["canonical_class"] == "car"
    assert out[0]["score"] == pytest.approx(0.87654)
    assert out[0]["box2d"] == [10.0, 20.0, 110.0, 220.0]

    coco_model = SimpleNamespace(names={0: "person", 1: "bicycle", 2: "car"})
    with pytest.raises(ValueError, match="do not match"):
        validate_model_class_names(coco_model, ["car", "pedestrian", "cyclist"])
    kitti_model = SimpleNamespace(names={0: "car", 1: "pedestrian", 2: "cyclist"})
    validate_model_class_names(kitti_model, ["car", "pedestrian", "cyclist"])


def test_calibrate_and_evaluate_mining_ablation(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti_ab", sequences=["0006"], num_frames=10, seed=42, inject_defects=False
    )
    frames, _ = parse_kitti_tracking_labels(
        root / "training" / "label_02" / "0006.txt",
        cfg.dataset.class_map,
        set(cfg.dataset.ignore_classes),
    )
    # Frames 0 and 1 have missed car + ghost box; frames 2..9 are clean
    preds: dict[tuple[str, int], list[Detection2D]] = {}
    oracle_scores: dict[tuple[str, int], float] = {}
    for fid in range(10):
        key = ("0006", fid)
        clean = [
            Detection2D(canonical_class=o.canonical_class, score=0.90, box2d=o.box2d)
            for o in frames[fid]
        ]
        if fid in (0, 1):
            preds[key] = [*clean[1:], Detection2D("car", 0.30, Box2D(10.0, 10.0, 50.0, 50.0))]
            oracle_scores[key] = 1.0
        else:
            preds[key] = clean
            oracle_scores[key] = 0.0

    cal = calibrate_operating_conf_threshold(root, preds, cfg.dataset, split="val")
    assert cal["best_conf_thresh"] >= 0.35  # filters out the 0.30 ghost boxes

    rep = evaluate_mining_ablation(
        root_dir=root,
        dataset_cfg=cfg.dataset,
        frame_predictions=preds,
        score_strategies={"oracle": oracle_scores},
        conf_thresh=0.20,
        split_keys=[("0006", fid) for fid in range(10)],
    )
    assert rep["strategies"]["oracle"]["error_recall_at_20"] == pytest.approx(1.0)
    assert rep["strategies"]["oracle"]["lift_at_20"] == pytest.approx(5.0)
    best_95 = rep["strategies"]["oracle"]["max_coverage_at_box_prec_95"]
    assert best_95 is not None
    assert best_95["micro_box_precision"] >= 0.95
    # 8 clean frames (24/24=100%) + 1 error frame (26/27=96.3% >= 95%), 10th drops to 93.3%
    assert best_95["coverage_pct"] == pytest.approx(90.0)
