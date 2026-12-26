"""Unit tests for slice-based AP50 evaluation, regression gate, and ONNX latency math."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoloop.config import load_project_config
from autoloop.core.schemas import Box2D
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    parse_kitti_tracking_labels,
)
from autoloop.eval.onnx_bench import summarize_latencies_ms
from autoloop.eval.slice_eval import (
    check_regression_gate,
    compute_ap50,
    evaluate_predictions_by_slice,
)
from autoloop.models.base import Detection2D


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

    # One FP ranked above one TP -> precision drops to 0.5 at recall 1.0 -> AP = 0.5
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


def test_check_regression_gate_pass_and_fail() -> None:
    base = {
        "split": "golden_test",
        "iou_threshold": 0.5,
        "overall": {"mAP50": 0.700},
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
        "split": "golden_test",
        "iou_threshold": 0.5,
        "overall": {"mAP50": 0.730},
        "slices": {
            **base["slices"],
            "easy": {"mAP50": 0.848, "gt_count": 100},
            "hard": {"mAP50": 0.610, "gt_count": 30},
        },
    }
    gate_ok = check_regression_gate(base, cand_ok, max_easy_map_drop=0.005)
    assert gate_ok["passed"] is True
    assert gate_ok["deltas"]["hard"] == pytest.approx(0.06)

    cand_bad = {
        "split": "golden_test",
        "iou_threshold": 0.5,
        "overall": {"mAP50": 0.710},
        "slices": {**base["slices"], "easy": {"mAP50": 0.835, "gt_count": 100}},
    }
    gate_bad = check_regression_gate(base, cand_bad, max_easy_map_drop=0.005)
    assert gate_bad["passed"] is False
    assert "FAIL" in gate_bad["reason"]


def test_summarize_latencies_ms_exact_stats() -> None:
    stats = summarize_latencies_ms([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["mean_ms"] == pytest.approx(30.0)
    assert stats["p50_ms"] == pytest.approx(30.0)
    assert stats["p95_ms"] == pytest.approx(50.0)
    assert stats["fps"] == pytest.approx(33.33)
