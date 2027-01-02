"""Unit tests for Module 3: 3D/BEV IoU, slice 3D mAP, regression gate, and benchmark."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from autoloop.config import load_project_config
from autoloop.core.geometry import compute_3d_iou, compute_bev_iou
from autoloop.core.schemas import Box3D, Detection3D
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    parse_kitti_tracking_labels,
)
from autoloop.eval.eval_3d import (
    check_regression_gate_3d,
    evaluate_predictions_3d,
    evaluate_prelabel_pipeline,
)


def test_rotated_bev_and_3d_iou_exact_geometry() -> None:
    b = Box3D(h=1.5, w=2.0, l=4.0, x=0.0, y=1.7, z=20.0, rotation_y=0.0)
    assert compute_bev_iou(b, b) == pytest.approx(1.0)
    assert compute_3d_iou(b, b) == pytest.approx(1.0)

    # 90-degree rotation of 4x2 box -> intersection is 2x2=4, union=8+8-4=12 -> IoU=1/3
    b_rot = Box3D(h=1.5, w=2.0, l=4.0, x=0.0, y=1.7, z=20.0, rotation_y=math.pi / 2.0)
    assert compute_bev_iou(b, b_rot) == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert compute_3d_iou(b, b_rot) == pytest.approx(1.0 / 3.0, abs=1e-4)

    # Vertical shift by half height -> 3D IoU = 0.5 * BEV / (2 - 0.5) = 1/3
    b_up = Box3D(h=1.5, w=2.0, l=4.0, x=0.0, y=1.7 - 0.75, z=20.0, rotation_y=0.0)
    assert compute_bev_iou(b, b_up) == pytest.approx(1.0)
    assert compute_3d_iou(b, b_up) == pytest.approx(1.0 / 3.0, abs=1e-4)


def test_evaluate_predictions_3d_and_fail_closed_gate(tmp_path: Path) -> None:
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
            Detection3D(o.canonical_class, 0.95, o.box3d, track_id=o.track_id) for o in objs
        ]
        for fid, objs in frames.items()
    }
    report = evaluate_predictions_3d(root, preds, cfg.dataset, split="golden_test")
    assert report["overall"]["mAP_3d"] == pytest.approx(1.0)
    assert report["overall"]["mAP_bev"] == pytest.approx(1.0)
    assert report["slices"]["far"]["mAP_3d"] == pytest.approx(1.0)

    # Fail-closed checks: sequence mismatch, easy drop, per-class collapse
    assert check_regression_gate_3d(report, {**report, "sequences": ["0006"]})["passed"] is False
    bad_easy = {
        **report,
        "slices": {**report["slices"], "easy": {"mAP_3d": 0.90, "gt_count": 4}},
    }
    assert check_regression_gate_3d(report, bad_easy)["passed"] is False
    bad_class = {
        **report,
        "overall": {
            **report["overall"],
            "per_class": {
                **report["overall"]["per_class"],
                "cyclist": {"gt_count": 4, "ap_3d": 0.90},
            },
        },
    }
    assert check_regression_gate_3d(report, bad_class)["passed"] is False
    assert check_regression_gate_3d(report, report)["passed"] is True


def test_end_to_end_prelabel_benchmark_smoke_on_synthetic(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti_bench", sequences=["0006"], num_frames=14, seed=42, inject_defects=False
    )
    report = evaluate_prelabel_pipeline(
        root_dir=root,
        dataset_cfg=cfg.dataset,
        prelabel_cfg=cfg.prelabel_3d,
        split="val",
        sequences_override=["0006"],
        run_missing_id=True,
    )
    assert report["total_frames"] == 14
    assert report["refined_4d"]["mean_3d_iou"] >= report["raw_prelabel"]["mean_3d_iou"]
    assert report["refinement_actions"]["ghost_rejection_rate_pct"] >= 50.0
    assert "risk_coverage" in report["track_triage"]
