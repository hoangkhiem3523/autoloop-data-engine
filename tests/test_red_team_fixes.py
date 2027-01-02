"""Regression tests for 3D core modules (geometry, downloader, QC, 3D evaluator, CVAT I/O)."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoloop.config import load_project_config
from autoloop.core.geometry import project_box3d_to_2d
from autoloop.core.schemas import Box2D, Box3D, Detection3D, TrackObject
from autoloop.data.download_kitti import _parallel_part_paths
from autoloop.data.kitti_tracking import (
    _default_synthetic_calib,
    create_synthetic_kitti_tracking,
    load_velodyne_bin,
    parse_kitti_tracking_labels,
)
from autoloop.eval.eval_3d import check_regression_gate_3d, evaluate_predictions_3d
from autoloop.qc.rules import run_sequence_qc


def test_rt02_rt13_eval_3d_ignores_non_slice_gt_and_fail_closed_gate(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0013"], num_frames=3, seed=42, inject_defects=False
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
    # Predictions from another sequence must be ignored by golden_test evaluator
    preds[("0000", 0)] = [Detection3D("car", 0.99, Box3D(1.5, 1.8, 4.0, 0.0, 1.7, 20.0, 0.0))]

    report = evaluate_predictions_3d(root, preds, cfg.dataset, split="golden_test")
    assert report["overall"]["mAP_3d"] == pytest.approx(1.0)
    assert report["slices"]["far"]["gt_count"] > 0
    assert report["slices"]["far"]["mAP_3d"] == pytest.approx(1.0)

    assert check_regression_gate_3d(report, {**report, "sequences": ["0006"]})["passed"] is False
    bad_easy = {
        **report,
        "slices": {**report["slices"], "easy": {"mAP_3d": float("nan"), "gt_count": 3}},
    }
    assert check_regression_gate_3d(report, bad_easy)["passed"] is False


def test_rt10_near_plane_edge_clipping() -> None:
    calib = _default_synthetic_calib()
    close_box = Box3D(h=1.6, w=1.9, l=4.5, x=0.0, y=1.5, z=1.0, rotation_y=0.0)
    proj = project_box3d_to_2d(close_box, calib, (1242, 375))
    assert proj is not None
    assert proj.is_valid


def test_rt12_parallel_part_paths_include_connection_count(tmp_path: Path) -> None:
    dest = tmp_path / "file.zip"
    p4 = _parallel_part_paths(dest, 4, 1000)
    p8 = _parallel_part_paths(dest, 8, 1000)
    assert len(set(p4).intersection(set(p8))) == 0


def test_rt20_rt24_qc_duplicate_and_corrupt_velo(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    calib = _default_synthetic_calib()
    b2d = Box2D(400.0, 150.0, 500.0, 230.0)
    b3d = Box3D(1.5, 1.8, 4.0, 0.0, 1.7, 20.0, 0.0)
    dup_frames = {
        0: [
            TrackObject(0, 5, "Car", "car", 0.0, 0, 0.0, b2d, b3d),
            TrackObject(0, 5, "Car", "car", 0.0, 0, 0.0, b2d, b3d),
        ]
    }
    flags = run_sequence_qc("0000", dup_frames, calib, None, cfg.dataset)
    assert any(f.rule_id == "QC_DUPLICATE_TRACK_ID" for f in flags)

    bad_bin = tmp_path / "corrupt.bin"
    bad_bin.write_bytes(b"\x00\x01\x02\x03\x04")
    with pytest.raises(ValueError):
        load_velodyne_bin(bad_bin)
