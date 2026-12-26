"""Unit tests for Week 2 two-stage mining, VLM critic parser, and anti-leakage acquisition."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from autoloop.cli import app
from autoloop.config import load_project_config
from autoloop.core.geometry import cam_rect_to_velo
from autoloop.core.schemas import Box2D, Box3D, Calibration
from autoloop.data.kitti_tracking import _default_synthetic_calib, project_box3d_to_2d
from autoloop.mining.acquisition import select_active_learning_batch
from autoloop.mining.stage1_filter import (
    compute_detection_uncertainty,
    compute_frame_lidar_anomaly,
    run_stage1_gate,
)
from autoloop.mining.vlm_critic import (
    compute_cross_modal_disagreement,
    parse_vlm_response,
)
from autoloop.models.base import CriticFeedback, Detection2D


def _calib() -> Calibration:
    return _default_synthetic_calib()


def test_uncertainty_peaks_at_decision_boundary_and_entropy() -> None:
    b = Box2D(10.0, 10.0, 80.0, 80.0)
    certain = Detection2D("car", 0.96, b)
    borderline = Detection2D("car", 0.50, b)
    u_cert = compute_detection_uncertainty(certain)
    u_bord = compute_detection_uncertainty(borderline)
    assert u_bord > u_cert
    assert u_bord == pytest.approx(1.0)

    peaked_probs = Detection2D("car", 0.50, b, class_probs={"car": 0.98, "pedestrian": 0.02})
    uniform_probs = Detection2D("car", 0.50, b, class_probs={"car": 0.50, "pedestrian": 0.50})
    assert compute_detection_uncertainty(uniform_probs) > compute_detection_uncertainty(
        peaked_probs
    )


def test_lidar_anomaly_detects_ghost_box_and_missed_foreground() -> None:
    cfg, _ = load_project_config(Path("configs"))
    calib = _calib()
    img_sz = cfg.dataset.image_size

    # Clean car at x=-1.5, z=18
    car_box3d = Box3D(h=1.55, w=1.85, l=4.20, x=-1.5, y=1.70, z=18.0, rotation_y=0.0)
    car_box2d = project_box3d_to_2d(car_box3d, calib, img_sz)
    assert car_box2d is not None
    cam_pts = np.array(
        [
            [-1.5 + dx, 0.9 + dy, 18.0 + dz]
            for dx in (-0.4, 0.0, 0.4)
            for dy in (-0.2, 0.2)
            for dz in (-0.3, 0.3)
        ]
    )
    velo_pts = cam_rect_to_velo(cam_pts, calib)
    clean_det = Detection2D("car", 0.9, car_box2d)

    clean_res = compute_frame_lidar_anomaly(
        [clean_det], velo_pts, calib, cfg.dataset.geometry, img_sz
    )
    assert clean_res["lidar_available"] is True
    assert clean_res["empty_box_ratio"] == 0.0
    assert clean_res["unexplained_lidar_ratio"] == 0.0
    assert clean_res["anomaly_score"] == 0.0

    # Ghost FP box in empty sky region -> high empty_box_ratio
    ghost = Detection2D("car", 0.6, Box2D(100.0, 80.0, 170.0, 140.0))
    ghost_res = compute_frame_lidar_anomaly(
        [clean_det, ghost], velo_pts, calib, cfg.dataset.geometry, img_sz
    )
    assert ghost_res["empty_box_ratio"] == pytest.approx(0.5)
    assert ghost_res["anomaly_score"] > 0.2

    # Missed object (empty predictions while elevated foreground LiDAR exists)
    miss_res = compute_frame_lidar_anomaly([], velo_pts, calib, cfg.dataset.geometry, img_sz)
    assert miss_res["unexplained_lidar_ratio"] == pytest.approx(1.0)
    assert miss_res["anomaly_score"] >= 0.3

    # Graceful degradation when LiDAR unavailable
    no_lidar = compute_frame_lidar_anomaly([clean_det], None, calib, cfg.dataset.geometry, img_sz)
    assert no_lidar["lidar_available"] is False
    assert no_lidar["anomaly_score"] == 0.0


def test_vlm_parser_and_cross_modal_disagreement() -> None:
    raw = """Here is what I found:
```json
[
  {"label": "Van", "bbox_2d": [100, 200, 300, 600], "confidence": 0.9},
  {"label": "person", "bbox_2d": [500, 300, 560, 700], "confidence": 0.8},
  {"label": "tree", "bbox_2d": [700, 100, 800, 500], "confidence": 0.7}
]
```"""
    parsed = parse_vlm_response(
        raw, img_w=1242, img_h=375, canonical_classes=["car", "pedestrian", "cyclist"]
    )
    assert len(parsed) == 2
    assert [d.canonical_class for d in parsed] == ["car", "pedestrian"]
    # Scaled from [0..1000] to 1242x375
    assert parsed[0].box2d.x1 == pytest.approx(124.2)
    assert parsed[0].box2d.y2 == pytest.approx(225.0)

    # Full match -> disagreement 0.0
    fb_ok = compute_cross_modal_disagreement(0, parsed, parsed)
    assert fb_ok.disagreement_score == 0.0
    assert fb_ok.rationale == "full agreement"

    # Student missed pedestrian + hallucinated ghost car
    ghost = Detection2D("car", 0.5, Box2D(900.0, 100.0, 1000.0, 200.0))
    fb_bad = compute_cross_modal_disagreement(0, [parsed[0], ghost], parsed)
    assert fb_bad.disagreement_score > 0.4
    assert "VLM-only miss" in fb_bad.rationale
    assert "student-only ghost" in fb_bad.rationale

    # Class mismatch
    wrong_cls = Detection2D("cyclist", 0.8, parsed[1].box2d)
    fb_cls = compute_cross_modal_disagreement(0, [parsed[0], wrong_cls], parsed)
    assert "class mismatch" in fb_cls.rationale


def test_stage1_gate_and_acquisition_anti_leakage_and_stride() -> None:
    cfg, _ = load_project_config(Path("configs"))
    records = [
        {
            "seq_id": "0000",
            "frame_id": fid,
            "uncertainty_score": 0.9 if fid in (10, 11, 12, 20) else 0.1,
            "lidar_anomaly_score": 0.8 if fid == 20 else 0.05,
        }
        for fid in range(30)
    ]
    gate = run_stage1_gate(records, cfg.active_learning)
    assert gate["gated_count"] == 9  # 30% of 30
    assert gate["estimated_vlm_savings_pct"] == pytest.approx(70.0)

    vlm_fb = {
        ("0000", 20): CriticFeedback(20, [], 0.9, "2 VLM-only miss(es)"),
    }
    batch = select_active_learning_batch(
        gate,
        vlm_fb,
        cfg.active_learning,
        cfg.dataset,
        target_k=3,
        already_selected={("0000", 10)},
    )
    assert batch["selected_count"] == 3
    picked = sorted(item["frame_id"] for item in batch["queue"])
    assert 10 not in picked  # excluded via already_selected
    assert 20 in picked      # highest combined score
    for a, b in zip(picked, picked[1:], strict=False):
        assert abs(b - a) >= cfg.active_learning.temporal_min_stride_frames

    # Leakage guard: golden_test seq "0013" must raise ValueError
    leaked_gate = {
        "records": [
            {
                "seq_id": "0013",
                "frame_id": 0,
                "uncertainty_score": 0.9,
                "lidar_anomaly_score": 0.9,
                "gated_for_vlm": True,
            }
        ]
    }
    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        select_active_learning_batch(leaked_gate, {}, cfg.active_learning, cfg.dataset, target_k=1)


def test_cli_mine_demo_smoke(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    shutil.copytree("configs", cfg_dir)
    log_dir = (tmp_path / "logs" / "runs").as_posix()
    man_dir = (tmp_path / "logs" / "manifests").as_posix()
    (cfg_dir / "logging.yaml").write_text(
        f'level: "INFO"\nlog_dir: "{log_dir}"\nmanifest_dir: "{man_dir}"\n'
        "console_rich: false\njsonl_enabled: true\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "mining_demo"
    queue_out = tmp_path / "mining_queue.json"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "mine-demo",
            "--config-dir",
            str(cfg_dir),
            "--output-dir",
            str(out_dir),
            "--output",
            str(queue_out),
            "--target-k",
            "4",
        ],
    )
    assert res.exit_code == 0, res.output
    assert queue_out.is_file()
    payload = json.loads(queue_out.read_text(encoding="utf-8"))
    assert payload["selected_count"] == 4
    assert payload["vlm_savings_pct"] >= 65.0
