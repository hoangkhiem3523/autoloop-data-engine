"""Unit tests for real-data EDA, metadata-only QC, YOLO exporter, and Control Tower helpers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from autoloop.config import load_project_config
from autoloop.core.schemas import Box2D
from autoloop.data.eda import run_kitti_eda
from autoloop.data.kitti_tracking import create_synthetic_kitti_tracking
from autoloop.data.yolo_export import box2d_to_yolo_norm, export_yolo_dataset
from autoloop.ui.server import build_dashboard_payload, read_run_log_lines


def test_kitti_eda_and_metadata_only_qc(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti",
        sequences=["0000"],
        num_frames=6,
        seed=42,
        inject_defects=True,
    )
    # Add 2 empty oxts rows (0 objects) -> total_frames must report 8
    oxts_file = root / "training" / "oxts" / "0000.txt"
    extra = "\n".join(["49.01 8.43 112.0 " + " ".join(["0.0"] * 27)] * 2)
    oxts_file.write_text(oxts_file.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")

    full_report = run_kitti_eda(root, cfg.dataset, run_qc=True)
    assert full_report["qc_mode"] == "full_lidar_and_metadata"
    assert full_report["totals"]["total_frames"] == 8
    assert full_report["qc_summary"]["by_rule"].get("QC_EMPTY_LIDAR_2D", 0) >= 1
    assert full_report["qc_summary"]["by_rule"].get("QC_TEMPORAL_TELEPORT", 0) >= 1
    # Missing val and golden_test sequences -> balance warnings must flag them
    assert any("val" in w for w in full_report["balance_warnings"])
    assert any("golden_test" in w for w in full_report["balance_warnings"])

    # Remove velodyne -> metadata-only QC must still run without crashing
    shutil.rmtree(root / "training" / "velodyne")
    meta_report = run_kitti_eda(root, cfg.dataset, run_qc=True)
    assert meta_report["qc_mode"] == "metadata_only"
    assert meta_report["qc_summary"]["by_rule"].get("QC_EMPTY_LIDAR_2D", 0) == 0
    assert meta_report["qc_summary"]["by_rule"].get("QC_PROJ_3D_2D_MISMATCH", 0) >= 1
    assert meta_report["qc_summary"]["by_rule"].get("QC_TEMPORAL_TELEPORT", 0) >= 1
    assert meta_report["qc_summary"]["by_rule"].get("QC_TEMPORAL_SIZE_JITTER", 0) >= 1


def test_box2d_to_yolo_norm_clips_safely() -> None:
    box = Box2D(x1=-20.0, y1=10.0, x2=100.0, y2=400.0)
    cx, cy, w, h = box2d_to_yolo_norm(box, img_w=200, img_h=300)
    assert all(0.0 <= v <= 1.0 for v in (cx, cy, w, h))
    assert cx == pytest.approx(0.25)
    assert w == pytest.approx(0.5)
    assert h == pytest.approx(290.0 / 300.0)


def test_yolo_export_normalized_and_disjoint(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    # Cover all 3 frozen splits: 0000 (train_pool), 0006 (val), 0013 (golden_test)
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti",
        sequences=["0000", "0006", "0013"],
        num_frames=8,
        seed=42,
        inject_defects=False,
    )
    out1 = tmp_path / "yolo1"
    out2 = tmp_path / "yolo2"
    m1 = export_yolo_dataset(
        root, out1, cfg.dataset, cfg.active_learning, pool_fraction=0.50, labels_only=True
    )
    m2 = export_yolo_dataset(
        root, out2, cfg.dataset, cfg.active_learning, pool_fraction=0.50, labels_only=True
    )
    assert m1["selection_sha256"] == m2["selection_sha256"]
    assert m1["splits"]["train"]["sequences"] == ["0000"]
    assert m1["splits"]["val"]["sequences"] == ["0006"]
    assert m1["splits"]["golden_test"]["sequences"] == ["0013"]

    # Check data.yaml validity
    data_yaml = yaml.safe_load((out1 / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == {0: "car", 1: "pedestrian", 2: "cyclist"}

    # Check every written label coordinate is normalized in [0, 1]
    lbl_files = list((out1 / "labels").rglob("*.txt"))
    assert len(lbl_files) > 0
    for f in lbl_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            assert len(parts) == 5
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            assert cid in (0, 1, 2)
            assert all(0.0 <= v <= 1.0 for v in coords)


def test_dashboard_payload_and_safe_log_reader(tmp_path: Path) -> None:
    runs_dir = tmp_path / "logs" / "runs"
    runs_dir.mkdir(parents=True)
    sample_log = runs_dir / "valid_run_123.jsonl"
    sample_log.write_text(
        json.dumps({"event": "start"}) + "\n" + json.dumps({"event": "end"}) + "\n",
        encoding="utf-8",
    )

    lines = read_run_log_lines(tmp_path, "valid_run_123")
    assert len(lines) == 2
    assert lines[0]["event"] == "start"

    with pytest.raises(ValueError, match="Invalid run_id"):
        read_run_log_lines(tmp_path, "../secret")
    with pytest.raises(ValueError, match="Invalid run_id"):
        read_run_log_lines(tmp_path, "foo/bar")

    payload = build_dashboard_payload(project_root=Path("."), config_dir=Path("configs"))
    assert payload["name"] == "autoloop-data-engine"
    assert "dataset_layout" in payload
    assert "mining_queue" in payload
    assert "recent_runs" in payload
