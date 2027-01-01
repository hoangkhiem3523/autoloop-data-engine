"""Unit tests for real-data EDA and metadata-only Auto-QC."""

from __future__ import annotations

import shutil
from pathlib import Path

from autoloop.config import load_project_config
from autoloop.data.eda import run_kitti_eda
from autoloop.data.kitti_tracking import create_synthetic_kitti_tracking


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
