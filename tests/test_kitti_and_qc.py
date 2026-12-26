"""Unit tests for KITTI Tracking loader, slice tagging, and Auto-QC rules."""

from __future__ import annotations

from pathlib import Path

from autoloop.config import load_project_config
from autoloop.core.geometry import parse_kitti_calib
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags


def test_synthetic_kitti_parsing_and_slice_tagging(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0000"], num_frames=6, seed=42, inject_defects=True
    )
    label_path = root / "training" / "label_02" / "0000.txt"
    frames, ignored = parse_kitti_tracking_labels(
        label_path, cfg.dataset.class_map, set(cfg.dataset.ignore_classes)
    )
    assert len(frames) == 6
    assert ignored["DontCare"] == 1

    # Track 3 is positioned at z=38m -> flagged is_far
    t3 = [o for o in frames[0] if o.track_id == 3][0]
    tag = tag_object_slices(t3, cfg.dataset.slices)
    assert tag.is_far
    assert tag.is_occluded

    # Track 1 at frame 0 is close & unoccluded -> easy
    t1 = [o for o in frames[0] if o.track_id == 1][0]
    tag1 = tag_object_slices(t1, cfg.dataset.slices)
    assert tag1.difficulty == "easy"
    assert not tag1.is_far


def test_auto_qc_detects_all_planted_defects_only(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti_defects", sequences=["0000"], num_frames=6, seed=42, inject_defects=True
    )
    calib = parse_kitti_calib(root / "training" / "calib" / "0000.txt")
    frames, _ = parse_kitti_tracking_labels(
        root / "training" / "label_02" / "0000.txt",
        cfg.dataset.class_map,
        set(cfg.dataset.ignore_classes),
    )
    velo_dir = root / "training" / "velodyne" / "0000"
    flags = run_sequence_qc(
        seq_id="0000",
        frames_objects=frames,
        calib=calib,
        velodyne_loader=lambda fid: load_velodyne_bin(velo_dir / f"{fid:06d}.bin"),
        dataset_cfg=cfg.dataset,
    )
    summary = summarize_qc_flags(flags)
    rules = summary["by_rule"]
    assert rules.get("QC_EMPTY_LIDAR_2D", 0) >= 1
    assert rules.get("QC_PROJ_3D_2D_MISMATCH", 0) >= 1
    assert rules.get("QC_TEMPORAL_TELEPORT", 0) >= 1
    assert rules.get("QC_TEMPORAL_SIZE_JITTER", 0) >= 1

    # Confirm exact planted track/frame pairs triggered
    pairs = {(f.rule_id, f.frame_id, f.track_id) for f in flags}
    assert ("QC_EMPTY_LIDAR_2D", 2, 90) in pairs
    assert ("QC_PROJ_3D_2D_MISMATCH", 2, 3) in pairs
    assert ("QC_TEMPORAL_TELEPORT", 3, 1) in pairs
    assert ("QC_TEMPORAL_SIZE_JITTER", 4, 2) in pairs


def test_auto_qc_clean_sequence_has_zero_errors(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti_clean", sequences=["0000"], num_frames=5, seed=7, inject_defects=False
    )
    calib = parse_kitti_calib(root / "training" / "calib" / "0000.txt")
    frames, _ = parse_kitti_tracking_labels(
        root / "training" / "label_02" / "0000.txt",
        cfg.dataset.class_map,
        set(cfg.dataset.ignore_classes),
    )
    velo_dir = root / "training" / "velodyne" / "0000"
    flags = run_sequence_qc(
        seq_id="0000",
        frames_objects=frames,
        calib=calib,
        velodyne_loader=lambda fid: load_velodyne_bin(velo_dir / f"{fid:06d}.bin"),
        dataset_cfg=cfg.dataset,
    )
    assert flags == []
