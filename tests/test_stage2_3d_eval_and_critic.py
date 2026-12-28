"""Unit tests for Stage 2 rotated BEV/3D eval, 3D<->2D critic, KITTI 3D export & adapters."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from autoloop.config import load_project_config
from autoloop.core.geometry import parse_kitti_calib, project_box3d_to_2d
from autoloop.core.schemas import Box2D, Box3D
from autoloop.data.kitti3d_export import export_kitti3d_dataset
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    parse_kitti_tracking_labels,
)
from autoloop.eval.eval_3d import (
    compute_3d_iou,
    compute_bev_iou,
    evaluate_predictions_3d,
    load_predictions_3d_json,
)
from autoloop.mining.critic_3d import (
    build_stage2_mining_queue,
    compute_3d_2d_cross_modal_critic,
)
from autoloop.models.base import Detection2D, Detection3D
from autoloop.models.pointpillars import (
    MMDet3DPointPillarsAdapter,
    OpenPCDetPointPillarsAdapter,
    serialize_predictions_3d,
)


@pytest.mark.parametrize("ry", [0.0, math.pi / 4.0, -math.pi / 2.0])
def test_bev_and_3d_iou_identical_and_disjoint(ry: float) -> None:
    box = Box3D(h=1.6, w=1.8, l=4.2, x=2.0, y=1.7, z=20.0, rotation_y=ry)
    assert compute_bev_iou(box, box) == pytest.approx(1.0, abs=1e-6)
    assert compute_3d_iou(box, box) == pytest.approx(1.0, abs=1e-6)

    far = Box3D(h=1.6, w=1.8, l=4.2, x=15.0, y=1.7, z=50.0, rotation_y=ry)
    assert compute_bev_iou(box, far) == pytest.approx(0.0, abs=1e-6)
    assert compute_3d_iou(box, far) == pytest.approx(0.0, abs=1e-6)


def test_bev_iou_rotated_square_and_partial_height_3d_iou() -> None:
    sq0 = Box3D(h=2.0, w=2.0, l=2.0, x=0.0, y=1.0, z=10.0, rotation_y=0.0)
    sq90 = Box3D(h=2.0, w=2.0, l=2.0, x=0.0, y=1.0, z=10.0, rotation_y=math.pi / 2.0)
    assert compute_bev_iou(sq0, sq90) == pytest.approx(1.0, abs=1e-6)

    # Analytic IoU of 2x2 square with itself rotated 45 deg: inter = 8*(sqrt(2)-1)
    sq45 = Box3D(h=2.0, w=2.0, l=2.0, x=0.0, y=1.0, z=10.0, rotation_y=math.pi / 4.0)
    inter = 8.0 * (math.sqrt(2.0) - 1.0)
    expected = inter / (8.0 - inter)
    assert compute_bev_iou(sq0, sq45) == pytest.approx(expected, abs=1e-4)

    # Shifted vertically upward by half height (KITTI +Y down => roof at y-h)
    half_up = Box3D(h=2.0, w=2.0, l=2.0, x=0.0, y=0.0, z=10.0, rotation_y=0.0)
    # inter_h = 1.0, vol_a = vol_b = 8.0, inter_vol = 4.0, union = 12.0 -> IoU = 1/3
    assert compute_3d_iou(sq0, half_up) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_evaluate_predictions_3d_perfect_and_fail_closed_gate(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root)

    # Temporarily test val with synthetic seq 0000 mapped as val in a model copy
    test_cfg = cfg.dataset.model_copy(
        update={
            "sequence_split": cfg.dataset.sequence_split.model_copy(
                update={"val": ["0000"]}
            )
        }
    )
    frames, _ = parse_kitti_tracking_labels(
        syn_root / "training" / "label_02" / "0000.txt",
        test_cfg.class_map,
        set(test_cfg.ignore_classes),
    )
    preds = {
        ("0000", fid): [
            Detection3D(canonical_class=o.canonical_class, score=0.95, box3d=o.box3d)
            for o in objs
        ]
        for fid, objs in frames.items()
    }
    pred_path = tmp_path / "preds_3d.json"
    serialize_predictions_3d(preds, pred_path)
    loaded = load_predictions_3d_json(pred_path)

    rep = evaluate_predictions_3d(syn_root, loaded, "val", test_cfg)
    assert rep["overall"]["mAP_3d"] == pytest.approx(1.0, abs=1e-4)
    assert rep["overall"]["mAP_bev"] == pytest.approx(1.0, abs=1e-4)

    rep_pass = evaluate_predictions_3d(syn_root, loaded, "val", test_cfg, baseline_report=rep)
    assert rep_pass["regression_gate"]["passed"] is True

    # Fail-closed when baseline report is missing easy mAP_3d
    rep_fail = evaluate_predictions_3d(syn_root, loaded, "val", test_cfg, baseline_report={})
    assert rep_fail["regression_gate"]["passed"] is False


def test_cross_modal_critic_3d_2d_and_mining_queue_guards(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root)
    calib = parse_kitti_calib(syn_root / "training" / "calib" / "0000.txt")

    car_box = Box3D(h=1.5, w=1.8, l=4.2, x=0.0, y=1.65, z=18.0, rotation_y=0.0)
    proj_2d = project_box3d_to_2d(car_box, calib, cfg.dataset.image_size)
    assert proj_2d is not None

    # Perfect agreement
    ok_res = compute_3d_2d_cross_modal_critic(
        "0000",
        0,
        [Detection2D("car", 0.9, proj_2d)],
        [Detection3D("car", 0.9, car_box)],
        calib,
        cfg.dataset.image_size,
    )
    assert ok_res["matched_same_class"] == 1
    assert ok_res["cross_modal_score"] == 0.0

    # Ghost 3D (empty LiDAR) + Missed 3D + Dim outlier + Class conflict
    weird_box = Box3D(h=4.0, w=1.8, l=4.2, x=-5.0, y=1.65, z=20.0, rotation_y=0.0)
    bad_res = compute_3d_2d_cross_modal_critic(
        "0000",
        1,
        [
            Detection2D("pedestrian", 0.85, proj_2d),  # class conflict w/ car 3D
            Detection2D("cyclist", 0.80, Box2D(900, 180, 960, 260)),  # missed 3D
        ],
        [
            Detection3D("car", 0.75, car_box),
            Detection3D("car", 0.65, weird_box),  # ghost + dim outlier + empty box
        ],
        calib,
        cfg.dataset.image_size,
        pts_velo=np.empty((0, 4), dtype=np.float32),
    )
    assert bad_res["class_conflicts"] == 1
    assert bad_res["missed_3d_count"] == 1
    assert bad_res["ghost_3d_count"] == 1
    assert bad_res["dimension_outlier_count"] == 1
    assert bad_res["cross_modal_score"] > 0.4

    # Stage 2 mining queue: stride & anti-leakage
    recs = [
        {"seq_id": "0000", "frame_id": 0, "cross_modal_score": 0.9},
        {"seq_id": "0000", "frame_id": 1, "cross_modal_score": 0.89},
        {"seq_id": "0000", "frame_id": 10, "cross_modal_score": 0.7},
    ]
    q = build_stage2_mining_queue(recs, cfg.dataset, cfg.active_learning, target_k=2)
    picked_fids = [r["frame_id"] for r in q["queue"]]
    assert picked_fids == [0, 10]  # stride=5 skipped frame 1

    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        build_stage2_mining_queue(
            [{"seq_id": "0013", "frame_id": 0, "cross_modal_score": 0.9}],
            cfg.dataset,
            cfg.active_learning,
            target_k=1,
        )


def test_export_kitti3d_dataset_and_lazy_adapters(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root)
    out = tmp_path / "kitti3d"
    manifest = export_kitti3d_dataset(
        syn_root, out, cfg.dataset, pool_fraction=0.5, min_stride=2, seed=42, labels_only=True
    )
    assert manifest["format"] == "kitti_object_3d"
    assert (out / "ImageSets" / "train.txt").is_file()
    sample_map = json.loads((out / "sample_map.json").read_text(encoding="utf-8"))
    assert len(sample_map) == manifest["splits"]["train"]["frames"]
    first_lbl = next((out / "training" / "label_2").glob("*.txt"))
    for line in first_lbl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert len(line.split()) == 15

    # Lazy adapters raise clear RuntimeError when CUDA 3D libs are absent
    for adapter in (OpenPCDetPointPillarsAdapter(), MMDet3DPointPillarsAdapter()):
        with pytest.raises(RuntimeError, match="not installed|Colab"):
            adapter.predict(tmp_path / "0.bin", tmp_path / "0.txt")
