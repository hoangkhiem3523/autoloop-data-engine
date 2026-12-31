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


def test_export_kitti3d_object_calib_testing_mirror_and_full_pool(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root, sequences=["0000", "0013"], num_frames=4)
    out = tmp_path / "kitti3d_full"
    manifest = export_kitti3d_dataset(
        syn_root,
        out,
        cfg.dataset,
        pool_fraction=0.5,
        min_stride=2,
        seed=42,
        labels_only=False,
        export_full_pool=True,
    )

    assert manifest["splits"]["train"]["frames"] == 2
    assert manifest["splits"]["test"]["frames"] == 4
    assert manifest["splits"]["train_pool"]["frames"] == 4

    pool_ids = (out / "ImageSets" / "train_pool.txt").read_text(encoding="utf-8").splitlines()
    test_ids = (out / "ImageSets" / "test.txt").read_text(encoding="utf-8").splitlines()
    assert len(pool_ids) == 4
    assert len(test_ids) == 4

    # Verify KITTI Object colon-delimited calib headers in both training/ and testing/
    for folder in ("training", "testing"):
        calib_files = list((out / folder / "calib").glob("*.txt"))
        assert len(calib_files) > 0
        sample_calib = calib_files[0]
        raw = sample_calib.read_text(encoding="utf-8")
        lines = raw.splitlines()
        assert lines[0].startswith("P0:")
        assert lines[2].startswith("P2:")
        assert lines[4].startswith("R0_rect:")
        assert lines[5].startswith("Tr_velo_to_cam:")
        assert lines[6].startswith("Tr_imu_to_velo:")
        assert "\nR_rect " not in raw
        assert "\nTr_velo_cam " not in raw
        parsed = parse_kitti_calib(sample_calib)
        assert parsed.P2.shape == (3, 4)

    # Verify test samples mirrored under testing/{calib,velodyne,image_2}
    for sid in test_ids:
        assert (out / "testing" / "calib" / f"{sid}.txt").is_file()
        assert (out / "testing" / "velodyne" / f"{sid}.bin").is_file()
        assert (out / "testing" / "image_2" / f"{sid}.png").is_file()


def test_convert_openpcdet_annos_and_pkl_split_filtering(tmp_path: Path) -> None:
    import pickle

    from autoloop.models.pointpillars import (
        convert_openpcdet_annos_to_autoloop,
        convert_openpcdet_pkl_to_autoloop_json,
    )

    sample_map = {
        "000000": {"seq_id": "0000", "frame_id": 0, "split": "train"},
        "000001": {"seq_id": "0000", "frame_id": 1, "split": "train_pool"},
        "000002": {"seq_id": "0006", "frame_id": 0, "split": "val"},
        "000003": {"seq_id": "0013", "frame_id": 0, "split": "test"},
    }
    annos = [
        {
            "frame_id": sid,
            "name": np.array(["Car", "Truck"]),
            "score": np.array([0.88, 0.99]),
            "dimensions": np.array([[4.2, 1.5, 1.8], [7.0, 3.0, 2.5]]),
            "location": np.array([[1.0, 1.7, 15.0], [2.0, 1.7, 25.0]]),
            "rotation_y": np.array([0.1, 0.0]),
        }
        for sid in sample_map
    ]

    val_recs = convert_openpcdet_annos_to_autoloop(annos, sample_map, split_filter="val")
    assert [(r["seq_id"], r["frame_id"]) for r in val_recs] == [("0006", 0)]
    assert len(val_recs[0]["detections"]) == 1  # Truck dropped
    assert val_recs[0]["detections"][0]["box3d"]["l"] == pytest.approx(4.2)
    assert val_recs[0]["detections"][0]["box3d"]["h"] == pytest.approx(1.5)
    assert val_recs[0]["detections"][0]["box3d"]["w"] == pytest.approx(1.8)

    pool_recs = convert_openpcdet_annos_to_autoloop(
        annos, sample_map, split_filter=("train", "train_pool")
    )
    assert [(r["seq_id"], r["frame_id"]) for r in pool_recs] == [("0000", 0), ("0000", 1)]

    pkl_path = tmp_path / "result.pkl"
    smap_path = tmp_path / "sample_map.json"
    out_json = tmp_path / "preds_test.json"
    pkl_path.write_bytes(pickle.dumps(annos))
    smap_path.write_text(json.dumps(sample_map), encoding="utf-8")
    count = convert_openpcdet_pkl_to_autoloop_json(
        pkl_path, smap_path, out_json, split_filter="test"
    )
    assert count == 1
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded[0]["seq_id"] == "0013"


def test_evaluate_predictions_3d_ignores_person_and_dontcare(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root, num_frames=1, inject_defects=False)
    # Remove tiny 64x32 dummy PNG so image size resolves to calib-matched cfg.dataset.image_size
    (syn_root / "training" / "image_02" / "0000" / "000000.png").unlink()
    calib = parse_kitti_calib(syn_root / "training" / "calib" / "0000.txt")

    person_box = Box3D(h=1.70, w=0.65, l=0.70, x=-4.0, y=1.70, z=15.0, rotation_y=0.0)
    person_2d = project_box3d_to_2d(person_box, calib, cfg.dataset.image_size)
    assert person_2d is not None

    dc_car = Box3D(h=1.55, w=1.85, l=4.20, x=5.0, y=1.70, z=22.0, rotation_y=0.0)
    dc_2d = project_box3d_to_2d(dc_car, calib, cfg.dataset.image_size)
    assert dc_2d is not None

    lbl_path = syn_root / "training" / "label_02" / "0000.txt"
    extra_lines = [
        f"0 91 Person 0.00 0 0.00 {person_2d.x1:.2f} {person_2d.y1:.2f} "
        f"{person_2d.x2:.2f} {person_2d.y2:.2f} "
        f"{person_box.h:.2f} {person_box.w:.2f} {person_box.l:.2f} "
        f"{person_box.x:.2f} {person_box.y:.2f} {person_box.z:.2f} {person_box.rotation_y:.3f}",
        f"0 -1 DontCare -1 -1 -10.00 {dc_2d.x1 - 5:.2f} {dc_2d.y1 - 5:.2f} "
        f"{dc_2d.x2 + 5:.2f} {dc_2d.y2 + 5:.2f} "
        "-1.00 -1.00 -1.00 -1000.00 -1000.00 -1000.00 -10.00",
    ]
    lbl_path.write_text(
        lbl_path.read_text(encoding="utf-8") + "\n".join(extra_lines) + "\n",
        encoding="utf-8",
    )

    test_cfg = cfg.dataset.model_copy(
        update={
            "sequence_split": cfg.dataset.sequence_split.model_copy(update={"val": ["0000"]})
        }
    )
    frames, _ = parse_kitti_tracking_labels(
        lbl_path, test_cfg.class_map, set(test_cfg.ignore_classes)
    )
    preds = {
        ("0000", 0): [
            *[
                Detection3D(canonical_class=o.canonical_class, score=0.95, box3d=o.box3d)
                for o in frames[0]
            ],
            Detection3D(canonical_class="pedestrian", score=0.80, box3d=person_box),
            Detection3D(canonical_class="car", score=0.75, box3d=dc_car),
        ]
    }
    rep = evaluate_predictions_3d(syn_root, preds, "val", test_cfg)
    assert rep["overall"]["per_class_3d"]["pedestrian"]["fp"] == 0
    assert rep["overall"]["per_class_3d"]["car"]["fp"] == 0
    assert rep["overall"]["mAP_3d"] == pytest.approx(1.0, abs=1e-4)
    assert rep["overall"]["mAP_bev"] == pytest.approx(1.0, abs=1e-4)


def test_cross_modal_critic_3d_2d_suppresses_dontcare_boxes(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root, num_frames=1, inject_defects=False)
    # Remove tiny 64x32 dummy PNG so image size resolves to calib-matched cfg.dataset.image_size
    (syn_root / "training" / "image_02" / "0000" / "000000.png").unlink()
    calib = parse_kitti_calib(syn_root / "training" / "calib" / "0000.txt")

    ghost_3d = Box3D(h=1.5, w=1.8, l=4.2, x=-3.5, y=1.65, z=25.0, rotation_y=0.0)
    ghost_2d = project_box3d_to_2d(ghost_3d, calib, cfg.dataset.image_size)
    assert ghost_2d is not None
    missed_2d = Box2D(x1=950.0, y1=160.0, x2=1020.0, y2=210.0)

    res = compute_3d_2d_cross_modal_critic(
        "0000",
        0,
        [Detection2D("car", 0.85, missed_2d)],
        [Detection3D("car", 0.80, ghost_3d)],
        calib,
        cfg.dataset.image_size,
        ignore_boxes=[ghost_2d, missed_2d],
    )
    assert res["ghost_3d_count"] == 0
    assert res["ghost_3d_ignored_in_dontcare"] == 1
    assert res["missed_3d_count"] == 0
    assert res["missed_3d_ignored_in_dontcare"] == 1
    assert res["cross_modal_score"] == 0.0


def test_sync_openpcdet_artifacts_copies_ckpt_eval_and_logs(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path("training/colab/05_train_pointpillars.py")
    spec = importlib.util.spec_from_file_location("train_pp", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pcdet_root = tmp_path / "OpenPCDet"
    cfg_file = Path("tools/cfgs/kitti_models/pointpillar.yaml")
    out_dir = tmp_path / "drive" / "pointpillars_seed10"
    src_run = pcdet_root / "output" / "kitti_models" / "pointpillar" / "pointpillars_seed10"
    (src_run / "ckpt").mkdir(parents=True)
    (src_run / "eval" / "epoch_40" / "val" / "default").mkdir(parents=True)
    (src_run / "ckpt" / "checkpoint_epoch_40.pth").write_bytes(b"ckpt")
    (src_run / "eval" / "epoch_40" / "val" / "default" / "result.pkl").write_bytes(b"pkl")
    (src_run / "log_train_2027.log").write_text("ok", encoding="utf-8")

    counts = mod.sync_openpcdet_artifacts(pcdet_root, cfg_file, out_dir)
    assert counts == {"ckpt_files": 1, "eval_files": 1, "log_files": 1}
    assert (out_dir / "ckpt" / "checkpoint_epoch_40.pth").is_file()
    assert (out_dir / "eval" / "epoch_40" / "val" / "default" / "result.pkl").is_file()
    assert (out_dir / "log_train_2027.log").is_file()
