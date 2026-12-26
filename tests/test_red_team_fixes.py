"""Regression tests covering critical, high, and medium adversarial red-team findings."""

from __future__ import annotations

import json
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from autoloop.config import load_project_config
from autoloop.core.geometry import project_box3d_to_2d
from autoloop.core.schemas import Box2D, Box3D, TrackObject
from autoloop.data.download_kitti import _parallel_part_paths
from autoloop.data.kitti_tracking import (
    _default_synthetic_calib,
    create_synthetic_kitti_tracking,
    load_velodyne_bin,
    parse_kitti_tracking_labels,
)
from autoloop.data.nuscenes_adapter import safe_extract_tar_gz
from autoloop.data.round_builder import build_active_learning_round
from autoloop.data.sea_motorbike import audit_sea_yolo_dir, probe_hf_dataset_files
from autoloop.data.yolo_export import export_yolo_dataset
from autoloop.eval.slice_eval import check_regression_gate, evaluate_predictions_by_slice
from autoloop.mining.vlm_critic import build_vlm_critic_prompt, parse_vlm_response
from autoloop.models.base import Detection2D
from autoloop.offboard.track4d import (
    _box_cam_to_world,
    _box_world_to_cam,
    _oxts_euler_to_rot,
    aggregate_track_local_multisweep,
    rts_smooth_track_3d,
)
from autoloop.qc.rules import run_sequence_qc
from autoloop.review.store import BoxOverrideItem, ReviewDecision, append_review_decision
from autoloop.ui.server import _make_handler


def test_rt01_safe_extract_blocks_symlink_and_prefix_escape(tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo(name="link_escape")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(ValueError, match="Unsafe tar member|symlink|link"):
        safe_extract_tar_gz(archive, tmp_path / "out")

    archive_dotdot = tmp_path / "dotdot.tar.gz"
    with tarfile.open(archive_dotdot, "w:gz") as tf:
        info = tarfile.TarInfo(name="../out_evil/pwn.txt")
        data = b"x"
        info.size = len(data)
        import io

        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="Unsafe tar|traversal|outside"):
        safe_extract_tar_gz(archive_dotdot, tmp_path / "out")


def test_rt02_rt13_slice_eval_ignores_non_slice_gt_and_fail_closed_gate(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0013"], num_frames=3, seed=42, inject_defects=False
    )
    frames, _ = parse_kitti_tracking_labels(
        root / "training" / "label_02" / "0013.txt",
        cfg.dataset.class_map,
        set(cfg.dataset.ignore_classes),
    )
    # Perfect predictions on golden_test PLUS a bogus prediction on train_pool seq 0000
    preds = {
        ("0013", fid): [
            Detection2D(canonical_class=o.canonical_class, score=0.95, box2d=o.box2d) for o in objs
        ]
        for fid, objs in frames.items()
    }
    preds[("0000", 0)] = [Detection2D("car", 0.99, Box2D(0.0, 0.0, 50.0, 50.0))]

    report = evaluate_predictions_by_slice(root, preds, cfg.dataset, split="golden_test")
    assert report["overall"]["mAP50"] == pytest.approx(1.0)
    # Shared frame with easy + far car must still give far mAP50 == 1.0 (not penalized!)
    assert report["slices"]["far"]["gt_count"] > 0
    assert report["slices"]["far"]["mAP50"] == pytest.approx(1.0)

    # Gate must fail closed on split mismatch, iou mismatch, or empty easy GT
    mismatched_split = {**report, "split": "val"}
    assert check_regression_gate(report, mismatched_split)["passed"] is False
    mismatched_iou = {**report, "iou_threshold": 0.75}
    assert check_regression_gate(report, mismatched_iou)["passed"] is False
    empty_easy = {
        **report,
        "slices": {**report["slices"], "easy": {"mAP50": 0.0, "gt_count": 0}},
    }
    assert check_regression_gate(report, empty_easy)["passed"] is False


def test_rt03_oxts_roundtrip_and_static_parked_car_world_frame() -> None:
    # Simulate ego moving forward at +15 m/s along world X while viewing a stationary parked car
    n = 20
    frames = list(range(n))
    parked_world = np.array([30.0, 2.5, 0.0], dtype=np.float64)
    parked_yaw_world = 0.25

    world_positions = []
    world_yaws = []
    for k in range(n):
        t_wc = np.eye(4, dtype=np.float64)
        # Rotate slightly to confirm rotation handling works in both directions
        t_wc[:3, :3] = _oxts_euler_to_rot(0.01, -0.005, 0.05) @ np.array(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
        )
        t_wc[:3, 3] = np.array([1.5 * k, 0.0, 0.0], dtype=np.float64)
        p_cam, ry_cam = _box_world_to_cam(parked_world, parked_yaw_world, t_wc)
        p_back, yaw_back = _box_cam_to_world(p_cam, ry_cam, t_wc)
        assert np.allclose(p_back, parked_world, atol=1e-9)
        # Small roll/pitch (0.01/-0.005 rad) projects slightly off camera XZ plane (~6e-5 rad)
        assert np.isclose(np.sin(yaw_back - parked_yaw_world), 0.0, atol=1e-3)
        world_positions.append(p_back)
        world_yaws.append(yaw_back)

    rng = np.random.default_rng(7)
    dims = np.tile([1.55, 1.85, 4.20], (n, 1))
    sm = rts_smooth_track_3d(
        frames,
        np.vstack(world_positions) + rng.normal(0.0, 0.03, size=(n, 3)),
        np.array(world_yaws),
        dims,
        dt=0.1,
    )
    assert sm["motion_state"] == "static"
    assert sm["median_speed_mps"] < 0.5


def test_rt11_rt17_rts_validation_and_gap_aware_multisweep() -> None:
    pos = np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 11.0]])
    yaws = np.array([0.0, 0.0])
    dims = np.array([[1.5, 1.8, 4.0], [1.5, 1.8, 4.0]])
    with pytest.raises(ValueError, match="dt"):
        rts_smooth_track_3d([0, 1], pos, yaws, dims, dt=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        rts_smooth_track_3d([2, 2], pos, yaws, dims)
    with pytest.raises(ValueError, match="finite"):
        rts_smooth_track_3d([0, 1], np.array([[np.nan, 0.0, 10.0], [0.0, 0.0, 11.0]]), yaws, dims)

    calib = _default_synthetic_calib()
    b2d = Box2D(10.0, 10.0, 50.0, 50.0)
    b3d = Box3D(1.5, 1.8, 4.0, 0.0, 1.7, 15.0, 0.0)
    # Gap of 10 frames between index 0 and index 1 -> window_radius=2 must ONLY use index 1
    objs = [
        TrackObject(0, 1, "Car", "car", 0.0, 0, 0.0, b2d, b3d),
        TrackObject(10, 1, "Car", "car", 0.0, 0, 0.0, b2d, b3d),
    ]
    out = aggregate_track_local_multisweep(
        objs, target_idx=1, calib=calib, velodyne_loader=lambda _: None, window_radius=2
    )
    assert out["frames_aggregated"] == 0
    assert out["frame_id"] == 10


def test_rt04_rt05_rt06_server_security_guards(tmp_path: Path) -> None:
    token = "test-csrf-token-123"
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(tmp_path.resolve(), Path("configs").resolve()))  # noqa: E501
    port = server.server_address[1]
    server.RequestHandlerClass = _make_handler(
        tmp_path.resolve(), Path("configs").resolve(), port=port, csrf_token=token
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Missing CSRF token -> 403
        req_no_csrf = urllib.request.Request(
            f"{base}/api/review/decision",
            data=b'{"round_id":"r1","seq_id":"0000","frame_id":0,"decision":"approve"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_no_csrf)
        assert exc.value.code == 403

        # Negative / invalid Content-Length or oversized payload -> 400 / 413
        req_empty = urllib.request.Request(
            f"{base}/api/review/decision",
            data=b"",
            headers={"Content-Type": "application/json", "X-AutoLoop-Token": token},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_empty)
        assert exc.value.code == 400

        # Locked golden_test seq 0013 blocked on GET /api/review/frame and POST
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/review/frame?seq=0013&frame=0")
        assert exc.value.code == 403

        req_locked = urllib.request.Request(
            f"{base}/api/review/decision",
            data=b'{"round_id":"r1","seq_id":"0013","frame_id":0,"decision":"approve"}',
            headers={"Content-Type": "application/json", "X-AutoLoop-Token": token},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_locked)
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_rt08_cumulative_override_and_rejected_replay_purge(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti",
        sequences=["0000", "0001", "0006", "0013"],
        num_frames=8,
        seed=42,
        inject_defects=False,
    )
    seed_dir = tmp_path / "seed"
    export_yolo_dataset(
        root, seed_dir, cfg.dataset, cfg.active_learning, pool_fraction=0.50, labels_only=True
    )
    seed_manifest = json.loads((seed_dir / "export_manifest.json").read_text(encoding="utf-8"))
    first_seq = next(iter(seed_manifest["selected_frames"]["train"]))
    first_fid = seed_manifest["selected_frames"]["train"][first_seq][0]
    second_fid = seed_manifest["selected_frames"]["train"][first_seq][1]

    reviews_dir = tmp_path / "reviews"
    # Reject a previously included replay frame AND override another frame using BoxOverrideItem
    append_review_decision(
        reviews_dir,
        ReviewDecision(
            round_id="r1", seq_id=first_seq, frame_id=first_fid, decision="reject"
        ),
    )
    append_review_decision(
        reviews_dir,
        ReviewDecision(
            round_id="r1",
            seq_id=first_seq,
            frame_id=second_fid,
            decision="approve",
            boxes_override=[
                BoxOverrideItem(canonical_class="car", box2d=(10.0, 20.0, 110.0, 120.0))
            ],
        ),
    )
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"queue": []}), encoding="utf-8")

    # Round 1 writes review_round_ids=["r1"]
    m1 = build_active_learning_round(
        root_dir=root,
        prev_manifest_path=seed_dir / "export_manifest.json",
        output_dir=tmp_path / "r1",
        dataset_cfg=cfg.dataset,
        al_cfg=cfg.active_learning,
        round_id="r1",
        target_pool_fraction=0.50,
        strategy="al",
        mining_queue_path=queue_path,
        reviews_dir=reviews_dir,
        labels_only=True,
    )
    assert first_fid not in m1["selected_frames"]["train"].get(first_seq, [])
    assert m1["human_override_count"] == 1
    assert "r1" in m1["review_round_ids"]

    # Round 2 must inherit r1 ledger cumulatively
    m2 = build_active_learning_round(
        root_dir=root,
        prev_manifest_path=tmp_path / "r1" / "round_manifest.json",
        output_dir=tmp_path / "r2",
        dataset_cfg=cfg.dataset,
        al_cfg=cfg.active_learning,
        round_id="r2",
        target_pool_fraction=0.50,
        strategy="al",
        mining_queue_path=queue_path,
        reviews_dir=reviews_dir,
        labels_only=True,
    )
    assert m2["human_override_count"] == 1
    assert m2["review_round_ids"] == ["r1", "r2"]


def test_rt09_rt23_vlm_prompt_raw_decode_and_nan_conf() -> None:
    prompt = build_vlm_critic_prompt(["car", "pedestrian"])
    assert "[0, 1000]" in prompt

    raw = 'Note [1]: detections follow -> [{"label":"car","bbox_2d":[100,200,300,400],"confidence":NaN}]'  # noqa: E501
    dets_px = parse_vlm_response(raw, 1242, 375, ["car"], coord_mode="pixel")
    assert len(dets_px) == 1
    assert dets_px[0].box2d.x1 == pytest.approx(100.0)
    assert dets_px[0].score == pytest.approx(0.8)

    dets_1000 = parse_vlm_response(raw, 1242, 375, ["car"], coord_mode="qwen1000")
    assert dets_1000[0].box2d.x1 == pytest.approx(124.2)


def test_rt10_near_plane_edge_clipping() -> None:
    calib = _default_synthetic_calib()
    # Close box straddling camera z=0 plane; clipping must still yield a valid 2D box
    close_box = Box3D(h=1.6, w=1.9, l=4.5, x=0.0, y=1.5, z=1.0, rotation_y=0.0)
    proj = project_box3d_to_2d(close_box, calib, (1242, 375))
    assert proj is not None
    assert proj.is_valid


def test_rt12_parallel_part_paths_include_connection_count(tmp_path: Path) -> None:
    dest = tmp_path / "file.zip"
    p4 = _parallel_part_paths(dest, 4, 1000)
    p8 = _parallel_part_paths(dest, 8, 1000)
    assert len(set(p4).intersection(set(p8))) == 0


def test_rt20_rt21_rt24_qc_duplicate_sea_validation_and_corrupt_velo(tmp_path: Path) -> None:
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

    with pytest.raises(ValueError, match="repo_id"):
        probe_hf_dataset_files("../bad/repo")

    lbl_dir = tmp_path / "labels"
    lbl_dir.mkdir()
    (lbl_dir / "classes.txt").write_text("motorbike\n", encoding="utf-8")
    (lbl_dir / "001.txt").write_text("0 0.5 0.5 NaN 0.2\n", encoding="utf-8")
    audit = audit_sea_yolo_dir(tmp_path, {0: "motorbike"})
    assert audit["malformed_rows"] == 1

    bad_bin = tmp_path / "corrupt.bin"
    bad_bin.write_bytes(b"\x00\x01\x02\x03\x04")  # 5 bytes -> not divisible by 16
    with pytest.raises(ValueError):
        load_velodyne_bin(bad_bin)
