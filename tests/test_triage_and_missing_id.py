"""Unit tests for Module 2: Track-Centric Auto-QC Triage & 4D Missing-ID Detector."""

from __future__ import annotations

import math

import numpy as np

from autoloop.config import MissingIdConfig, TrackTriageConfig
from autoloop.core.geometry import cam_rect_to_velo, identity_velo_calib
from autoloop.core.schemas import Box2D, Box3D, TrackObject
from autoloop.data.kitti_tracking import _sample_points_in_box_cam
from autoloop.prelabel.triage_3d import detect_missing_id_candidates, triage_3d_tracks


def _make_road_ground_velo(rng: np.random.Generator, n: int = 1200) -> np.ndarray:
    gx = rng.uniform(3.0, 40.0, size=n)
    gy = rng.uniform(-8.5, 8.5, size=n)
    gz = np.full(n, -1.70) + rng.normal(0.0, 0.03, size=n)
    return np.column_stack([gx, gy, gz, np.zeros(n)])


def test_triage_separates_clean_car_from_oversized_and_drifted_tracks() -> None:
    calib = identity_velo_calib()
    rng = np.random.default_rng(42)
    b2 = Box2D(0.0, 0.0, 50.0, 50.0)

    clean_gt = Box3D(h=1.55, w=1.80, l=4.20, x=-2.0, y=1.70, z=16.0, rotation_y=-math.pi / 2.0)
    # Track 2: oversized (dim_blowup roof height 2.35m on a 1.55m car -> roof_gap = 0.80m!)
    oversized_true = Box3D(h=1.55, w=1.80, l=4.20, x=2.5, y=1.70, z=18.0, rotation_y=-math.pi / 2.0)
    oversized_box = Box3D(h=2.35, w=2.30, l=5.50, x=2.5, y=1.70, z=18.0, rotation_y=-math.pi / 2.0)
    # Track 3: drifted 1.4m sideways off its real LiDAR point cloud -> halo spill / sparse!
    drifted_true = Box3D(h=1.55, w=1.80, l=4.20, x=-2.0, y=1.70, z=26.0, rotation_y=-math.pi / 2.0)
    drifted_box = Box3D(h=1.55, w=1.80, l=4.20, x=-0.5, y=1.70, z=26.0, rotation_y=-math.pi / 2.0)

    frames: dict[int, list[TrackObject]] = {}
    clouds: dict[int, np.ndarray] = {}
    for fid in range(6):
        pts_cam = np.vstack(
            [
                _sample_points_in_box_cam(clean_gt, 80, rng),
                _sample_points_in_box_cam(oversized_true, 80, rng),
                _sample_points_in_box_cam(drifted_true, 80, rng),
            ]
        )
        velo = cam_rect_to_velo(pts_cam, calib).astype(np.float32)
        clouds[fid] = np.hstack([velo, np.zeros((velo.shape[0], 1), dtype=np.float32)])
        frames[fid] = [
            TrackObject(fid, 1, "Car", "car", 0.0, 0, 0.0, b2, clean_gt),
            TrackObject(fid, 2, "Car", "car", 0.0, 0, 0.0, b2, oversized_box),
            TrackObject(fid, 3, "Car", "car", 0.0, 0, 0.0, b2, drifted_box),
        ]

    items, summary = triage_3d_tracks(
        seq_id="0000",
        frames_objects=frames,
        calib=calib,
        velodyne_loader=lambda fid: clouds[fid],
        triage_cfg=TrackTriageConfig(),
    )
    by_tid = {it.track_id: it for it in items}
    assert by_tid[1].status == "AUTO_OK"
    assert by_tid[2].status == "REVIEW_TRACK"
    assert any("roof_gap" in r for r in by_tid[2].reasons)
    assert by_tid[3].status == "REVIEW_TRACK"
    assert by_tid[2].risk_score > by_tid[1].risk_score
    assert by_tid[3].risk_score > by_tid[1].risk_score
    assert summary["auto_ok_tracks"] == 1
    assert summary["review_tracks"] == 2


def test_missing_id_4d_detects_unboxed_car_and_rejects_tree_canopy() -> None:
    calib = identity_velo_calib()
    rng = np.random.default_rng(19)
    b2 = Box2D(0.0, 0.0, 50.0, 50.0)

    # Boxed car (should be masked out completely)
    boxed_car = Box3D(h=1.55, w=1.85, l=4.30, x=-2.0, y=1.70, z=15.0, rotation_y=-math.pi / 2.0)
    # Missing car (NO box in prelabels -> MUST be detected across frames 0..6!)
    missing_car = Box3D(h=1.55, w=1.85, l=4.30, x=2.2, y=1.70, z=20.0, rotation_y=-math.pi / 2.0)

    frames: dict[int, list[TrackObject]] = {}
    clouds: dict[int, np.ndarray] = {}
    for fid in range(7):
        gnd = _make_road_ground_velo(rng, n=1500)
        boxed_v = cam_rect_to_velo(_sample_points_in_box_cam(boxed_car, 120, rng), calib)
        miss_v = cam_rect_to_velo(_sample_points_in_box_cam(missing_car, 120, rng), calib)

        # Tree trunk + overhead canopy at z_velo = 1.2..2.8 (3.0..4.5m above ground) -> MUST REJECT
        trunk_xy = rng.normal(loc=[28.0, 6.0], scale=0.2, size=(40, 2))
        trunk_z = rng.uniform(-1.5, 0.8, size=(40, 1))
        canopy_xy = rng.normal(loc=[28.0, 6.0], scale=0.35, size=(60, 2))
        canopy_z = rng.uniform(1.3, 2.8, size=(60, 1))
        tree_v = np.vstack([np.hstack([trunk_xy, trunk_z]), np.hstack([canopy_xy, canopy_z])])

        all_xyz = np.vstack([gnd[:, :3], boxed_v, miss_v, tree_v]).astype(np.float32)
        clouds[fid] = np.hstack([all_xyz, np.zeros((all_xyz.shape[0], 1), dtype=np.float32)])
        frames[fid] = [TrackObject(fid, 1, "Car", "car", 0.0, 0, 0.0, b2, boxed_car)]

    cands = detect_missing_id_candidates(
        seq_id="0000",
        frames_objects=frames,
        frame_ids=list(range(7)),
        velodyne_loader=lambda fid: clouds[fid],
        calib=calib,
        oxts_poses=None,
        missing_cfg=MissingIdConfig(min_persistence_frames=5),
    )

    assert len(cands) == 1
    cand = cands[0]
    assert cand.canonical_class == "car"
    assert cand.num_frames == 7
    # Center matches missing car (x=2.2, z=20.0 in cam_rect)
    b_mid = cand.boxes_by_frame[3]
    assert math.hypot(b_mid.x - missing_car.x, b_mid.z - missing_car.z) < 1.0
