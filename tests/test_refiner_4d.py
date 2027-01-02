"""Unit tests for Module 1: 4D Offboard 3D Prelabel Refiner."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoloop.config import Refiner4DConfig
from autoloop.core.geometry import cam_rect_to_velo, compute_bev_iou
from autoloop.core.schemas import Box2D, Box3D, TrackObject
from autoloop.data.kitti_tracking import _default_synthetic_calib, _sample_points_in_box_cam
from autoloop.prelabel.refiner_4d import (
    fix_heading_flips_180,
    refine_3d_prelabels_sequence,
    rts_smooth_positions,
    wrap_angle,
)


def test_heading_flip_180_rescue_dynamic_and_static() -> None:
    # Dynamic car driving along +X world (yaw = 0.0) with 3 flipped (+pi) frames
    n = 12
    vels = np.tile(np.array([8.0, 0.0, 0.0]), (n, 1))
    yaws = np.zeros(n, dtype=np.float64)
    yaws[[2, 6, 9]] = math.pi
    sm_yaws, flips, state, spd = fix_heading_flips_180(yaws, vels, is_world_frame=True)
    assert state == "dynamic"
    assert spd == pytest.approx(8.0)
    assert flips == 3
    assert np.all(np.abs(wrap_angle(sm_yaws)) < 0.05)

    # Static parked car facing +0.4 rad with 2 isolated 180-deg flips
    vels_s = np.zeros((10, 3), dtype=np.float64)
    yaws_s = np.full(10, 0.4, dtype=np.float64)
    yaws_s[[3, 7]] = float(wrap_angle(0.4 + math.pi))
    sm_s, flips_s, state_s, _ = fix_heading_flips_180(yaws_s, vels_s, is_world_frame=True)
    assert state_s == "static"
    assert flips_s == 2
    assert np.all(np.abs(wrap_angle(sm_s - 0.4)) < 0.05)


def test_refiner_4d_stitches_fills_gaps_fixes_flips_locks_size_and_prunes_ghost() -> None:
    calib = _default_synthetic_calib()
    rng = np.random.default_rng(7)
    b2 = Box2D(300.0, 150.0, 420.0, 230.0)

    # Ground-truth car driving forward in +Z cam_rect (ry = -pi/2) across frames 0..17
    # Drop frames 7, 8, 9 (occlusion gap) and split into track 1 (0..6) + track 50 (10..17)
    gt_boxes: dict[int, Box3D] = {}
    frames: dict[int, list[TrackObject]] = {}
    clouds: dict[int, np.ndarray] = {}

    for fid in range(18):
        true_b = Box3D(
            h=1.55, w=1.85, l=4.30, x=-1.5, y=1.70, z=12.0 + fid * 0.9, rotation_y=-math.pi / 2.0
        )
        gt_boxes[fid] = true_b
        # Put real LiDAR points inside true car
        cam_pts = _sample_points_in_box_cam(true_b, 40, rng)
        velo_xyz = cam_rect_to_velo(cam_pts, calib).astype(np.float32)
        clouds[fid] = np.hstack([velo_xyz, np.ones((velo_xyz.shape[0], 1), dtype=np.float32)])

        if fid in (7, 8, 9):
            continue
        tid = 1 if fid <= 6 else 50
        # Inject jitter + 180-deg yaw flips at frames 3 and 13
        ry = true_b.rotation_y + (math.pi if fid in (3, 13) else 0.0)
        noisy_b = Box3D(
            h=true_b.h + float(rng.normal(0.0, 0.12)),
            w=true_b.w + float(rng.normal(0.0, 0.10)),
            l=true_b.l + float(rng.normal(0.0, 0.25)),
            x=true_b.x + float(rng.normal(0.0, 0.15)),
            y=true_b.y,
            z=true_b.z + float(rng.normal(0.0, 0.18)),
            rotation_y=float(wrap_angle(ry)),
        )
        frames.setdefault(fid, []).append(
            TrackObject(fid, tid, "Car", "car", 0.0, 0, 0.0, b2, noisy_b, score=0.85)
        )

    # Plant an empty ghost track (track 99) at frames 2..5 far away from any LiDAR points
    ghost_b = Box3D(1.55, 1.80, 4.10, x=8.5, y=0.5, z=20.0, rotation_y=0.0)
    for fid in range(2, 6):
        frames.setdefault(fid, []).append(
            TrackObject(fid, 99, "Car", "car", 0.0, 0, 0.0, b2, ghost_b, score=0.4)
        )

    refined, rep = refine_3d_prelabels_sequence(
        seq_id="0000",
        frames_objects=frames,
        calib=calib,
        velodyne_loader=lambda fid: clouds.get(fid),
        oxts_poses=None,
        refiner_cfg=Refiner4DConfig(),
    )

    assert rep["ghost_tracks_removed"] == 1
    assert rep["ghost_track_ids"] == [99]
    assert rep["stitched_merges"] == 1
    assert rep["output_tracks"] == 1
    assert rep["heading_flips_fixed"] >= 2
    assert rep["occlusion_gaps_filled"] == 3

    # Verify all 3 interpolated gap frames accurately match GT car & sizes are locked
    hwl_set = set()
    for fid in range(18):
        objs = refined[fid]
        assert len(objs) == 1
        assert objs[0].track_id == 1
        b3 = objs[0].box3d
        hwl_set.add((round(b3.h, 3), round(b3.w, 3), round(b3.l, 3)))
        assert compute_bev_iou(objs[0].box3d, gt_boxes[fid]) >= 0.70
        yaw_err = abs(float(wrap_angle(objs[0].box3d.rotation_y - gt_boxes[fid].rotation_y)))
        assert yaw_err < 0.25
    assert len(hwl_set) == 1


def test_rts_smooth_positions_reduces_synthetic_noise() -> None:
    rng = np.random.default_rng(11)
    fids = np.arange(20)
    true_pos = np.column_stack([fids * 0.5, np.zeros(20), 10.0 + fids * 1.0])
    noisy_pos = true_pos + rng.normal(0.0, 0.35, size=true_pos.shape)
    sm_pos, _ = rts_smooth_positions(fids, noisy_pos)
    err_before = float(np.mean(np.linalg.norm(noisy_pos - true_pos, axis=1)))
    err_after = float(np.mean(np.linalg.norm(sm_pos - true_pos, axis=1)))
    assert err_after < err_before
