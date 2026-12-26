"""Unit tests for 4D Offboard Auto-Labeling: yaw wrap, RTS smoother, Track-Local Multi-Sweep."""

from __future__ import annotations

import numpy as np
import pytest

from autoloop.core.geometry import cam_rect_to_velo
from autoloop.core.schemas import Box2D, Box3D, Calibration, TrackObject
from autoloop.offboard.track4d import (
    aggregate_track_local_multisweep,
    rts_smooth_track_3d,
    unwrap_and_smooth_yaw,
)


def _dummy_calib() -> Calibration:
    p2 = np.array(
        [
            [721.5377, 0.0, 609.5593, 0.0],
            [0.0, 721.5377, 172.8540, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_rect = np.eye(4, dtype=np.float64)
    tr_velo = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Calibration(P2=p2, R_rect=r_rect, Tr_velo_to_cam=tr_velo)


def test_unwrap_and_smooth_yaw_across_pi_boundary() -> None:
    # Oscillates across +-pi discontinuity; naive average would wrongly yield ~0.0!
    yaws = np.array([3.08, -3.12, 3.10, -3.10, 3.12, -3.13, 3.09])
    smoothed = unwrap_and_smooth_yaw(yaws, window=5)
    assert smoothed.shape == yaws.shape
    # Every smoothed angle must remain near +-pi (|angle| > 3.0 rad), never near 0.0
    assert np.all(np.abs(smoothed) > 3.0)


def test_rts_smooth_reduces_jitter_and_separates_static_vs_dynamic() -> None:
    rng = np.random.default_rng(123)
    n = 25
    frames = list(range(n))
    t = np.arange(n) * 0.1

    # Dynamic car moving at +10 m/s along Z with Gaussian measurement noise
    true_pos = np.column_stack([np.full(n, 2.0), np.full(n, 1.7), 15.0 + 10.0 * t])
    noisy_pos = true_pos + rng.normal(0.0, 0.25, size=(n, 3))
    noisy_yaws = np.full(n, 0.0) + rng.normal(0.0, 0.12, size=n)
    noisy_dims = np.tile([1.55, 1.85, 4.20], (n, 1)) + rng.normal(0.0, 0.12, size=(n, 3))

    res_dyn = rts_smooth_track_3d(frames, noisy_pos, noisy_yaws, noisy_dims, dt=0.1)
    assert res_dyn["motion_state"] == "dynamic"
    assert res_dyn["median_speed_mps"] == pytest.approx(10.0, abs=1.5)
    d = res_dyn["diagnostics"]
    assert d["pos_jitter_after_m"] < d["pos_jitter_before_m"]
    assert d["yaw_jitter_after_rad"] < d["yaw_jitter_before_rad"]
    assert d["size_std_after_m"] == 0.0

    # Static parked car with tiny noise
    parked_pos = np.tile([3.0, 1.7, 20.0], (n, 1)) + rng.normal(0.0, 0.03, size=(n, 3))
    res_stat = rts_smooth_track_3d(frames, parked_pos, np.zeros(n), noisy_dims, dt=0.1)
    assert res_stat["motion_state"] == "static"
    assert res_stat["median_speed_mps"] < 0.5


def test_track_local_multisweep_cancels_motion_smear() -> None:
    calib = _dummy_calib()
    rng = np.random.default_rng(7)
    box2d = Box2D(500.0, 150.0, 650.0, 250.0)
    track_objs: list[TrackObject] = []
    velo_frames: dict[int, np.ndarray] = {}

    # Car moving fast at +2.0 m/frame (20 m/s!) — global stacking would smear by 8 meters!
    # Track-local stacking must keep 100% of points tightly inside the car box.
    for fid in range(5):
        z = 15.0 + fid * 2.0
        b3d = Box3D(h=1.5, w=1.8, l=4.0, x=0.0, y=1.7, z=z, rotation_y=0.0)
        obj = TrackObject(fid, 7, "Car", "car", 0.0, 0, 0.0, box2d, b3d)
        track_objs.append(obj)

        lx = rng.uniform(-1.5, 1.5, size=10)
        ly = rng.uniform(-1.2, -0.3, size=10)
        lz = rng.uniform(-0.6, 0.6, size=10)
        pts_cam = np.column_stack([lx, ly, lz]) + np.array([b3d.x, b3d.y, b3d.z])
        velo_frames[fid] = cam_rect_to_velo(pts_cam, calib)

    out = aggregate_track_local_multisweep(
        track_objs, target_idx=2, calib=calib, velodyne_loader=velo_frames.get, window_radius=2
    )
    assert out["frames_aggregated"] == 5
    assert out["single_sweep_pts"] == 10
    assert out["multi_sweep_pts"] == 50  # 100% zero motion smear!
    assert out["density_gain_ratio"] == pytest.approx(5.0)
