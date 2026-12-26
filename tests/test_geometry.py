"""Unit tests for KITTI 3D <-> 2D coordinate transforms, box corners, and LiDAR consistency."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autoloop.core.geometry import (
    box3d_to_corners_cam,
    cam_rect_to_image,
    cam_rect_to_velo,
    compute_lidar_depth_consistency,
    parse_kitti_calib,
    points_in_box3d_velo,
    project_box3d_to_2d,
    velo_to_cam_rect,
)
from autoloop.core.schemas import Box2D, Box3D, Calibration


def _sample_calib() -> Calibration:
    p2 = np.array(
        [
            [721.5377, 0.0, 609.5593, 44.85728],
            [0.0, 721.5377, 172.8540, 0.216379],
            [0.0, 0.0, 1.0, 0.002746],
        ],
        dtype=np.float64,
    )
    r_rect = np.eye(4, dtype=np.float64)
    r_rect[:3, :3] = np.array(
        [
            [0.9999239, 0.00983776, -0.007445048],
            [-0.009869795, 0.9999421, -0.004278459],
            [0.007402527, 0.004351614, 0.9999631],
        ]
    )
    tr_velo = np.eye(4, dtype=np.float64)
    tr_velo[:3, :4] = np.array(
        [
            [0.007533745, -0.9999714, -0.000616602, -0.004069766],
            [0.01480249, 0.0007280733, -0.9998902, -0.07631618],
            [0.9998621, 0.00752379, 0.01480755, -0.2717806],
        ]
    )
    return Calibration(P2=p2, R_rect=r_rect, Tr_velo_to_cam=tr_velo)


def _format_calib(calib: Calibration, tracking_style: bool) -> str:
    def _fmt(arr: np.ndarray) -> str:
        return " ".join(f"{v:.8f}" for v in arr.reshape(-1))

    if tracking_style:
        return "\n".join(
            [
                f"P2: {_fmt(calib.P2)}",
                f"R_rect {_fmt(calib.R_rect[:3, :3])}",
                f"Tr_velo_cam {_fmt(calib.Tr_velo_to_cam[:3, :4])}",
                f"Tr_imu_velo {_fmt(np.eye(4)[:3, :4])}",
            ]
        )
    return "\n".join(
        [
            f"P2: {_fmt(calib.P2)}",
            f"R0_rect: {_fmt(calib.R_rect[:3, :3])}",
            f"Tr_velo_to_cam: {_fmt(calib.Tr_velo_to_cam[:3, :4])}",
            f"Tr_imu_to_velo: {_fmt(np.eye(4)[:3, :4])}",
        ]
    )


@pytest.mark.parametrize("tracking_style", [True, False])
def test_parse_kitti_calib_both_formats(tmp_path: Path, tracking_style: bool) -> None:
    expected = _sample_calib()
    calib_file = tmp_path / "calib.txt"
    calib_file.write_text(_format_calib(expected, tracking_style=tracking_style), encoding="utf-8")

    parsed = parse_kitti_calib(calib_file)
    assert np.allclose(parsed.P2, expected.P2, atol=1e-6)
    assert np.allclose(parsed.R_rect, expected.R_rect, atol=1e-6)
    assert np.allclose(parsed.Tr_velo_to_cam, expected.Tr_velo_to_cam, atol=1e-6)
    assert parsed.Tr_imu_to_velo is not None


def test_velo_cam_round_trip() -> None:
    calib = _sample_calib()
    pts_velo = np.array(
        [
            [10.0, 2.5, -0.5, 0.8],
            [25.3, -4.1, 0.2, 0.4],
            [50.0, 0.0, 1.5, 0.1],
        ],
        dtype=np.float64,
    )
    pts_cam = velo_to_cam_rect(pts_velo, calib)
    recovered = cam_rect_to_velo(pts_cam, calib)
    assert np.allclose(recovered, pts_velo[:, :3], atol=1e-6)


def test_box3d_corners_bottom_center_ry0_and_ry_neg_half_pi() -> None:
    # ry = 0: length along +X, width along +Z, bottom at y, roof at y - h
    box0 = Box3D(h=2.0, w=2.0, l=4.0, x=1.0, y=1.5, z=10.0, rotation_y=0.0)
    c0 = box3d_to_corners_cam(box0)
    assert c0.shape == (8, 3)
    assert np.allclose(c0[:4, 1], 1.5)  # bottom face at y
    assert np.allclose(c0[4:, 1], -0.5)  # top face at y - h (upward is -Y)
    assert np.isclose(c0[:, 0].max() - c0[:, 0].min(), 4.0)  # X span = length
    assert np.isclose(c0[:, 2].max() - c0[:, 2].min(), 2.0)  # Z span = width

    # ry = -pi/2: rotates length to align with +Z, width with +X
    box90 = Box3D(h=2.0, w=2.0, l=4.0, x=1.0, y=1.5, z=10.0, rotation_y=-np.pi / 2.0)
    c90 = box3d_to_corners_cam(box90)
    assert np.allclose(c90[:4, 1], 1.5)
    assert np.allclose(c90[4:, 1], -0.5)
    assert np.isclose(c90[:, 0].max() - c90[:, 0].min(), 2.0)
    assert np.isclose(c90[:, 2].max() - c90[:, 2].min(), 4.0)


def test_points_in_rotated_box3d_and_adaptive_ground_cut() -> None:
    calib = _sample_calib()
    box = Box3D(h=1.6, w=2.0, l=4.0, x=0.0, y=1.7, z=15.0, rotation_y=np.pi / 4.0)

    # Local camera points rotated into world camera frame:
    ry = box.rotation_y
    rot = np.array([[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]])
    local_pts = np.array(
        [
            [1.6, -0.8, 0.0],   # inside along rotated +X (would be outside axis-aligned w/2=1.0)
            [0.0, -0.05, 0.0],  # ground strip (excluded when z_cut = 0.15)
            [2.5, -0.8, 0.0],   # clearly outside length
            [0.0, -1.8, 0.0],   # above roof
        ]
    )
    cam_pts = (rot @ local_pts.T).T + np.array([box.x, box.y, box.z])
    velo_pts = cam_rect_to_velo(cam_pts, calib)

    mask_no_cut = points_in_box3d_velo(velo_pts, box, calib)
    assert mask_no_cut.tolist() == [True, True, False, False]

    mask_cut = points_in_box3d_velo(
        velo_pts, box, calib, z_cut_max_m=0.15, z_cut_height_ratio=0.15
    )
    assert mask_cut.tolist() == [True, False, False, False]


def test_project_box3d_to_2d_and_behind_camera() -> None:
    calib = _sample_calib()
    front_box = Box3D(h=1.5, w=1.8, l=4.0, x=0.0, y=1.7, z=20.0, rotation_y=0.0)
    b2d = project_box3d_to_2d(front_box, calib, image_size=(1242, 375))
    assert b2d is not None
    assert b2d.is_valid
    assert 0.0 <= b2d.x1 < b2d.x2 <= 1242.0
    assert 0.0 <= b2d.y1 < b2d.y2 <= 375.0

    behind_box = Box3D(h=1.5, w=1.8, l=4.0, x=0.0, y=1.7, z=-15.0, rotation_y=0.0)
    assert project_box3d_to_2d(behind_box, calib, image_size=(1242, 375)) is None


def test_cam_rect_to_image_safe_for_non_positive_depth() -> None:
    calib = _sample_calib()
    # Account for KITTI P2[2, 3] baseline offset so proj_z == 0 for the first point.
    z_zero = -float(calib.P2[2, 3])
    pts_cam = np.array([[0.0, 0.0, z_zero], [0.0, 0.0, -5.0], [0.0, 0.0, 10.0]])
    uv, depth_z = cam_rect_to_image(pts_cam, calib)
    assert np.isnan(uv[0]).all()
    assert np.isnan(uv[1]).all()
    assert np.isfinite(uv[2]).all()
    assert np.isclose(depth_z[0], 0.0, atol=1e-9)
    assert depth_z[2] > 0.0


def test_compute_lidar_depth_consistency_states() -> None:
    calib = _sample_calib()
    box2d = Box2D(x1=550.0, y1=140.0, x2=670.0, y2=240.0)

    # Empty
    empty_stats = compute_lidar_depth_consistency(np.empty((0, 4)), box2d, calib, min_pts=3)
    assert empty_stats.is_empty
    assert not empty_stats.is_noisy
    assert empty_stats.num_points == 0

    # Clean cluster around z = 20m
    clean_cam = np.array(
        [[0.0, 0.2, 19.8], [0.1, 0.3, 20.0], [-0.1, 0.1, 20.2], [0.05, 0.25, 20.1]]
    )
    clean_velo = cam_rect_to_velo(clean_cam, calib)
    clean_stats = compute_lidar_depth_consistency(
        clean_velo, box2d, calib, min_pts=3, max_iqr_m=6.0
    )
    assert not clean_stats.is_empty
    assert not clean_stats.is_noisy
    assert clean_stats.num_points == 4
    assert clean_stats.median_depth_m is not None
    assert 19.5 < clean_stats.median_depth_m < 20.5

    # Noisy cluster mixing foreground (10m) and background (40m)
    noisy_cam = np.array(
        [[0.0, 0.1, 10.0], [0.0, 0.1, 11.0], [0.0, 0.1, 38.0], [0.0, 0.1, 40.0]]
    )
    noisy_velo = cam_rect_to_velo(noisy_cam, calib)
    noisy_stats = compute_lidar_depth_consistency(
        noisy_velo, box2d, calib, min_pts=3, max_iqr_m=6.0
    )
    assert not noisy_stats.is_empty
    assert noisy_stats.is_noisy
    assert noisy_stats.iqr_depth_m is not None and noisy_stats.iqr_depth_m > 20.0
