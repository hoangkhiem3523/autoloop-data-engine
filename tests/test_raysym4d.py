"""Offline unit tests for RaySym-4D linking, canonical de-smearing & symmetry completion."""

from __future__ import annotations

import math

import numpy as np

from autoloop.config import RaySym4DConfig
from autoloop.core.geometry import cam_rect_to_velo, identity_velo_calib
from autoloop.core.schemas import Box3D, Detection3D
from autoloop.prelabel.ray_carving import SphericalRangeMap
from autoloop.prelabel.raysym_4d import (
    _build_canonical_candidate_points,
    link_dual_threshold_tracks,
)


def test_canonical_desmearing_eliminates_motion_smear_and_mirrors_safely() -> None:
    calib = identity_velo_calib()
    # Car moving forward in +Z cam_rect by 1.2 m/frame across frames 0..4
    # In box-local coords, points lie strictly on the LEFT side (lz = +0.85m, width w = 1.8m)
    track_boxes: dict[int, Box3D] = {}
    clouds: dict[int, np.ndarray] = {}
    for fid in range(5):
        b = Box3D(
            h=1.55, w=1.80, l=4.20, x=0.0, y=1.70, z=12.0 + fid * 1.2, rotation_y=-math.pi / 2.0
        )
        track_boxes[fid] = b
        # Points strictly on one lateral face (z_cam = b.z + [-1.5..1.5], x_cam = b.x + 0.85)
        zs = np.linspace(b.z - 1.5, b.z + 1.5, 10)
        xs = np.full(10, b.x + 0.85)
        ys = np.full(10, 1.0)
        cam_pts = np.column_stack([xs, ys, zs])
        v_xyz = cam_rect_to_velo(cam_pts, calib).astype(np.float32)
        clouds[fid] = np.hstack([v_xyz, np.full((10, 1), 0.7, dtype=np.float32)])

    track = {
        "track_id": 0,
        "canonical_class": "car",
        "track_type": "type_b",
        "median_speed_mps": 12.0,
        "boxes_by_fid": track_boxes,
    }
    empty_rmap = SphericalRangeMap.from_velodyne(np.empty((0, 4), dtype=np.float32))
    cfg = RaySym4DConfig(sweep_window_radius=4, max_added_pts_per_obj=96)

    pts_sym = _build_canonical_candidate_points(
        track,
        target_fid=2,
        get_velo=lambda f: clouds.get(f),
        calib=calib,
        range_map=empty_rmap,
        cfg=cfg,
        t_world_cam={},
        mode="canonical_sym",
    )
    pts_nosym = _build_canonical_candidate_points(
        track,
        target_fid=2,
        get_velo=lambda f: clouds.get(f),
        calib=calib,
        range_map=empty_rmap,
        cfg=cfg,
        t_world_cam={},
        mode="canonical_nosym",
    )
    assert pts_nosym.shape[0] > 0
    # Bilateral symmetry populates BOTH sides across vehicle width (y_velo has both + and -)
    assert pts_sym.shape[0] > pts_nosym.shape[0]
    assert float(pts_sym[:, 1].min()) < -0.5
    assert float(pts_sym[:, 1].max()) > 0.5
    # Real reflectance intensity 0.7 is preserved!
    np.testing.assert_allclose(pts_sym[:, 3], 0.7, atol=1e-4)


def test_link_dual_threshold_recovers_type_b_persistent_subthreshold_track() -> None:
    calib = identity_velo_calib()
    empty_rmap = SphericalRangeMap.from_velodyne(np.empty((0, 4), dtype=np.float32))
    dets_by_fid: dict[int, list[Detection3D]] = {}
    for fid in range(5):
        b = Box3D(1.55, 1.85, 4.2, x=-2.0, y=1.7, z=18.0 + fid * 0.6, rotation_y=-math.pi / 2.0)
        # Never exceeds tau_high=0.40 in ANY frame!
        dets_by_fid[fid] = [Detection3D("car", 0.14, b)]

    cfg = RaySym4DConfig(tau_low=0.06, tau_high=0.40, min_type_b_frames=3)
    tracks = link_dual_threshold_tracks(
        dets_by_fid,
        t_world_cam={},
        range_maps={f: empty_rmap for f in range(5)},
        calib=calib,
        cfg=cfg,
        use_ray_filter=False,
        include_sub_threshold=True,
    )
    assert len(tracks) == 1
    assert tracks[0]["track_type"] == "type_b"
    assert len(tracks[0]["boxes_by_fid"]) == 5
