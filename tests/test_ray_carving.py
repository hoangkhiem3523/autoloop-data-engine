"""Unit tests for Spherical LiDAR Ray-Carving (free-space ghost vs occlusion shadow)."""

from __future__ import annotations

import numpy as np

from autoloop.prelabel.ray_carving import (
    SphericalRangeMap,
    audit_box_visibility_velo,
    filter_points_against_free_space,
)


def _wall_patch_velo(x_dist: float, y_lo: float = -2.5, y_hi: float = 2.5) -> np.ndarray:
    ys = np.linspace(y_lo, y_hi, 30)
    zs = np.linspace(-1.6, 0.4, 15)
    gy, gz = np.meshgrid(ys, zs)
    gx = np.full(gy.shape, x_dist)
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel(), np.full(gx.size, 0.5)]).astype(
        np.float32
    )


def test_ray_carving_separates_shadow_from_free_space_ghost() -> None:
    # Blocker wall at x = 15 m; far wall at x = 35 m along ray through (x=22, y=7.5) -> y=11.9
    blocker = _wall_patch_velo(15.0, y_lo=-2.5, y_hi=2.5)
    far_wall = _wall_patch_velo(35.0, y_lo=8.5, y_hi=16.5)
    rmap = SphericalRangeMap.from_velodyne(
        np.vstack([blocker, far_wall]), az_res_deg=1.0, el_res_deg=1.5
    )

    # Candidate box hidden BEHIND the blocker at x = 22 m, y = 0 -> OCCLUDED SHADOW
    vis_occ = audit_box_visibility_velo(
        rmap, np.array([22.0, 0.0, -0.6]), 0.0, (4.0, 1.8, 1.6)
    )
    assert vis_occ["active_rays"] > 0
    assert vis_occ["is_occluded"] is True
    assert vis_occ["is_free_space_ghost"] is False

    # Candidate box sitting in EMPTY SPACE in front of far wall at x = 22 m, y = 7.5 -> GHOST!
    vis_ghost = audit_box_visibility_velo(
        rmap, np.array([22.0, 7.5, -0.6]), 0.0, (4.0, 1.8, 1.6)
    )
    assert vis_ghost["active_rays"] > 0
    assert vis_ghost["is_free_space_ghost"] is True

    # Mirrored symmetry point filter keeps occluded points & drops free-space points
    cand_pts = np.array(
        [
            [22.0, 0.0, -0.6, 0.4],  # occluded shadow -> KEEP
            [22.0, 7.5, -0.6, 0.4],  # free space -> DROP
        ],
        dtype=np.float32,
    )
    safe = filter_points_against_free_space(rmap, cand_pts, margin_m=0.35)
    assert safe.shape[0] == 1
    assert abs(float(safe[0, 1])) < 0.1
