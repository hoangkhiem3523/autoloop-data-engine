"""Spherical LiDAR Ray-Carving visibility audit (Tesla/Huawei-style free-space vs shadow).

Strictly distinguishes:
  - ``shadow``: an actual laser return terminated strictly IN FRONT of the query point
    (line of sight is physically occluded by a foreground object).
  - ``surface_hit``: an actual laser return hit near the query point's depth.
  - ``free_space_violation``: an actual laser return passed strictly THROUGH the query point
    and hit a surface behind it, physically disproving solid occupancy!

Only active spherical ``(elevation, azimuth)`` bins containing >= 1 actual LiDAR return vote,
eliminating false free-space artifacts caused by inter-ring vertical gaps on 64-beam LiDAR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SphericalRangeMap:
    """Active-beam minimum-range spherical map in Velodyne sensor coordinates."""

    range_grid: np.ndarray  # (n_el, n_az) float32; inf where no return landed
    az_res_rad: float
    el_res_rad: float
    el_min_rad: float
    n_el: int
    n_az: int

    @classmethod
    def from_velodyne(
        cls,
        pts_velo: np.ndarray,
        *,
        az_res_deg: float = 0.25,
        el_res_deg: float = 0.45,
        el_min_deg: float = -26.0,
        el_max_deg: float = 6.0,
        min_range_m: float = 1.2,
    ) -> SphericalRangeMap:
        az_res = math.radians(az_res_deg)
        el_res = math.radians(el_res_deg)
        el_min = math.radians(el_min_deg)
        el_max = math.radians(el_max_deg)
        n_az = max(1, int(math.ceil(2.0 * math.pi / az_res)))
        n_el = max(1, int(math.ceil((el_max - el_min) / el_res)))
        grid = np.full((n_el, n_az), np.inf, dtype=np.float32)

        if pts_velo is not None and pts_velo.size > 0:
            xyz = np.asarray(pts_velo, dtype=np.float32)[:, :3]
            r = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
            valid = r >= min_range_m
            if np.any(valid):
                xv, yv, zv, rv = xyz[valid, 0], xyz[valid, 1], xyz[valid, 2], r[valid]
                az = np.arctan2(yv, xv) + math.pi  # [0, 2*pi]
                el = np.arcsin(np.clip(zv / rv, -1.0, 1.0))
                ai = np.clip(np.floor(az / az_res).astype(np.int32), 0, n_az - 1)
                ei = np.floor((el - el_min) / el_res).astype(np.int32)
                in_el = (ei >= 0) & (ei < n_el)
                if np.any(in_el):
                    np.minimum.at(grid, (ei[in_el], ai[in_el]), rv[in_el])

        return cls(
            range_grid=grid,
            az_res_rad=az_res,
            el_res_rad=el_res,
            el_min_rad=el_min,
            n_el=n_el,
            n_az=n_az,
        )

    def query_points(
        self,
        pts_xyz: np.ndarray,
        margin_m: float = 0.40,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Classify each query point against active spherical rays.

        Returns boolean masks of shape (N,):
            (active_mask, shadow_mask, hit_mask, free_space_mask)
        """
        n = pts_xyz.shape[0]
        if n == 0:
            empty = np.zeros((0,), dtype=bool)
            return empty, empty, empty, empty

        xyz = np.asarray(pts_xyz, dtype=np.float32)[:, :3]
        r_pt = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
        safe_r = np.maximum(r_pt, 1e-4)
        az = np.arctan2(xyz[:, 1], xyz[:, 0]) + math.pi
        el = np.arcsin(np.clip(xyz[:, 2] / safe_r, -1.0, 1.0))
        ai = np.clip(np.floor(az / self.az_res_rad).astype(np.int32), 0, self.n_az - 1)
        ei = np.floor((el - self.el_min_rad) / self.el_res_rad).astype(np.int32)

        in_bounds = (ei >= 0) & (ei < self.n_el) & (r_pt >= 1.0)
        r_meas = np.full((n,), np.inf, dtype=np.float32)
        if np.any(in_bounds):
            r_meas[in_bounds] = self.range_grid[ei[in_bounds], ai[in_bounds]]

        active = np.isfinite(r_meas)
        shadow = active & (r_meas < r_pt - margin_m)
        free_space = active & (r_meas > r_pt + margin_m)
        hit = active & (~shadow) & (~free_space)
        return active, shadow, hit, free_space


def audit_box_visibility_velo(
    range_map: SphericalRangeMap,
    center_velo: np.ndarray,
    yaw_velo: float,
    lwh: tuple[float, float, float],
    *,
    core_scale: float = 0.65,
    margin_m: float = 0.40,
    free_space_ghost_thr: float = 0.45,
    occluded_shadow_thr: float = 0.35,
) -> dict[str, Any]:
    """Audit a candidate 3D cuboid's interior 3x3x3 core against active spherical LiDAR rays."""
    length, width, height = float(lwh[0]), float(lwh[1]), float(lwh[2])
    hl = 0.5 * length * core_scale
    hw = 0.5 * width * core_scale
    hh = 0.5 * height * core_scale

    xs = np.array([-hl, 0.0, hl], dtype=np.float64)
    ys = np.array([-hw, 0.0, hw], dtype=np.float64)
    zs = np.array([-hh, 0.0, hh], dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (27, 3)

    c_y, s_y = math.cos(yaw_velo), math.sin(yaw_velo)
    rot = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world_pts = (rot @ local.T).T + np.asarray(center_velo, dtype=np.float64).reshape(1, 3)

    active, shadow, hit, free_space = range_map.query_points(world_pts, margin_m=margin_m)
    n_active = int(np.count_nonzero(active))
    if n_active == 0:
        return {
            "active_rays": 0,
            "shadow_ratio": 0.0,
            "hit_ratio": 0.0,
            "free_space_ratio": 0.0,
            "is_occluded": False,
            "is_free_space_ghost": False,
        }

    shadow_r = float(np.count_nonzero(shadow)) / n_active
    hit_r = float(np.count_nonzero(hit)) / n_active
    free_r = float(np.count_nonzero(free_space)) / n_active
    return {
        "active_rays": n_active,
        "shadow_ratio": round(shadow_r, 4),
        "hit_ratio": round(hit_r, 4),
        "free_space_ratio": round(free_r, 4),
        "is_occluded": shadow_r >= occluded_shadow_thr,
        "is_free_space_ghost": free_r >= free_space_ghost_thr and n_active >= 4,
    }


def filter_points_against_free_space(
    range_map: SphericalRangeMap,
    candidate_pts_velo: np.ndarray,
    *,
    margin_m: float = 0.35,
) -> np.ndarray:
    """Drop synthesized/mirrored points that fall inside verified FREE_SPACE ray corridors."""
    if candidate_pts_velo is None or candidate_pts_velo.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    _, _, _, free_space = range_map.query_points(candidate_pts_velo[:, :3], margin_m=margin_m)
    keep = ~free_space
    return np.ascontiguousarray(candidate_pts_velo[keep], dtype=np.float32)
