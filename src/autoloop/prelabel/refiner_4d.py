"""4D Offboard 3D Prelabel Refiner for CVAT multi-frame point-cloud workflows.

Pipeline executed automatically on noisy 3D prelabels prior to CVAT 3D import:
  1. OxTS SE(3) ego-motion compensation into local East-North-Up (ENU) world coordinates.
  2. Ghost track pruning (empty near/mid-range boxes without deleting far sparse tracks).
  3. Fragmented track stitching in world ENU across short occlusion dropouts.
  4. Point-density-weighted rigid-body (h, w, l) dimension locking per track_id.
  5. Bidirectional Rauch-Tung-Striebel (RTS) 6-state Constant-Velocity Kalman Smoother.
  6. 180-degree heading-flip rescue (velocity heading for dynamic, axis consensus for static)
     + circular yaw unwrapping and smoothing across +-pi.
  7. Collision-safe Hermite occlusion gap interpolation back into missing internal frames.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from autoloop.config import GeometryConfig, Refiner4DConfig
from autoloop.core.geometry import (
    compute_bev_iou,
    identity_velo_calib,
    points_in_box3d_velo,
    project_box3d_to_2d,
)
from autoloop.core.schemas import Box2D, Box3D, Calibration, TrackObject

_WGS84_A = 6378137.0
_MAX_VELO_CACHE = 32

CLASS_DIM_PRIORS_M: dict[str, dict[str, tuple[float, float]]] = {
    "car": {"h": (1.1, 2.8), "w": (1.3, 2.5), "l": (2.4, 6.5)},
    "pedestrian": {"h": (1.0, 2.3), "w": (0.25, 1.2), "l": (0.25, 1.4)},
    "cyclist": {"h": (1.1, 2.3), "w": (0.35, 1.3), "l": (1.0, 2.6)},
}

_MAX_SPEED_BY_CLASS: dict[str, float] = {
    "car": 35.0,
    "pedestrian": 4.5,
    "cyclist": 12.0,
}


def wrap_angle(angle: np.ndarray | float) -> np.ndarray:
    """Wrap angle(s) in radians strictly into (-pi, pi]."""
    arr = np.asarray(angle, dtype=np.float64)
    return np.arctan2(np.sin(arr), np.cos(arr))


def is_dimension_outlier(canonical_class: str, box: Box3D) -> bool:
    """Return True if a 3D box falls outside physical class dimension priors."""
    priors = CLASS_DIM_PRIORS_M.get(canonical_class)
    if priors is None:
        return False
    h_lo, h_hi = priors["h"]
    w_lo, w_hi = priors["w"]
    l_lo, l_hi = priors["l"]
    return not (h_lo <= box.h <= h_hi and w_lo <= box.w <= w_hi and l_lo <= box.l <= l_hi)


def _clamp_hwl(
    canonical_class: str, h: float, w: float, length: float
) -> tuple[float, float, float]:
    priors = CLASS_DIM_PRIORS_M.get(canonical_class)
    if priors is None:
        return (max(0.2, h), max(0.2, w), max(0.2, length))
    h_lo, h_hi = priors["h"]
    w_lo, w_hi = priors["w"]
    l_lo, l_hi = priors["l"]
    return (
        float(np.clip(h, h_lo, h_hi)),
        float(np.clip(w, w_lo, w_hi)),
        float(np.clip(length, l_lo, l_hi)),
    )


def unwrap_and_smooth_yaw(yaws: np.ndarray, window: int = 5) -> np.ndarray:
    """Unwrap yaw angles across +-pi, apply centered moving-average smoothing, and re-wrap."""
    arr = np.asarray(yaws, dtype=np.float64)
    if arr.size <= 2 or window <= 1:
        return wrap_angle(arr)
    unwrapped = np.unwrap(arr)
    half = window // 2
    smoothed = np.empty_like(unwrapped)
    n = unwrapped.size
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        smoothed[i] = float(np.mean(unwrapped[lo:hi]))
    return wrap_angle(smoothed)


def _oxts_euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """KITTI OxTS R = Rz(yaw) @ Ry(pitch) @ Rx(roll) mapping IMU -> world ENU."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def parse_kitti_oxts_poses(oxts_path: Path) -> dict[int, np.ndarray]:
    """Parse KITTI Tracking OxTS file into per-frame 4x4 ``T_world_imu`` poses (Mercator ENU)."""
    if not oxts_path.is_file():
        return {}
    lines = [ln.strip() for ln in oxts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}

    poses: dict[int, np.ndarray] = {}
    scale: float | None = None
    origin: np.ndarray | None = None
    for fid, line in enumerate(lines):
        parts = line.split()
        if len(parts) < 6:
            continue
        try:
            lat, lon, alt, roll, pitch, yaw = (float(parts[i]) for i in range(6))
        except ValueError:
            continue
        if not all(math.isfinite(v) for v in (lat, lon, alt, roll, pitch, yaw)):
            continue
        if scale is None:
            scale = math.cos(lat * math.pi / 180.0)
        mx = scale * _WGS84_A * (lon * math.pi / 180.0)
        my = scale * _WGS84_A * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
        mz = alt
        pos = np.array([mx, my, mz], dtype=np.float64)
        if origin is None:
            origin = pos.copy()
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, :3] = _oxts_euler_to_rot(roll, pitch, yaw)
        t_mat[:3, 3] = pos - origin
        poses[fid] = t_mat
    return poses


def compute_cam_to_imu(calib: Calibration) -> np.ndarray | None:
    """Return 4x4 ``T_imu_cam`` mapping rectified cam0 coords to IMU coords, if available."""
    if calib.Tr_imu_to_velo is None:
        return None
    t_cam_velo = calib.R_rect @ calib.Tr_velo_to_cam
    t_velo_cam = np.linalg.inv(t_cam_velo)
    t_imu_velo = np.linalg.inv(calib.Tr_imu_to_velo)
    return t_imu_velo @ t_velo_cam


def box_cam_to_world(
    pos_cam: np.ndarray, ry_cam: float, t_wc: np.ndarray
) -> tuple[np.ndarray, float]:
    """Map KITTI cam_rect bottom-center & rotation_y into world ENU position & yaw."""
    r_wc = t_wc[:3, :3]
    t_vec = t_wc[:3, 3]
    p_world = r_wc @ pos_cam + t_vec
    heading_cam = np.array([math.cos(ry_cam), 0.0, -math.sin(ry_cam)], dtype=np.float64)
    heading_world = r_wc @ heading_cam
    yaw_world = math.atan2(float(heading_world[1]), float(heading_world[0]))
    return p_world, yaw_world


def box_world_to_cam(
    pos_world: np.ndarray, yaw_world: float, t_wc: np.ndarray
) -> tuple[np.ndarray, float]:
    """Inverse map from world ENU position & yaw back to KITTI cam_rect."""
    r_wc = t_wc[:3, :3]
    t_vec = t_wc[:3, 3]
    r_cw = r_wc.T
    p_cam = r_cw @ (pos_world - t_vec)
    heading_world = np.array([math.cos(yaw_world), math.sin(yaw_world), 0.0], dtype=np.float64)
    heading_cam = r_cw @ heading_world
    ry_cam = math.atan2(-float(heading_cam[2]), float(heading_cam[0]))
    return p_cam, ry_cam


def rts_smooth_positions(
    frame_ids: np.ndarray,
    positions: np.ndarray,
    dt_sec: float = 0.1,
    process_noise: float = 1.5,
    meas_noise: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Bidirectional Rauch-Tung-Striebel (RTS) 6-state Constant-Velocity Kalman Smoother.

    Returns:
        (smoothed_positions (N, 3), smoothed_velocities (N, 3)).
    """
    fids = np.asarray(frame_ids, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    if n == 1:
        return pos.copy(), np.zeros((1, 3), dtype=np.float64)

    h_mat = np.zeros((3, 6), dtype=np.float64)
    h_mat[0, 0] = h_mat[1, 1] = h_mat[2, 2] = 1.0
    r_mat = np.eye(3, dtype=np.float64) * (meas_noise**2)
    eye6 = np.eye(6, dtype=np.float64)

    # Initial velocity estimate from first pair
    dt0 = max(1, int(fids[1] - fids[0])) * dt_sec
    v0 = (pos[1] - pos[0]) / dt0

    x_filt = np.zeros((n, 6), dtype=np.float64)
    p_filt = np.zeros((n, 6, 6), dtype=np.float64)
    x_pred = np.zeros((n, 6), dtype=np.float64)
    p_pred = np.zeros((n, 6, 6), dtype=np.float64)
    f_mats = np.zeros((n, 6, 6), dtype=np.float64)

    x_cur = np.concatenate([pos[0], v0])
    p_cur = np.diag([meas_noise**2] * 3 + [4.0] * 3)
    x_filt[0] = x_cur
    p_filt[0] = p_cur

    for k in range(1, n):
        dt = max(1, int(fids[k] - fids[k - 1])) * dt_sec
        f_k = eye6.copy()
        f_k[0, 3] = f_k[1, 4] = f_k[2, 5] = dt
        f_mats[k] = f_k

        q_var = process_noise**2
        q11 = 0.25 * (dt**4) * q_var
        q12 = 0.5 * (dt**3) * q_var
        q22 = (dt**2) * q_var
        q_k = np.zeros((6, 6), dtype=np.float64)
        for axis in range(3):
            q_k[axis, axis] = q11
            q_k[axis, axis + 3] = q12
            q_k[axis + 3, axis] = q12
            q_k[axis + 3, axis + 3] = q22

        xp = f_k @ x_cur
        pp = f_k @ p_cur @ f_k.T + q_k
        x_pred[k] = xp
        p_pred[k] = pp

        innov = pos[k] - h_mat @ xp
        s_mat = h_mat @ pp @ h_mat.T + r_mat
        k_gain = pp @ h_mat.T @ np.linalg.inv(s_mat)
        x_cur = xp + k_gain @ innov
        i_kh = eye6 - k_gain @ h_mat
        p_cur = i_kh @ pp @ i_kh.T + k_gain @ r_mat @ k_gain.T
        x_filt[k] = x_cur
        p_filt[k] = p_cur

    # Backward RTS pass
    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        g_k = p_filt[k] @ f_mats[k + 1].T @ np.linalg.inv(p_pred[k + 1])
        x_smooth[k] = x_filt[k] + g_k @ (x_smooth[k + 1] - x_pred[k + 1])

    return x_smooth[:, :3], x_smooth[:, 3:6]


def fix_heading_flips_180(
    yaws: np.ndarray,
    velocities: np.ndarray,
    *,
    is_world_frame: bool = True,
    heading_min_speed_mps: float = 1.2,
    yaw_smooth_window: int = 5,
) -> tuple[np.ndarray, int, str, float]:
    """Fix 180-degree (+-pi) heading flips using world velocity (dynamic) or axis vote (static).

    Returns:
        (smoothed_yaws, num_flips_fixed, motion_state, median_speed_mps)
    """
    arr = wrap_angle(np.asarray(yaws, dtype=np.float64)).copy()
    n = arr.size
    if n == 0:
        return arr, 0, "static", 0.0

    # Horizontal plane velocity: (vx, vy) in ENU world frame, or (vx, vz) in cam_rect
    if is_world_frame:
        speeds = np.hypot(velocities[:, 0], velocities[:, 1])
        vel_headings = np.arctan2(velocities[:, 1], velocities[:, 0])
    else:
        speeds = np.hypot(velocities[:, 0], velocities[:, 2])
        vel_headings = np.arctan2(-velocities[:, 2], velocities[:, 0])

    median_speed = float(np.median(speeds)) if n >= 2 else 0.0
    motion_state = "dynamic" if median_speed >= heading_min_speed_mps else "static"
    flips_fixed = 0

    if n == 1:
        return arr, 0, motion_state, median_speed

    if motion_state == "dynamic":
        moving_mask = speeds >= 0.75 * heading_min_speed_mps
        if np.any(moving_mask):
            diffs = np.abs(wrap_angle(arr[moving_mask] - vel_headings[moving_mask]))
            aligned_fwd = float(np.mean(diffs <= math.pi / 2.0))
            # Support reversing vehicles: only assume reverse if strongly >= 75% anti-aligned
            target_offset = 0.0 if aligned_fwd >= 0.25 else math.pi
            for i in range(n):
                if moving_mask[i]:
                    ref_yaw = float(wrap_angle(vel_headings[i] + target_offset))
                    if abs(float(wrap_angle(arr[i] - ref_yaw))) > math.pi / 2.0:
                        arr[i] = float(wrap_angle(arr[i] + math.pi))
                        flips_fixed += 1
            # Align any brief low-speed frames to nearest corrected moving frame
            moving_idx = np.where(moving_mask)[0]
            for i in range(n):
                if not moving_mask[i]:
                    nearest = int(moving_idx[np.argmin(np.abs(moving_idx - i))])
                    if abs(float(wrap_angle(arr[i] - arr[nearest]))) > math.pi / 2.0:
                        arr[i] = float(wrap_angle(arr[i] + math.pi))
                        flips_fixed += 1
    else:
        # Static/slow track: doubled-angle axis mean is invariant to 180-deg flips
        doubled_sin = float(np.mean(np.sin(2.0 * arr)))
        doubled_cos = float(np.mean(np.cos(2.0 * arr)))
        axis = 0.5 * math.atan2(doubled_sin, doubled_cos)
        pos_votes = int(np.sum(np.cos(arr - axis) >= 0.0))
        consensus = axis if pos_votes >= (n - pos_votes) else float(wrap_angle(axis + math.pi))
        for i in range(n):
            if abs(float(wrap_angle(arr[i] - consensus))) > math.pi / 2.0:
                arr[i] = float(wrap_angle(arr[i] + math.pi))
                flips_fixed += 1

    smoothed = unwrap_and_smooth_yaw(arr, window=yaw_smooth_window)
    return smoothed, flips_fixed, motion_state, median_speed


def _dedup_track_objects(objs: list[TrackObject]) -> list[TrackObject]:
    by_fid: dict[int, TrackObject] = {}
    for obj in objs:
        prev = by_fid.get(obj.frame_id)
        if prev is None or (obj.score or 0.0) >= (prev.score or 0.0):
            by_fid[obj.frame_id] = obj
    return [by_fid[f] for f in sorted(by_fid.keys())]


def _relative_dim_diff(hwl_a: np.ndarray, hwl_b: np.ndarray) -> float:
    denom = np.maximum(np.maximum(np.abs(hwl_a), np.abs(hwl_b)), 1e-6)
    return float(np.max(np.abs(hwl_a - hwl_b) / denom))


def _estimate_endpoint_velocity(
    fids: np.ndarray,
    positions: np.ndarray,
    *,
    at_end: bool,
    dt_sec: float,
    max_speed_mps: float,
) -> np.ndarray:
    if fids.size < 2:
        return np.zeros(3, dtype=np.float64)
    k = min(5, int(fids.size))
    sub_f = fids[-k:] if at_end else fids[:k]
    sub_p = positions[-k:] if at_end else positions[:k]
    span_t = float(sub_f[-1] - sub_f[0]) * dt_sec
    if span_t <= 1e-6:
        return np.zeros(3, dtype=np.float64)
    vel = (sub_p[-1] - sub_p[0]) / span_t
    spd = float(np.linalg.norm(vel))
    if spd > max_speed_mps:
        vel = vel * (max_speed_mps / spd)
    return vel


def _stitch_fragmented_tracks(
    tracks: dict[int, list[TrackObject]],
    t_world_cam_by_fid: dict[int, np.ndarray],
    cfg: Refiner4DConfig,
) -> tuple[dict[int, list[TrackObject]], list[dict[str, Any]]]:
    """Merge fragmented same-class track IDs across short occlusion gaps in World ENU."""
    if len(tracks) <= 1:
        return tracks, []

    merged = {tid: _dedup_track_objects(objs) for tid, objs in tracks.items() if objs}
    stitch_events: list[dict[str, Any]] = []

    def _track_world_positions(objs: list[TrackObject]) -> tuple[np.ndarray, np.ndarray, bool]:
        fids = np.array([o.frame_id for o in objs], dtype=np.int64)
        can_world = bool(t_world_cam_by_fid) and all(
            int(f) in t_world_cam_by_fid for f in fids
        )
        if can_world:
            pts = np.vstack(
                [
                    box_cam_to_world(
                        np.array([o.box3d.x, o.box3d.y, o.box3d.z], dtype=np.float64),
                        o.box3d.rotation_y,
                        t_world_cam_by_fid[o.frame_id],
                    )[0]
                    for o in objs
                ]
            )
        else:
            pts = np.array([[o.box3d.x, o.box3d.y, o.box3d.z] for o in objs], dtype=np.float64)
        return fids, pts, can_world

    # Iteratively stitch best pairs (handles multi-hop fragmentation A -> B -> C)
    while True:
        meta: dict[int, dict[str, Any]] = {}
        for tid, objs in merged.items():
            fids, pts, is_world = _track_world_positions(objs)
            cls_name = objs[0].canonical_class
            max_spd = _MAX_SPEED_BY_CLASS.get(cls_name, 25.0)
            hwl = np.median([[o.box3d.h, o.box3d.w, o.box3d.l] for o in objs], axis=0)
            meta[tid] = {
                "class": cls_name,
                "fids": fids,
                "pts": pts,
                "is_world": is_world,
                "start_fid": int(fids[0]),
                "end_fid": int(fids[-1]),
                "start_pos": pts[0],
                "end_pos": pts[-1],
                "start_vel": _estimate_endpoint_velocity(
                    fids, pts, at_end=False, dt_sec=cfg.dt_sec, max_speed_mps=max_spd
                ),
                "end_vel": _estimate_endpoint_velocity(
                    fids, pts, at_end=True, dt_sec=cfg.dt_sec, max_speed_mps=max_spd
                ),
                "hwl": hwl,
            }

        best_pair: tuple[float, int, int, int] | None = None
        tids = sorted(meta.keys())
        for tid_a in tids:
            ma = meta[tid_a]
            for tid_b in tids:
                if tid_a == tid_b:
                    continue
                mb = meta[tid_b]
                if ma["class"] != mb["class"] or ma["is_world"] != mb["is_world"]:
                    continue
                gap = mb["start_fid"] - ma["end_fid"]
                if gap < 1 or gap > cfg.max_stitch_gap_frames:
                    continue
                if _relative_dim_diff(ma["hwl"], mb["hwl"]) > cfg.stitch_max_size_diff_ratio:
                    continue

                dt_gap = gap * cfg.dt_sec
                pred_b = ma["end_pos"] + ma["end_vel"] * dt_gap
                pred_a = mb["start_pos"] - mb["start_vel"] * dt_gap

                if ma["is_world"]:
                    d_b = float(
                        np.hypot(pred_b[0] - mb["start_pos"][0], pred_b[1] - mb["start_pos"][1])
                    )
                    d_a = float(
                        np.hypot(pred_a[0] - ma["end_pos"][0], pred_a[1] - ma["end_pos"][1])
                    )
                    extrap_d = 0.5 * (d_b + d_a)
                    static_d = float(
                        np.hypot(
                            mb["start_pos"][0] - ma["end_pos"][0],
                            mb["start_pos"][1] - ma["end_pos"][1],
                        )
                    )
                    vert_d = abs(float(mb["start_pos"][2] - ma["end_pos"][2]))
                else:
                    d_b = float(
                        np.hypot(pred_b[0] - mb["start_pos"][0], pred_b[2] - mb["start_pos"][2])
                    )
                    d_a = float(
                        np.hypot(pred_a[0] - ma["end_pos"][0], pred_a[2] - ma["end_pos"][2])
                    )
                    extrap_d = 0.5 * (d_b + d_a)
                    static_d = float(
                        np.hypot(
                            mb["start_pos"][0] - ma["end_pos"][0],
                            mb["start_pos"][2] - ma["end_pos"][2],
                        )
                    )
                    vert_d = abs(float(mb["start_pos"][1] - ma["end_pos"][1]))

                dist = min(extrap_d, static_d)
                max_dist = (
                    cfg.stitch_max_dist_m
                    if ma["class"] == "car"
                    else 0.65 * cfg.stitch_max_dist_m
                )
                if dist <= max_dist and vert_d <= 1.2:
                    score = dist + 0.05 * gap
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, tid_a, tid_b, gap)

        if best_pair is None:
            break

        best_score, tid_a, tid_b, gap = best_pair
        # Re-label track B objects with track_id = tid_a
        reassigned_b = [
            TrackObject(
                frame_id=o.frame_id,
                track_id=tid_a,
                raw_type=o.raw_type,
                canonical_class=o.canonical_class,
                truncation=o.truncation,
                occluded=o.occluded,
                alpha=o.alpha,
                box2d=o.box2d,
                box3d=o.box3d,
                score=o.score,
            )
            for o in merged[tid_b]
        ]
        merged[tid_a] = _dedup_track_objects(merged[tid_a] + reassigned_b)
        del merged[tid_b]
        stitch_events.append(
            {
                "kept_track_id": tid_a,
                "merged_track_id": tid_b,
                "gap_frames": gap,
                "match_score_m": round(best_score, 3),
            }
        )

    return merged, stitch_events


def _hermite_pos(
    p0: np.ndarray,
    v0: np.ndarray,
    p1: np.ndarray,
    v1: np.ndarray,
    u: float,
    span_sec: float,
) -> np.ndarray:
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * p0 + h10 * (span_sec * v0) + h01 * p1 + h11 * (span_sec * v1)


def refine_3d_prelabels_sequence(
    seq_id: str,
    frames_objects: dict[int, list[TrackObject]],
    calib: Calibration | None = None,
    velodyne_loader: Callable[[int], np.ndarray | None] | None = None,
    oxts_poses: dict[int, np.ndarray] | None = None,
    refiner_cfg: Refiner4DConfig | None = None,
    geom_cfg: GeometryConfig | None = None,
    image_size: tuple[int, int] = (1242, 375),
) -> tuple[dict[int, list[TrackObject]], dict[str, Any]]:
    """Run full 4D offboard cleanup on noisy 3D prelabels for a single sequence.

    Returns:
        (refined_frames_objects, report_dict)
    """
    cfg = refiner_cfg or Refiner4DConfig()
    eff_calib = calib or identity_velo_calib()
    z_cut_max = geom_cfg.z_cut_max_m if geom_cfg is not None else 0.15
    z_cut_ratio = geom_cfg.z_cut_height_ratio if geom_cfg is not None else 0.15

    # Small LRU cache for Velodyne point clouds
    velo_cache: OrderedDict[int, np.ndarray | None] = OrderedDict()

    def _get_velo(fid: int) -> np.ndarray | None:
        if velodyne_loader is None:
            return None
        if fid in velo_cache:
            velo_cache.move_to_end(fid)
            return velo_cache[fid]
        pts = velodyne_loader(fid)
        velo_cache[fid] = pts
        if len(velo_cache) > _MAX_VELO_CACHE:
            velo_cache.popitem(last=False)
        return pts

    # Build per-frame T_world_cam poses when OxTS & IMU calib exist
    t_cam_imu = compute_cam_to_imu(eff_calib)
    t_world_cam: dict[int, np.ndarray] = {}
    if oxts_poses and t_cam_imu is not None:
        for fid, t_wi in oxts_poses.items():
            t_world_cam[fid] = t_wi @ t_cam_imu

    # 1. Group observations by track_id (keep track_id < 0 untouched as single-frame objects)
    raw_tracks: dict[int, list[TrackObject]] = {}
    untracked: list[TrackObject] = []
    for fid in sorted(frames_objects.keys()):
        for obj in frames_objects[fid]:
            if obj.track_id >= 0:
                raw_tracks.setdefault(obj.track_id, []).append(obj)
            else:
                untracked.append(obj)

    input_track_count = len(raw_tracks)
    input_box_count = sum(len(v) for v in raw_tracks.values()) + len(untracked)

    # 2. Ghost track pruning (only when LiDAR is supplied; preserves far sparse tracks)
    point_counts_cache: dict[tuple[int, int], int] = {}
    ghost_track_ids: list[int] = []
    kept_tracks: dict[int, list[TrackObject]] = {}

    for tid, objs in sorted(raw_tracks.items()):
        deduped = _dedup_track_objects(objs)
        if velodyne_loader is not None and cfg.min_track_pts_to_keep > 0.0:
            median_range = float(np.median([o.box3d.range_m for o in deduped]))
            # Sample up to 12 evenly spaced frames per track to evaluate LiDAR support fast
            sample_idx = np.linspace(0, len(deduped) - 1, min(len(deduped), 12), dtype=int)
            counts: list[int] = []
            for idx in sorted(set(int(i) for i in sample_idx)):
                o = deduped[idx]
                pts = _get_velo(o.frame_id)
                if pts is None:
                    continue
                cnt = int(
                    np.count_nonzero(
                        points_in_box3d_velo(
                            pts,
                            o.box3d,
                            eff_calib,
                            z_cut_max_m=z_cut_max,
                            z_cut_height_ratio=z_cut_ratio,
                        )
                    )
                )
                point_counts_cache[(tid, o.frame_id)] = cnt
                counts.append(cnt)
            if counts and median_range < cfg.ghost_max_range_m:
                mean_pts = float(np.mean(counts))
                max_pts = int(max(counts))
                if mean_pts < cfg.min_track_pts_to_keep and max_pts < max(
                    3, int(cfg.min_track_pts_to_keep * 2)
                ):
                    ghost_track_ids.append(tid)
                    continue
        kept_tracks[tid] = deduped

    # 3. Track stitching across occlusion dropouts
    stitched_tracks, stitch_events = _stitch_fragmented_tracks(kept_tracks, t_world_cam, cfg)

    # 4. Per-track: rigid-body size lock + RTS smoothing + 180-deg flip rescue
    refined_by_frame: dict[int, list[TrackObject]] = {}
    for o in untracked:
        refined_by_frame.setdefault(o.frame_id, []).append(o)

    pending_gap_fills: list[tuple[int, TrackObject]] = []
    total_flips_fixed = 0
    world_comp_tracks = 0
    static_count = 0
    dynamic_count = 0
    pos_j_before: list[float] = []
    pos_j_after: list[float] = []
    size_std_before: list[float] = []
    refined_track_ids: set[int] = set()

    for tid in sorted(stitched_tracks.keys()):
        objs = _dedup_track_objects(stitched_tracks[tid])
        if not objs:
            continue
        fids = np.array([o.frame_id for o in objs], dtype=np.int64)
        cls_name = objs[0].canonical_class

        # Rigid-body density-weighted size locking
        dims = np.array([[o.box3d.h, o.box3d.w, o.box3d.l] for o in objs], dtype=np.float64)
        if len(objs) >= 3:
            size_std_before.append(float(np.mean(np.std(dims, axis=0))))

        pts_for_track = [point_counts_cache.get((tid, o.frame_id), -1) for o in objs]
        valid_pt_idx = [i for i, c in enumerate(pts_for_track) if c >= 0]
        if len(valid_pt_idx) >= 2:
            valid_pt_idx.sort(key=lambda i: pts_for_track[i], reverse=True)
            top_k = max(1, int(math.ceil(len(valid_pt_idx) * cfg.size_lock_top_density_frac)))
            chosen_dims = dims[valid_pt_idx[:top_k]]
            raw_hwl = np.median(chosen_dims, axis=0)
        else:
            raw_hwl = np.median(dims, axis=0)
        locked_h, locked_w, locked_l = _clamp_hwl(
            cls_name, float(raw_hwl[0]), float(raw_hwl[1]), float(raw_hwl[2])
        )

        # World ENU transform if poses available for all observed frames
        can_world = bool(t_world_cam) and all(int(f) in t_world_cam for f in fids)
        if can_world:
            world_comp_tracks += 1
            pos_list: list[np.ndarray] = []
            yaw_list: list[float] = []
            for o in objs:
                pw, yw = box_cam_to_world(
                    np.array([o.box3d.x, o.box3d.y, o.box3d.z], dtype=np.float64),
                    o.box3d.rotation_y,
                    t_world_cam[o.frame_id],
                )
                pos_list.append(pw)
                yaw_list.append(yw)
            pos_in = np.vstack(pos_list)
            yaw_in = np.array(yaw_list, dtype=np.float64)
        else:
            pos_in = np.array([[o.box3d.x, o.box3d.y, o.box3d.z] for o in objs], dtype=np.float64)
            yaw_in = np.array([o.box3d.rotation_y for o in objs], dtype=np.float64)

        sm_pos, sm_vel = rts_smooth_positions(
            fids,
            pos_in,
            dt_sec=cfg.dt_sec,
            process_noise=cfg.rts_process_noise,
            meas_noise=cfg.rts_meas_noise,
        )
        sm_yaws, flips_fixed, motion_state, _ = fix_heading_flips_180(
            yaw_in,
            sm_vel,
            is_world_frame=can_world,
            heading_min_speed_mps=cfg.heading_min_speed_mps,
            yaw_smooth_window=cfg.yaw_smooth_window,
        )
        total_flips_fixed += flips_fixed
        if motion_state == "dynamic":
            dynamic_count += 1
        else:
            static_count += 1

        if len(objs) >= 3:
            acc_b = np.linalg.norm(pos_in[2:] - 2.0 * pos_in[1:-1] + pos_in[:-2], axis=1)
            acc_a = np.linalg.norm(sm_pos[2:] - 2.0 * sm_pos[1:-1] + sm_pos[:-2], axis=1)
            pos_j_before.append(float(np.mean(acc_b)))
            pos_j_after.append(float(np.mean(acc_a)))

        # Emit refined observed boxes
        for idx, orig in enumerate(objs):
            if can_world:
                p_cam, ry_cam = box_world_to_cam(
                    sm_pos[idx], float(sm_yaws[idx]), t_world_cam[orig.frame_id]
                )
            else:
                p_cam = sm_pos[idx]
                ry_cam = float(sm_yaws[idx])
            new_b3 = Box3D(
                h=locked_h,
                w=locked_w,
                l=locked_l,
                x=float(p_cam[0]),
                y=float(p_cam[1]),
                z=float(p_cam[2]),
                rotation_y=ry_cam,
            )
            proj_b2 = (
                project_box3d_to_2d(new_b3, eff_calib, image_size)
                if calib is not None
                else orig.box2d
            ) or orig.box2d
            refined_by_frame.setdefault(orig.frame_id, []).append(
                TrackObject(
                    frame_id=orig.frame_id,
                    track_id=tid,
                    raw_type=orig.raw_type,
                    canonical_class=cls_name,
                    truncation=orig.truncation,
                    occluded=orig.occluded,
                    alpha=orig.alpha,
                    box2d=proj_b2,
                    box3d=new_b3,
                    score=orig.score,
                )
            )
        refined_track_ids.add(tid)

        # Queue internal occlusion gap fills (including newly stitched gaps)
        for idx in range(len(objs) - 1):
            f0, f1 = int(fids[idx]), int(fids[idx + 1])
            missing_cnt = f1 - f0 - 1
            if missing_cnt < 1 or missing_cnt > cfg.max_stitch_gap_frames:
                continue
            span_sec = float(f1 - f0) * cfg.dt_sec
            dyaw = float(wrap_angle(sm_yaws[idx + 1] - sm_yaws[idx]))
            s0 = objs[idx].score
            s1 = objs[idx + 1].score
            fill_score = (
                min(s0, s1)
                if (s0 is not None and s1 is not None)
                else (s0 if s0 is not None else s1)
            )
            for mid_fid in range(f0 + 1, f1):
                if can_world and mid_fid not in t_world_cam:
                    continue
                u = float(mid_fid - f0) / float(f1 - f0)
                p_interp = _hermite_pos(
                    sm_pos[idx], sm_vel[idx], sm_pos[idx + 1], sm_vel[idx + 1], u, span_sec
                )
                y_interp = float(wrap_angle(sm_yaws[idx] + u * dyaw))
                if can_world:
                    p_cam, ry_cam = box_world_to_cam(p_interp, y_interp, t_world_cam[mid_fid])
                else:
                    p_cam, ry_cam = p_interp, y_interp
                # Skip boxes behind camera plane when using camera coords
                if calib is not None and float(p_cam[2]) <= 0.5:
                    continue
                fill_b3 = Box3D(
                    h=locked_h,
                    w=locked_w,
                    l=locked_l,
                    x=float(p_cam[0]),
                    y=float(p_cam[1]),
                    z=float(p_cam[2]),
                    rotation_y=ry_cam,
                )
                fill_b2 = (
                    project_box3d_to_2d(fill_b3, eff_calib, image_size)
                    if calib is not None
                    else Box2D(0.0, 0.0, 1.0, 1.0)
                ) or Box2D(0.0, 0.0, 1.0, 1.0)
                pending_gap_fills.append(
                    (
                        mid_fid,
                        TrackObject(
                            frame_id=mid_fid,
                            track_id=tid,
                            raw_type=objs[idx].raw_type,
                            canonical_class=cls_name,
                            truncation=0.0,
                            occluded=1,
                            alpha=0.0,
                            box2d=fill_b2,
                            box3d=fill_b3,
                            score=fill_score,
                        ),
                    )
                )

    # 5. Insert collision-safe gap fills (guard against overlapping neighboring vehicles in BEV)
    gaps_filled = 0
    gaps_blocked_collision = 0
    for mid_fid, cand_obj in pending_gap_fills:
        existing = refined_by_frame.get(mid_fid, [])
        if any(
            other.track_id != cand_obj.track_id
            and compute_bev_iou(cand_obj.box3d, other.box3d) > cfg.gap_fill_max_bev_iou
            for other in existing
        ):
            gaps_blocked_collision += 1
            continue
        refined_by_frame.setdefault(mid_fid, []).append(cand_obj)
        gaps_filled += 1

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    output_box_count = sum(len(v) for v in refined_by_frame.values())
    report: dict[str, Any] = {
        "seq_id": seq_id,
        "coordinate_frame": (
            "world_oxts_compensated"
            if world_comp_tracks == len(stitched_tracks) and stitched_tracks
            else "mixed"
            if world_comp_tracks > 0
            else "ego_relative"
        ),
        "input_tracks": input_track_count,
        "output_tracks": len(stitched_tracks),
        "input_boxes": input_box_count,
        "output_boxes": output_box_count,
        "ghost_tracks_removed": len(ghost_track_ids),
        "ghost_track_ids": ghost_track_ids,
        "stitched_merges": len(stitch_events),
        "stitch_events": stitch_events,
        "heading_flips_fixed": total_flips_fixed,
        "occlusion_gaps_filled": gaps_filled,
        "occlusion_gaps_blocked_collision": gaps_blocked_collision,
        "static_tracks": static_count,
        "dynamic_tracks": dynamic_count,
        "refined_track_ids": sorted(refined_track_ids),
        "smoothing_summary": {
            "mean_pos_jitter_before_m": _mean(pos_j_before),
            "mean_pos_jitter_after_m": _mean(pos_j_after),
            "mean_size_std_before_m": _mean(size_std_before),
            "mean_size_std_after_m": 0.0,
        },
    }
    return refined_by_frame, report
