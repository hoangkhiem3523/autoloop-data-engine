"""4D Offboard Auto-Labeling core inspired by Chinese AD data engines (Waymo/Huawei/Li Auto).

Implements:
  1. OxTS SE(3) ego-motion compensation into a local East-North-Up (ENU) world frame so
     parked vs. moving vehicles are separated accurately even while ego drives fast.
  2. Circular yaw unwrapping and smoothing across the +-pi boundary.
  3. Bidirectional Rauch-Tung-Striebel (RTS) 6-state Constant-Velocity Kalman Smoother.
  4. Median (h, w, l) dimension locking and Static vs. Dynamic classification.
  5. Track-Local Multi-Sweep aggregation using RTS-smoothed poses in canonical box coords.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from autoloop.config import DatasetConfig
from autoloop.core.geometry import parse_kitti_calib, velo_to_cam_rect
from autoloop.core.schemas import Box3D, Calibration, TrackObject
from autoloop.data.kitti_tracking import load_velodyne_bin, parse_kitti_tracking_labels

_WGS84_A = 6378137.0
_MAX_VELO_CACHE = 24


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def unwrap_and_smooth_yaw(yaws: np.ndarray, window: int = 5) -> np.ndarray:
    """Unwrap yaw angles across +-pi, apply centered moving-average smoothing, and re-wrap."""
    arr = np.asarray(yaws, dtype=np.float64)
    if arr.size <= 2 or window <= 1:
        return _wrap_angle(arr)
    unwrapped = np.unwrap(arr)
    half = window // 2
    smoothed = np.empty_like(unwrapped)
    n = unwrapped.size
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        smoothed[i] = float(np.mean(unwrapped[lo:hi]))
    return _wrap_angle(smoothed)


def _rotation_y(ry: float) -> np.ndarray:
    c = float(np.cos(ry))
    s = float(np.sin(ry))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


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


def _cam_to_world_pose(
    t_world_imu: np.ndarray,
    t_cam_to_imu: np.ndarray,
) -> np.ndarray:
    return t_world_imu @ t_cam_to_imu


def _box_cam_to_world(
    pos_cam: np.ndarray, ry_cam: float, t_wc: np.ndarray
) -> tuple[np.ndarray, float]:
    r_wc = t_wc[:3, :3]
    t_vec = t_wc[:3, 3]
    p_world = r_wc @ pos_cam + t_vec
    heading_cam = np.array([math.cos(ry_cam), 0.0, -math.sin(ry_cam)], dtype=np.float64)
    heading_world = r_wc @ heading_cam
    yaw_world = math.atan2(float(heading_world[1]), float(heading_world[0]))
    return p_world, yaw_world


def _box_world_to_cam(
    pos_world: np.ndarray, yaw_world: float, t_wc: np.ndarray
) -> tuple[np.ndarray, float]:
    r_wc = t_wc[:3, :3]
    t_vec = t_wc[:3, 3]
    r_cw = r_wc.T
    p_cam = r_cw @ (pos_world - t_vec)
    heading_world = np.array([math.cos(yaw_world), math.sin(yaw_world), 0.0], dtype=np.float64)
    heading_cam = r_cw @ heading_world
    ry_cam = math.atan2(-float(heading_cam[2]), float(heading_cam[0]))
    return p_cam, ry_cam


def rts_smooth_track_3d(
    frames: list[int],
    positions: np.ndarray,
    yaws: np.ndarray,
    dims_hwl: np.ndarray,
    dt: float = 0.1,
    process_var: float = 1.0,
    meas_var: float = 0.25,
    static_speed_threshold_mps: float = 0.5,
    yaw_window: int = 5,
) -> dict[str, Any]:
    """Run forward Constant-Velocity KF + backward RTS smoother on a 3D track."""
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not (math.isfinite(meas_var) and meas_var > 0.0):
        raise ValueError(f"meas_var must be finite and > 0, got {meas_var}")
    if not (math.isfinite(process_var) and process_var >= 0.0):
        raise ValueError(f"process_var must be finite and >= 0, got {process_var}")

    pos = np.asarray(positions, dtype=np.float64)
    yaw_arr = np.asarray(yaws, dtype=np.float64)
    dims = np.asarray(dims_hwl, dtype=np.float64)
    n = len(frames)
    if n == 0:
        raise ValueError("Cannot smooth an empty track")
    if pos.shape != (n, 3) or yaw_arr.shape != (n,) or dims.shape != (n, 3):
        raise ValueError("Inconsistent track array shapes")
    if any(frames[k] <= frames[k - 1] for k in range(1, n)):
        raise ValueError("frames must be strictly increasing")
    if not (
        np.all(np.isfinite(pos)) and np.all(np.isfinite(yaw_arr)) and np.all(np.isfinite(dims))
    ):
        raise ValueError("Track arrays must contain only finite values")

    # Track-level median dimension lock removes frame-to-frame box size jitter
    locked_hwl = np.median(dims, axis=0)
    smoothed_dims = np.tile(locked_hwl, (n, 1))
    smoothed_yaws = unwrap_and_smooth_yaw(yaw_arr, window=yaw_window)

    if n == 1:
        return {
            "positions": pos.copy(),
            "velocities": np.zeros((1, 3), dtype=np.float64),
            "yaws": smoothed_yaws,
            "dims_hwl": smoothed_dims,
            "locked_hwl": locked_hwl,
            "median_speed_mps": 0.0,
            "motion_state": "static",
            "diagnostics": {
                "pos_jitter_before_m": 0.0,
                "pos_jitter_after_m": 0.0,
                "yaw_jitter_before_rad": 0.0,
                "yaw_jitter_after_rad": 0.0,
                "size_std_before_m": 0.0,
                "size_std_after_m": 0.0,
            },
        }

    # Measurement matrix observes [x, y, z] from state [x, y, z, vx, vy, vz]
    h_mat = np.zeros((3, 6), dtype=np.float64)
    h_mat[:, :3] = np.eye(3)
    r_mat = np.eye(3, dtype=np.float64) * meas_var
    eye6 = np.eye(6, dtype=np.float64)

    x_filt = np.zeros((n, 6), dtype=np.float64)
    p_filt = np.zeros((n, 6, 6), dtype=np.float64)
    x_pred = np.zeros((n, 6), dtype=np.float64)
    p_pred = np.zeros((n, 6, 6), dtype=np.float64)
    f_mats: list[np.ndarray] = []

    x_curr = np.zeros(6, dtype=np.float64)
    x_curr[:3] = pos[0]
    p_curr = np.diag([meas_var, meas_var, meas_var, 4.0, 4.0, 4.0]).astype(np.float64)
    x_filt[0] = x_curr
    p_filt[0] = p_curr

    # Forward Kalman Filter pass
    for k in range(1, n):
        gap = float(frames[k] - frames[k - 1]) * dt
        f_mat = np.eye(6, dtype=np.float64)
        f_mat[0, 3] = gap
        f_mat[1, 4] = gap
        f_mat[2, 5] = gap
        f_mats.append(f_mat)

        # Piecewise white-noise acceleration covariance Q(gap)
        g2 = gap * gap
        g3 = g2 * gap / 2.0
        g4 = g2 * g2 / 4.0
        q_block = np.array([[g4, g3], [g3, g2]], dtype=np.float64) * process_var
        q_mat = np.zeros((6, 6), dtype=np.float64)
        for axis in range(3):
            q_mat[axis, axis] = q_block[0, 0]
            q_mat[axis, axis + 3] = q_block[0, 1]
            q_mat[axis + 3, axis] = q_block[1, 0]
            q_mat[axis + 3, axis + 3] = q_block[1, 1]

        xp = f_mat @ x_filt[k - 1]
        pp = f_mat @ p_filt[k - 1] @ f_mat.T + q_mat
        x_pred[k] = xp
        p_pred[k] = pp

        innov = pos[k] - (h_mat @ xp)
        s_mat = h_mat @ pp @ h_mat.T + r_mat
        k_gain = pp @ h_mat.T @ np.linalg.inv(s_mat)

        x_filt[k] = xp + k_gain @ innov
        i_kh = eye6 - k_gain @ h_mat
        # Joseph-form covariance update for numerical stability
        p_filt[k] = i_kh @ pp @ i_kh.T + k_gain @ r_mat @ k_gain.T

    # Backward Rauch-Tung-Striebel (RTS) smoothing pass
    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        f_next = f_mats[k]
        p_next_pred = p_pred[k + 1]
        g_mat = p_filt[k] @ f_next.T @ np.linalg.pinv(p_next_pred)
        x_smooth[k] = x_filt[k] + g_mat @ (x_smooth[k + 1] - x_pred[k + 1])

    smoothed_pos = x_smooth[:, :3]
    smoothed_vel = x_smooth[:, 3:]
    speeds = np.linalg.norm(smoothed_vel, axis=1)
    median_speed = float(np.median(speeds))
    motion_state = "dynamic" if median_speed > static_speed_threshold_mps else "static"

    def _second_diff_norm(arr: np.ndarray) -> float:
        if arr.shape[0] < 3:
            return 0.0
        accel = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        return float(np.mean(np.linalg.norm(accel, axis=1)))

    def _yaw_second_diff(arr: np.ndarray) -> float:
        if arr.size < 3:
            return 0.0
        u = np.unwrap(arr)
        return float(np.mean(np.abs(u[2:] - 2.0 * u[1:-1] + u[:-2])))

    return {
        "positions": smoothed_pos,
        "velocities": smoothed_vel,
        "yaws": smoothed_yaws,
        "dims_hwl": smoothed_dims,
        "locked_hwl": locked_hwl,
        "median_speed_mps": round(median_speed, 4),
        "motion_state": motion_state,
        "diagnostics": {
            "pos_jitter_before_m": round(_second_diff_norm(pos), 5),
            "pos_jitter_after_m": round(_second_diff_norm(smoothed_pos), 5),
            "yaw_jitter_before_rad": round(_yaw_second_diff(yaw_arr), 5),
            "yaw_jitter_after_rad": round(_yaw_second_diff(smoothed_yaws), 5),
            "size_std_before_m": round(float(np.mean(np.std(dims, axis=0))), 5),
            "size_std_after_m": 0.0,
        },
    }


def aggregate_track_local_multisweep(
    track_objs: list[TrackObject],
    target_idx: int,
    calib: Calibration,
    velodyne_loader: Callable[[int], np.ndarray | None],
    window_radius: int = 2,
    margin_m: float = 0.5,
    smoothed_boxes: list[Box3D] | None = None,
    z_cut_max_m: float = 0.0,
    z_cut_height_ratio: float = 0.0,
) -> dict[str, Any]:
    """Aggregate LiDAR points around a tracked object across neighboring frames in box-local coords.

    Filters strictly by ``abs(obj.frame_id - target_fid) <= window_radius`` so gaps in a track
    do not pull temporally distant sweeps. Uses ``smoothed_boxes`` when provided (RT-11).
    """
    n = len(track_objs)
    if not (0 <= target_idx < n):
        raise IndexError(f"target_idx {target_idx} out of range for track length {n}")
    if smoothed_boxes is not None and len(smoothed_boxes) != n:
        raise ValueError("smoothed_boxes length must match track_objs length")

    target_fid = track_objs[target_idx].frame_id
    neighbor_indices = [
        j for j in range(n) if abs(track_objs[j].frame_id - target_fid) <= window_radius
    ]

    local_chunks: list[np.ndarray] = []
    dt_chunks: list[np.ndarray] = []
    single_pts = 0
    frames_used = 0

    for j in neighbor_indices:
        obj = track_objs[j]
        pts_velo = velodyne_loader(obj.frame_id)
        if pts_velo is None or pts_velo.size == 0:
            continue
        pts_cam = velo_to_cam_rect(pts_velo, calib)
        b = smoothed_boxes[j] if smoothed_boxes is not None else obj.box3d
        shifted = pts_cam - np.array([b.x, b.y, b.z], dtype=np.float64)
        local = (_rotation_y(b.rotation_y).T @ shifted.T).T

        z_cut = 0.0
        if z_cut_max_m > 0.0 and z_cut_height_ratio > 0.0:
            z_cut = min(z_cut_max_m, z_cut_height_ratio * b.h)

        # Strict box crop + margin (typically ~500-2,000 pts instead of 120,000 global pts)
        mask = (
            (np.abs(local[:, 0]) <= b.l / 2.0 + margin_m)
            & (local[:, 1] >= -b.h - margin_m)
            & (local[:, 1] <= margin_m)
            & (np.abs(local[:, 2]) <= b.w / 2.0 + margin_m)
        )
        # Strict inside-box count for apples-to-apples density rescue comparison
        in_box = (
            (np.abs(local[:, 0]) <= b.l / 2.0)
            & (local[:, 1] >= -b.h)
            & (local[:, 1] <= -z_cut)
            & (np.abs(local[:, 2]) <= b.w / 2.0)
        )
        if j == target_idx:
            single_pts = int(np.sum(in_box))

        cropped = local[mask]
        if cropped.shape[0] > 0:
            local_chunks.append(cropped)
            dt_chunks.append(np.full(cropped.shape[0], obj.frame_id - target_fid, dtype=np.int32))
        frames_used += 1

    target_box = (
        smoothed_boxes[target_idx]
        if smoothed_boxes is not None
        else track_objs[target_idx].box3d
    )
    target_z_cut = 0.0
    if z_cut_max_m > 0.0 and z_cut_height_ratio > 0.0:
        target_z_cut = min(z_cut_max_m, z_cut_height_ratio * target_box.h)

    if local_chunks:
        merged = np.vstack(local_chunks)
        deltas = np.concatenate(dt_chunks)
        in_target = (
            (np.abs(merged[:, 0]) <= target_box.l / 2.0)
            & (merged[:, 1] >= -target_box.h)
            & (merged[:, 1] <= -target_z_cut)
            & (np.abs(merged[:, 2]) <= target_box.w / 2.0)
        )
        multi_pts = int(np.sum(in_target))
    else:
        merged = np.empty((0, 3), dtype=np.float64)
        deltas = np.empty((0,), dtype=np.int32)
        multi_pts = 0

    gain = round(multi_pts / max(1, single_pts), 2) if multi_pts > 0 else 0.0
    return {
        "frame_id": target_fid,
        "track_id": track_objs[target_idx].track_id,
        "frames_aggregated": frames_used,
        "single_sweep_pts": single_pts,
        "multi_sweep_pts": multi_pts,
        "density_gain_ratio": gain,
        "local_points": merged,
        "delta_t": deltas,
    }


def _dedup_track_objects(objs: list[TrackObject]) -> list[TrackObject]:
    """Keep strictly increasing unique frame_id entries per track."""
    seen: set[int] = set()
    out: list[TrackObject] = []
    for obj in sorted(objs, key=lambda o: o.frame_id):
        if obj.frame_id in seen:
            continue
        seen.add(obj.frame_id)
        out.append(obj)
    return out


def run_offboard_4d_sequence(
    root_dir: Path,
    seq_id: str,
    dataset_cfg: DatasetConfig,
    window_radius: int = 2,
    max_tracks: int | None = None,
    max_velo_cache: int = _MAX_VELO_CACHE,
) -> dict[str, Any]:
    """Run OxTS-compensated 4D RTS smoothing and Track-Local Multi-Sweep rescue audit."""
    label_path = root_dir / "training" / "label_02" / f"{seq_id}.txt"
    calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
    oxts_path = root_dir / "training" / "oxts" / f"{seq_id}.txt"
    velo_dir = root_dir / "training" / "velodyne" / seq_id
    if not label_path.is_file() or not calib_path.is_file():
        raise FileNotFoundError(f"Missing label or calib for seq {seq_id} under {root_dir}")

    calib = parse_kitti_calib(calib_path)
    oxts_poses = parse_kitti_oxts_poses(oxts_path)
    t_cam_to_imu: np.ndarray | None = None
    if oxts_poses and calib.Tr_imu_to_velo is not None:
        t_cam_to_imu = np.linalg.inv(calib.R_rect @ calib.Tr_velo_to_cam @ calib.Tr_imu_to_velo)

    frames, _ = parse_kitti_tracking_labels(
        label_path, dataset_cfg.class_map, set(dataset_cfg.ignore_classes)
    )

    tracks: dict[int, list[TrackObject]] = {}
    for fid in sorted(frames.keys()):
        for obj in frames[fid]:
            if obj.track_id >= 0:
                tracks.setdefault(obj.track_id, []).append(obj)

    velo_cache: OrderedDict[int, np.ndarray | None] = OrderedDict()

    def _cached_velo(fid: int) -> np.ndarray | None:
        if fid in velo_cache:
            velo_cache.move_to_end(fid)
            return velo_cache[fid]
        path = velo_dir / f"{fid:06d}.bin"
        pts = load_velodyne_bin(path) if path.is_file() else None
        velo_cache[fid] = pts
        while len(velo_cache) > max(1, max_velo_cache):
            velo_cache.popitem(last=False)
        return pts

    track_ids = sorted(tracks.keys())
    if max_tracks is not None:
        track_ids = track_ids[:max_tracks]

    static_count = 0
    dynamic_count = 0
    world_comp_tracks = 0
    pos_j_before: list[float] = []
    pos_j_after: list[float] = []
    yaw_j_before: list[float] = []
    yaw_j_after: list[float] = []
    size_std_before: list[float] = []
    sparse_checked = 0
    sparse_rescued = 0
    density_gains: list[float] = []
    sample_tracks: list[dict[str, Any]] = []

    z_cut_max = dataset_cfg.geometry.z_cut_max_m
    z_cut_ratio = dataset_cfg.geometry.z_cut_height_ratio

    for tid in track_ids:
        objs = _dedup_track_objects(tracks[tid])
        fids = [o.frame_id for o in objs]
        dims = np.array([[o.box3d.h, o.box3d.w, o.box3d.l] for o in objs], dtype=np.float64)

        can_compensate = t_cam_to_imu is not None and all(fid in oxts_poses for fid in fids)
        if can_compensate and t_cam_to_imu is not None:
            t_wcs = [_cam_to_world_pose(oxts_poses[fid], t_cam_to_imu) for fid in fids]
            pos_list = []
            yaw_list = []
            for o, t_wc in zip(objs, t_wcs, strict=True):
                pw, yw = _box_cam_to_world(
                    np.array([o.box3d.x, o.box3d.y, o.box3d.z], dtype=np.float64),
                    o.box3d.rotation_y,
                    t_wc,
                )
                pos_list.append(pw)
                yaw_list.append(yw)
            pos = np.vstack(pos_list)
            yaws = np.array(yaw_list, dtype=np.float64)
            coord_frame = "world_oxts_compensated"
            world_comp_tracks += 1
        else:
            t_wcs = []
            pos = np.array([[o.box3d.x, o.box3d.y, o.box3d.z] for o in objs], dtype=np.float64)
            yaws = np.array([o.box3d.rotation_y for o in objs], dtype=np.float64)
            coord_frame = "ego_relative_uncompensated"

        sm = rts_smooth_track_3d(fids, pos, yaws, dims)
        if sm["motion_state"] == "dynamic":
            dynamic_count += 1
        else:
            static_count += 1

        locked_h, locked_w, locked_l = (float(v) for v in sm["locked_hwl"])
        smoothed_boxes: list[Box3D] = []
        for idx, _o in enumerate(objs):
            if can_compensate and t_wcs:
                p_cam, ry_cam = _box_world_to_cam(
                    sm["positions"][idx], float(sm["yaws"][idx]), t_wcs[idx]
                )
            else:
                p_cam = sm["positions"][idx]
                ry_cam = float(sm["yaws"][idx])
            smoothed_boxes.append(
                Box3D(
                    h=locked_h,
                    w=locked_w,
                    l=locked_l,
                    x=float(p_cam[0]),
                    y=float(p_cam[1]),
                    z=float(p_cam[2]),
                    rotation_y=ry_cam,
                )
            )

        d = sm["diagnostics"]
        if len(objs) >= 3:
            pos_j_before.append(d["pos_jitter_before_m"])
            pos_j_after.append(d["pos_jitter_after_m"])
            yaw_j_before.append(d["yaw_jitter_before_rad"])
            yaw_j_after.append(d["yaw_jitter_after_rad"])
            size_std_before.append(d["size_std_before_m"])

        farthest_idx = int(np.argmax([o.box3d.range_m for o in objs]))
        sweep = aggregate_track_local_multisweep(
            objs,
            farthest_idx,
            calib,
            _cached_velo,
            window_radius=window_radius,
            smoothed_boxes=smoothed_boxes,
            z_cut_max_m=z_cut_max,
            z_cut_height_ratio=z_cut_ratio,
        )
        if sweep["single_sweep_pts"] > 0:
            density_gains.append(sweep["density_gain_ratio"])
        if sweep["single_sweep_pts"] < 15:
            sparse_checked += 1
            if sweep["multi_sweep_pts"] >= 15:
                sparse_rescued += 1

        if len(sample_tracks) < 12:
            sample_tracks.append(
                {
                    "track_id": tid,
                    "class": objs[0].canonical_class,
                    "length_frames": len(objs),
                    "coordinate_frame": coord_frame,
                    "motion_state": sm["motion_state"],
                    "median_speed_mps": sm["median_speed_mps"],
                    "farthest_range_m": round(objs[farthest_idx].box3d.range_m, 2),
                    "single_sweep_pts": sweep["single_sweep_pts"],
                    "multi_sweep_pts": sweep["multi_sweep_pts"],
                    "density_gain_ratio": sweep["density_gain_ratio"],
                    "pos_jitter_before_m": d["pos_jitter_before_m"],
                    "pos_jitter_after_m": d["pos_jitter_after_m"],
                }
            )

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    rescue_rate = (
        round(sparse_rescued / sparse_checked * 100.0, 2) if sparse_checked > 0 else 0.0
    )
    overall_coord = (
        "world_oxts_compensated"
        if world_comp_tracks == len(track_ids) and track_ids
        else "mixed"
        if world_comp_tracks > 0
        else "ego_relative_uncompensated"
    )
    return {
        "seq_id": seq_id,
        "window_radius": window_radius,
        "coordinate_frame": overall_coord,
        "tracks_processed": len(track_ids),
        "world_compensated_tracks": world_comp_tracks,
        "static_tracks": static_count,
        "dynamic_tracks": dynamic_count,
        "smoothing_summary": {
            "mean_pos_jitter_before_m": _mean(pos_j_before),
            "mean_pos_jitter_after_m": _mean(pos_j_after),
            "mean_yaw_jitter_before_rad": _mean(yaw_j_before),
            "mean_yaw_jitter_after_rad": _mean(yaw_j_after),
            "mean_size_std_before_m": _mean(size_std_before),
            "mean_size_std_after_m": 0.0,
        },
        "multisweep_rescue": {
            "sparse_tracks_lt15pts": sparse_checked,
            "rescued_to_ge15pts": sparse_rescued,
            "rescue_rate_pct": rescue_rate,
            "mean_density_gain_ratio": _mean(density_gains),
        },
        "sample_tracks": sample_tracks,
    }
