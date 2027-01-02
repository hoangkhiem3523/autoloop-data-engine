"""RaySym-4D: Visibility-Guided & Symmetry-De-smeared Offboard Occlusion Recovery.

Synthesizes four SOTA ideas into a zero-retraining offboard loop for frozen 3D detectors:
  1. Spherical active-beam LiDAR ray-carving (Tesla / Huawei GOD style) to distinguish
     true occlusion shadows from verified free-space ghosts.
  2. Dual-threshold bidirectional World-ENU (OxTS) linking (CTRL / DetZero style) recovering
     both Type-A occlusion gaps (tracks with >= 1 high-conf anchor) and Type-B persistent
     partial-occlusion tracks (never exceeding tau_high in any single frame).
  3. Object-canonical velocity de-smearing + ray-gated bilateral mirror symmetry completion
     (BtcDet style, strictly rejecting mirrored points landing in verified free space).
  4. Counterfactual re-querying of the EXACT SAME frozen 3D detector on the densified scene.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from autoloop.config import RaySym4DConfig
from autoloop.core.geometry import (
    _rotation_y_matrix,
    box3d_cam_to_velo,
    cam_rect_to_velo,
    compute_bev_iou,
    velo_to_cam_rect,
)
from autoloop.core.schemas import Box3D, Calibration, Detection3D
from autoloop.prelabel.ray_carving import (
    SphericalRangeMap,
    audit_box_visibility_velo,
    filter_points_against_free_space,
)
from autoloop.prelabel.refiner_4d import (
    box_cam_to_world,
    box_world_to_cam,
    compute_cam_to_imu,
    fix_heading_flips_180,
    rts_smooth_positions,
    wrap_angle,
)

_MAX_VELO_CACHE = 48
_MIN_POINTS_FOR_SYMMETRY = 4
_MIN_ADDED_PTS_TO_REQUERY = 6


def _voxel_dedup_4d(pts: np.ndarray, voxel_m: float = 0.08) -> np.ndarray:
    """Fast deterministic spatial deduplication keeping real LiDAR intensity intact."""
    if pts.shape[0] <= 1:
        return pts
    q = np.floor(pts[:, :3] / voxel_m).astype(np.int64)
    key_view = np.ascontiguousarray(q).view(
        np.dtype((np.void, q.dtype.itemsize * q.shape[1]))
    )
    _, keep_idx = np.unique(key_view, return_index=True)
    return np.ascontiguousarray(pts[np.sort(keep_idx)], dtype=np.float32)


def _extract_from_cam_cloud(
    pts_cam: np.ndarray,
    intens: np.ndarray,
    box: Box3D,
    *,
    z_cut_max_m: float = 0.14,
    z_cut_height_ratio: float = 0.14,
    pad_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical box-local (M, 4) and cam_rect (M, 4) points for one box."""
    if pts_cam.shape[0] == 0:
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, empty
    dx = pts_cam[:, 0] - box.x
    dz = pts_cam[:, 2] - box.z
    r_lim = 0.55 * math.hypot(box.l + 2.0 * pad_m, box.w + 2.0 * pad_m) + 0.1
    near_mask = (dx * dx + dz * dz) <= (r_lim * r_lim)
    if not np.any(near_mask):
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, empty
    cam_near = pts_cam[near_mask]
    int_near = intens[near_mask]
    shifted = cam_near - np.array([box.x, box.y, box.z], dtype=np.float64)
    local = (_rotation_y_matrix(box.rotation_y).T @ shifted.T).T
    z_cut = min(z_cut_max_m, z_cut_height_ratio * box.h)
    mask = (
        (np.abs(local[:, 0]) <= 0.5 * box.l + pad_m)
        & (local[:, 1] >= -box.h - pad_m)
        & (local[:, 1] <= -z_cut)
        & (np.abs(local[:, 2]) <= 0.5 * box.w + pad_m)
    )
    if not np.any(mask):
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, empty
    int_sel = int_near[mask]
    local_4 = np.column_stack([local[mask].astype(np.float32), int_sel])
    cam_4 = np.column_stack([cam_near[mask].astype(np.float32), int_sel])
    return local_4, cam_4


def _extract_object_local_points(
    pts_velo: np.ndarray,
    box: Box3D,
    calib: Calibration,
    *,
    z_cut_max_m: float = 0.14,
    z_cut_height_ratio: float = 0.14,
    pad_m: float = 0.05,
) -> np.ndarray:
    """Extract real (lx, ly, lz, intensity) points in canonical KITTI box-local coords."""
    if pts_velo is None or pts_velo.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    xyz = np.asarray(pts_velo, dtype=np.float64)[:, :3]
    intens = (
        np.asarray(pts_velo, dtype=np.float32)[:, 3]
        if pts_velo.shape[1] >= 4
        else np.zeros((xyz.shape[0],), dtype=np.float32)
    )
    pts_cam = velo_to_cam_rect(xyz, calib)
    local_4, _ = _extract_from_cam_cloud(
        pts_cam,
        intens,
        box,
        z_cut_max_m=z_cut_max_m,
        z_cut_height_ratio=z_cut_height_ratio,
        pad_m=pad_m,
    )
    return local_4


def _local_points_to_velo(
    local_pts: np.ndarray,
    target_box: Box3D,
    calib: Calibration,
) -> np.ndarray:
    """Place canonical box-local (lx, ly, lz, intensity) points into target_box Velodyne frame."""
    if local_pts.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)
    rot = _rotation_y_matrix(target_box.rotation_y)
    cam_xyz = (rot @ local_pts[:, :3].astype(np.float64).T).T + np.array(
        [target_box.x, target_box.y, target_box.z], dtype=np.float64
    )
    velo_xyz = cam_rect_to_velo(cam_xyz, calib).astype(np.float32)
    return np.column_stack([velo_xyz, local_pts[:, 3].astype(np.float32)])


def link_dual_threshold_tracks(
    dets_by_frame: dict[int, list[Detection3D]],
    t_world_cam: dict[int, np.ndarray],
    range_maps: dict[int, SphericalRangeMap],
    calib: Calibration,
    cfg: RaySym4DConfig,
    *,
    use_ray_filter: bool = True,
    include_sub_threshold: bool = True,
    dt_sec: float = 0.1,
) -> list[dict[str, Any]]:
    """Link high-conf and (optionally) ray-verified sub-threshold detections in World ENU."""
    all_fids = sorted(dets_by_frame.keys())
    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []

    for fid in all_fids:
        still_active: list[dict[str, Any]] = []
        for tr in active:
            if fid - tr["last_fid"] > cfg.max_gap_frames:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        t_wc = t_world_cam.get(fid)
        rmap = range_maps.get(fid)
        obs_cands: list[dict[str, Any]] = []
        for det in dets_by_frame.get(fid, []):
            if det.score < cfg.tau_low:
                continue
            is_high = det.score >= cfg.tau_high
            if not is_high and not include_sub_threshold:
                continue
            vis: dict[str, Any] | None = None
            if not is_high and use_ray_filter and rmap is not None:
                cv, yv, lwh = box3d_cam_to_velo(det.box3d, calib)
                vis = audit_box_visibility_velo(
                    rmap,
                    cv,
                    yv,
                    lwh,
                    margin_m=cfg.ray_margin_m,
                    free_space_ghost_thr=cfg.tau_free_space,
                )
                if vis["is_free_space_ghost"]:
                    continue

            if t_wc is not None:
                pw, yw = box_cam_to_world(
                    np.array([det.box3d.x, det.box3d.y, det.box3d.z], dtype=np.float64),
                    det.box3d.rotation_y,
                    t_wc,
                )
                has_w = True
            else:
                pw = np.array([det.box3d.x, det.box3d.y, det.box3d.z], dtype=np.float64)
                yw = det.box3d.rotation_y
                has_w = False

            obs_cands.append(
                {
                    "frame_id": fid,
                    "det": det,
                    "is_high": is_high,
                    "world_pos": pw,
                    "world_yaw": yw,
                    "has_world": has_w,
                    "vis": vis,
                }
            )

        pairs: list[tuple[float, int, int]] = []
        for t_idx, tr in enumerate(active):
            dt_f = max(1, fid - tr["last_fid"])
            dt_t = dt_f * dt_sec
            pred_p = tr["last_pos"] + tr["vel"] * dt_t
            cls_dist = (
                cfg.assoc_max_dist_m
                if tr["canonical_class"] == "car"
                else 0.65 * cfg.assoc_max_dist_m
            )
            max_d = cls_dist + 0.12 * (dt_f - 1)
            for c_idx, oc in enumerate(obs_cands):
                if oc["det"].canonical_class != tr["canonical_class"]:
                    continue
                if oc["has_world"]:
                    d_ext = math.hypot(
                        float(oc["world_pos"][0] - pred_p[0]),
                        float(oc["world_pos"][1] - pred_p[1]),
                    )
                    d_stat = math.hypot(
                        float(oc["world_pos"][0] - tr["last_pos"][0]),
                        float(oc["world_pos"][1] - tr["last_pos"][1]),
                    )
                else:
                    d_ext = math.hypot(
                        float(oc["world_pos"][0] - pred_p[0]),
                        float(oc["world_pos"][2] - pred_p[2]),
                    )
                    d_stat = math.hypot(
                        float(oc["world_pos"][0] - tr["last_pos"][0]),
                        float(oc["world_pos"][2] - tr["last_pos"][2]),
                    )
                dist = min(d_ext, d_stat)
                if dist <= max_d:
                    bonus = 0.0 if oc["is_high"] else 0.15
                    pairs.append((dist + bonus, t_idx, c_idx))
        pairs.sort(key=lambda x: x[0])

        m_t: set[int] = set()
        m_c: set[int] = set()
        for _, t_idx, c_idx in pairs:
            if t_idx in m_t or c_idx in m_c:
                continue
            m_t.add(t_idx)
            m_c.add(c_idx)
            tr = active[t_idx]
            oc = obs_cands[c_idx]
            dt_t = max(1, fid - tr["last_fid"]) * dt_sec
            inst_v = (oc["world_pos"] - tr["last_pos"]) / dt_t
            spd = float(np.linalg.norm(inst_v))
            if spd > 28.0:
                inst_v = inst_v * (28.0 / spd)
            tr["vel"] = 0.5 * tr["vel"] + 0.5 * inst_v if len(tr["obs"]) >= 2 else inst_v
            tr["last_fid"] = fid
            tr["last_pos"] = oc["world_pos"]
            tr["obs"].append(oc)

        for c_idx, oc in enumerate(obs_cands):
            if c_idx not in m_c:
                active.append(
                    {
                        "canonical_class": oc["det"].canonical_class,
                        "last_fid": fid,
                        "last_pos": oc["world_pos"],
                        "vel": np.zeros(3, dtype=np.float64),
                        "obs": [oc],
                    }
                )

    finished.extend(active)

    tracks_out: list[dict[str, Any]] = []
    tid = 0
    for tr in finished:
        obs = sorted(tr["obs"], key=lambda o: o["frame_id"])
        n_high = sum(1 for o in obs if o["is_high"])
        if n_high == 0:
            if not include_sub_threshold or len(obs) < cfg.min_type_b_frames:
                continue
            track_type = "type_b"
        else:
            track_type = "type_a"

        fids = np.array([o["frame_id"] for o in obs], dtype=np.int64)
        can_world = all(o["has_world"] for o in obs)
        pos_in = np.vstack([o["world_pos"] for o in obs])
        yaw_in = np.array([o["world_yaw"] for o in obs], dtype=np.float64)

        dims = np.array(
            [[o["det"].box3d.h, o["det"].box3d.w, o["det"].box3d.l] for o in obs],
            dtype=np.float64,
        )
        high_dims = np.array(
            [
                [o["det"].box3d.h, o["det"].box3d.w, o["det"].box3d.l]
                for o in obs
                if o["is_high"]
            ],
            dtype=np.float64,
        )
        locked_hwl = np.median(high_dims if high_dims.shape[0] > 0 else dims, axis=0)
        lh, lw, ll = float(locked_hwl[0]), float(locked_hwl[1]), float(locked_hwl[2])

        sm_pos, sm_vel = rts_smooth_positions(fids, pos_in, dt_sec=dt_sec)
        sm_yaws, _, _, med_spd = fix_heading_flips_180(yaw_in, sm_vel, is_world_frame=can_world)

        boxes_by_fid: dict[int, Box3D] = {}
        score_by_fid: dict[int, float] = {}
        is_high_by_fid: dict[int, bool] = {}
        for i, o in enumerate(obs):
            fid = int(o["frame_id"])
            if can_world:
                p_cam, ry_cam = box_world_to_cam(sm_pos[i], float(sm_yaws[i]), t_world_cam[fid])
            else:
                p_cam, ry_cam = sm_pos[i], float(sm_yaws[i])
            boxes_by_fid[fid] = Box3D(
                h=lh, w=lw, l=ll, x=float(p_cam[0]), y=float(p_cam[1]), z=float(p_cam[2]),
                rotation_y=ry_cam,
            )
            score_by_fid[fid] = float(o["det"].score)
            is_high_by_fid[fid] = bool(o["is_high"])

        gap_fids: set[int] = set()
        for i in range(len(obs) - 1):
            f0, f1 = int(fids[i]), int(fids[i + 1])
            missing = f1 - f0 - 1
            if missing < 1 or missing > cfg.max_gap_frames:
                continue
            span_sec = float(f1 - f0) * dt_sec
            dyaw = float(wrap_angle(sm_yaws[i + 1] - sm_yaws[i]))
            for mf in range(f0 + 1, f1):
                if can_world and mf not in t_world_cam:
                    continue
                u = float(mf - f0) / float(f1 - f0)
                u2, u3 = u * u, u * u * u
                p_m = (
                    (2 * u3 - 3 * u2 + 1) * sm_pos[i]
                    + (u3 - 2 * u2 + u) * (span_sec * sm_vel[i])
                    + (-2 * u3 + 3 * u2) * sm_pos[i + 1]
                    + (u3 - u2) * (span_sec * sm_vel[i + 1])
                )
                y_m = float(wrap_angle(sm_yaws[i] + u * dyaw))
                if can_world:
                    p_cam, ry_cam = box_world_to_cam(p_m, y_m, t_world_cam[mf])
                else:
                    p_cam, ry_cam = p_m, y_m
                if float(p_cam[2]) <= 0.5:
                    continue
                boxes_by_fid[mf] = Box3D(
                    h=lh, w=lw, l=ll, x=float(p_cam[0]), y=float(p_cam[1]), z=float(p_cam[2]),
                    rotation_y=ry_cam,
                )
                score_by_fid[mf] = 0.0
                is_high_by_fid[mf] = False
                gap_fids.add(mf)

        tracks_out.append(
            {
                "track_id": tid,
                "canonical_class": tr["canonical_class"],
                "track_type": track_type,
                "boxes_by_fid": boxes_by_fid,
                "score_by_fid": score_by_fid,
                "is_high_by_fid": is_high_by_fid,
                "gap_fids": gap_fids,
                "locked_hwl": (lh, lw, ll),
                "median_speed_mps": float(med_spd),
            }
        )
        tid += 1

    return tracks_out


def _build_canonical_candidate_points(
    track: dict[str, Any],
    target_fid: int,
    get_velo: Callable[[int], np.ndarray | None],
    calib: Calibration,
    range_map: SphericalRangeMap,
    cfg: RaySym4DConfig,
    *,
    t_world_cam: dict[int, np.ndarray],
    mode: Literal["canonical_sym", "canonical_nosym", "ego_only"],
) -> np.ndarray:
    """Gather multi-sweep object points for target_fid using pre-extracted caches when present."""
    target_box: Box3D = track["boxes_by_fid"][target_fid]
    w_rad = cfg.sweep_window_radius
    neighbor_fids = [
        f
        for f in range(target_fid - w_rad, target_fid + w_rad + 1)
        if f != target_fid and f in track["boxes_by_fid"]
    ]
    if not neighbor_fids:
        return np.empty((0, 4), dtype=np.float32)

    local_cache: dict[int, np.ndarray] | None = track.get("local_pts_by_fid")
    cam_cache: dict[int, np.ndarray] | None = track.get("cam_pts_by_fid")

    if mode == "ego_only":
        if target_fid not in t_world_cam:
            return np.empty((0, 4), dtype=np.float32)
        t_cw_target = np.linalg.inv(t_world_cam[target_fid])
        chunks_v: list[np.ndarray] = []
        for nf in neighbor_fids:
            if nf not in t_world_cam:
                continue
            if cam_cache is not None:
                c_pts = cam_cache.get(nf)
                if c_pts is None or c_pts.shape[0] == 0:
                    continue
                cam_n = c_pts[:, :3].astype(np.float64)
                sel_i = c_pts[:, 3]
            else:
                pts_n = get_velo(nf)
                if pts_n is None or pts_n.size == 0:
                    continue
                loc_n = _extract_object_local_points(pts_n, track["boxes_by_fid"][nf], calib)
                if loc_n.shape[0] == 0:
                    continue
                rot_n = _rotation_y_matrix(track["boxes_by_fid"][nf].rotation_y)
                bn = track["boxes_by_fid"][nf]
                cam_n = (rot_n @ loc_n[:, :3].astype(np.float64).T).T + np.array(
                    [bn.x, bn.y, bn.z], dtype=np.float64
                )
                sel_i = loc_n[:, 3]
            hom = np.hstack([cam_n, np.ones((cam_n.shape[0], 1), dtype=np.float64)])
            world_n = (t_world_cam[nf] @ hom.T).T
            cam_t = (t_cw_target @ world_n.T).T[:, :3]
            velo_t = cam_rect_to_velo(cam_t, calib).astype(np.float32)
            chunks_v.append(np.column_stack([velo_t, sel_i.astype(np.float32)]))
        if not chunks_v:
            return np.empty((0, 4), dtype=np.float32)
        merged = _voxel_dedup_4d(np.vstack(chunks_v), voxel_m=cfg.voxel_dedup_m)
        if merged.shape[0] > cfg.max_added_pts_per_obj:
            idx = np.linspace(0, merged.shape[0] - 1, cfg.max_added_pts_per_obj, dtype=int)
            merged = merged[idx]
        return merged

    # Canonical velocity de-smeared mode: neighbor points for base_velo (avoid duplicating frame t)
    neighbor_chunks: list[np.ndarray] = []
    for nf in neighbor_fids:
        if local_cache is not None:
            loc_n = local_cache.get(nf)
        else:
            pts_n = get_velo(nf)
            loc_n = (
                _extract_object_local_points(pts_n, track["boxes_by_fid"][nf], calib)
                if pts_n is not None and pts_n.size > 0
                else None
            )
        if loc_n is not None and loc_n.shape[0] > 0:
            neighbor_chunks.append(loc_n)

    if local_cache is not None:
        cur_local = local_cache.get(target_fid, np.empty((0, 4), dtype=np.float32))
    else:
        cur_pts = get_velo(target_fid)
        cur_local = (
            _extract_object_local_points(cur_pts, target_box, calib)
            if cur_pts is not None and cur_pts.size > 0
            else np.empty((0, 4), dtype=np.float32)
        )

    if not neighbor_chunks and cur_local.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    base_local = (
        _voxel_dedup_4d(np.vstack(neighbor_chunks), voxel_m=cfg.voxel_dedup_m)
        if neighbor_chunks
        else np.empty((0, 4), dtype=np.float32)
    )
    if mode == "canonical_sym":
        sym_src_parts = list(neighbor_chunks)
        if cur_local.shape[0] > 0:
            sym_src_parts.append(cur_local)
        sym_src = _voxel_dedup_4d(np.vstack(sym_src_parts), voxel_m=cfg.voxel_dedup_m)
        base_velo = _local_points_to_velo(base_local, target_box, calib)
        # Gate bilateral mirroring to cars with well-constrained heading and strong lateral
        # occlusion asymmetry so bushes/pedestrians are never hallucinated into symmetric cars.
        heading_ok = (track.get("track_type") == "type_a") or (
            float(track.get("median_speed_mps", 0.0)) >= 1.5
        )
        side_pts = sym_src[np.abs(sym_src[:, 2]) > 0.15]
        asymmetric_ok = False
        if side_pts.shape[0] >= _MIN_POINTS_FOR_SYMMETRY:
            frac_pos = float(np.mean(side_pts[:, 2] > 0.0))
            asymmetric_ok = max(frac_pos, 1.0 - frac_pos) >= 0.75
        if (
            track.get("canonical_class") == "car"
            and heading_ok
            and asymmetric_ok
            and sym_src.shape[0] >= _MIN_POINTS_FOR_SYMMETRY
        ):
            mirrored = sym_src.copy()
            mirrored[:, 2] = -mirrored[:, 2]
            mirrored_velo = _local_points_to_velo(mirrored, target_box, calib)
            mirrored_safe = filter_points_against_free_space(
                range_map, mirrored_velo, margin_m=max(0.25, cfg.ray_margin_m - 0.05)
            )
            combined = (
                np.vstack([base_velo, mirrored_safe])
                if (base_velo.shape[0] > 0 and mirrored_safe.shape[0] > 0)
                else (mirrored_safe if mirrored_safe.shape[0] > 0 else base_velo)
            )
        else:
            combined = base_velo
    else:
        combined = _local_points_to_velo(base_local, target_box, calib)

    if combined.shape[0] == 0:
        return combined
    combined = _voxel_dedup_4d(combined, voxel_m=cfg.voxel_dedup_m)
    if combined.shape[0] > cfg.max_added_pts_per_obj:
        idx = np.linspace(0, combined.shape[0] - 1, cfg.max_added_pts_per_obj, dtype=int)
        combined = combined[idx]
    return combined


def run_raysym4d_on_sequence(
    seq_id: str,
    raw_dets_by_frame: dict[int, list[Detection3D]],
    frame_ids: list[int],
    calib: Calibration,
    oxts_poses: dict[int, np.ndarray],
    velodyne_loader: Callable[[int], np.ndarray | None],
    detector: Any | None,
    cfg: RaySym4DConfig,
    *,
    image_size: tuple[int, int] = (1242, 375),
    mode: Literal[
        "raw_high",
        "raw_low",
        "ctrl_rts",
        "ego_only_requery",
        "raysym_nosym",
        "raysym_full",
    ] = "raysym_full",
) -> tuple[dict[int, list[Detection3D]], dict[str, Any]]:
    """Run one exact ablation rung on real frozen-detector outputs for a single sequence."""
    sorted_fids = sorted(frame_ids)
    if mode == "raw_high":
        out = {
            f: [d for d in raw_dets_by_frame.get(f, []) if d.score >= cfg.tau_high]
            for f in sorted_fids
        }
        return out, {"seq_id": seq_id, "mode": mode, "rescued_type_a": 0, "rescued_type_b": 0}

    if mode == "raw_low":
        out = {
            f: [d for d in raw_dets_by_frame.get(f, []) if d.score >= cfg.tau_low]
            for f in sorted_fids
        }
        return out, {"seq_id": seq_id, "mode": mode, "rescued_type_a": 0, "rescued_type_b": 0}

    velo_cache: OrderedDict[int, np.ndarray | None] = OrderedDict()

    def _get_velo(fid: int) -> np.ndarray | None:
        if fid in velo_cache:
            velo_cache.move_to_end(fid)
            return velo_cache[fid]
        pts = velodyne_loader(fid)
        velo_cache[fid] = pts
        if len(velo_cache) > _MAX_VELO_CACHE:
            velo_cache.popitem(last=False)
        return pts

    t_cam_imu = compute_cam_to_imu(calib)
    t_world_cam: dict[int, np.ndarray] = {}
    if oxts_poses and t_cam_imu is not None:
        for fid, t_wi in oxts_poses.items():
            t_world_cam[fid] = t_wi @ t_cam_imu

    use_ray = mode in ("raysym_nosym", "raysym_full")
    range_maps: dict[int, SphericalRangeMap] = {}
    if use_ray:
        for fid in sorted_fids:
            pts = _get_velo(fid)
            if pts is not None and pts.size > 0:
                range_maps[fid] = SphericalRangeMap.from_velodyne(
                    pts, az_res_deg=cfg.ray_az_res_deg, el_res_deg=cfg.ray_el_res_deg
                )

    include_sub = mode in ("ego_only_requery", "raysym_nosym", "raysym_full")
    tracks = link_dual_threshold_tracks(
        raw_dets_by_frame,
        t_world_cam,
        range_maps,
        calib,
        cfg,
        use_ray_filter=use_ray,
        include_sub_threshold=include_sub,
    )

    output_by_fid: dict[int, list[Detection3D]] = {
        f: [d for d in raw_dets_by_frame.get(f, []) if d.score >= cfg.tau_high]
        for f in sorted_fids
    }

    if mode == "ctrl_rts":
        rescued_a = 0
        for tr in tracks:
            if tr["track_type"] != "type_a":
                continue
            for mf in sorted(tr["gap_fids"]):
                if mf not in output_by_fid:
                    continue
                b3 = tr["boxes_by_fid"][mf]
                if any(
                    d.canonical_class == tr["canonical_class"]
                    and compute_bev_iou(d.box3d, b3) >= 0.30
                    for d in output_by_fid[mf]
                ):
                    continue
                output_by_fid[mf].append(
                    Detection3D(
                        canonical_class=tr["canonical_class"],
                        score=round(max(cfg.tau_high, 0.42), 5),
                        box3d=b3,
                        track_id=tr["track_id"],
                    )
                )
                rescued_a += 1
        return output_by_fid, {
            "seq_id": seq_id,
            "mode": mode,
            "rescued_type_a": rescued_a,
            "rescued_type_b": 0,
        }

    # Index active tracks per frame and pre-extract per-(track, fid) points ONCE per frame!
    tracks_at_fid: dict[int, list[tuple[dict[str, Any], Box3D]]] = {}
    for tr in tracks:
        tr["local_pts_by_fid"] = {}
        tr["cam_pts_by_fid"] = {}
        for fid, b3 in tr["boxes_by_fid"].items():
            tracks_at_fid.setdefault(fid, []).append((tr, b3))

    for fid in sorted(tracks_at_fid.keys()):
        pts_raw = _get_velo(fid)
        if pts_raw is None or pts_raw.size == 0:
            continue
        xyz = np.asarray(pts_raw, dtype=np.float64)[:, :3]
        intens = (
            np.asarray(pts_raw, dtype=np.float32)[:, 3]
            if pts_raw.shape[1] >= 4
            else np.zeros((xyz.shape[0],), dtype=np.float32)
        )
        # Single Velodyne -> cam_rect transform per frame for ALL tracks
        pts_cam = velo_to_cam_rect(xyz, calib)
        in_fov = (pts_cam[:, 2] >= 0.3) & (pts_cam[:, 2] <= 75.0)
        pts_cam = pts_cam[in_fov]
        intens = intens[in_fov]
        for tr, b3 in tracks_at_fid[fid]:
            loc4, cam4 = _extract_from_cam_cloud(pts_cam, intens, b3)
            if loc4.shape[0] > 0:
                tr["local_pts_by_fid"][fid] = loc4
                tr["cam_pts_by_fid"][fid] = cam4

    warp_mode: Literal["canonical_sym", "canonical_nosym", "ego_only"] = (
        "ego_only"
        if mode == "ego_only_requery"
        else ("canonical_nosym" if mode == "raysym_nosym" else "canonical_sym")
    )
    cands_by_fid: dict[int, list[dict[str, Any]]] = {}
    free_space_rejected = 0
    for tr in tracks:
        for fid, b3 in tr["boxes_by_fid"].items():
            if fid not in output_by_fid or tr["is_high_by_fid"].get(fid, False):
                continue
            if any(
                d.canonical_class == tr["canonical_class"]
                and compute_bev_iou(d.box3d, b3) >= 0.30
                for d in output_by_fid[fid]
            ):
                continue
            if use_ray and fid in range_maps:
                cv, yv, lwh = box3d_cam_to_velo(b3, calib)
                vis = audit_box_visibility_velo(
                    range_maps[fid],
                    cv,
                    yv,
                    lwh,
                    margin_m=cfg.ray_margin_m,
                    free_space_ghost_thr=cfg.tau_free_space,
                )
                if vis["is_free_space_ghost"]:
                    free_space_rejected += 1
                    continue
                # Only densify genuinely occluded candidates (or internal Type-A gaps)
                if (
                    vis["shadow_ratio"] < cfg.tau_shadow
                    and fid not in tr["gap_fids"]
                ):
                    continue
            cands_by_fid.setdefault(fid, []).append(
                {
                    "track": tr,
                    "box3d": b3,
                    "score_before": tr["score_by_fid"].get(fid, 0.0),
                }
            )

    rescued_a = 0
    rescued_b = 0
    requeried_frames = 0
    total_candidates = 0

    if detector is not None and cands_by_fid:
        # Build all candidate point injections first, skipping frames with < min added pts
        req_items: list[tuple[int, np.ndarray, list[tuple[dict[str, Any], int]]]] = []
        for fid in sorted(cands_by_fid.keys()):
            base_pc = _get_velo(fid)
            if base_pc is None or base_pc.size == 0:
                continue
            rmap = range_maps.get(fid)
            if rmap is None:
                rmap = SphericalRangeMap.from_velodyne(
                    base_pc, az_res_deg=cfg.ray_az_res_deg, el_res_deg=cfg.ray_el_res_deg
                )
            added_parts: list[np.ndarray] = []
            cand_info: list[tuple[dict[str, Any], int]] = []
            for c in cands_by_fid[fid]:
                pts_add = _build_canonical_candidate_points(
                    c["track"],
                    fid,
                    _get_velo,
                    calib,
                    rmap,
                    cfg,
                    t_world_cam=t_world_cam,
                    mode=warp_mode,
                )
                n_add = int(pts_add.shape[0])
                total_candidates += 1
                if n_add >= _MIN_ADDED_PTS_TO_REQUERY:
                    added_parts.append(pts_add)
                    cand_info.append((c, n_add))
            if not added_parts:
                continue
            aug_pc = np.vstack([base_pc] + added_parts)
            req_items.append((fid, aug_pc, cand_info))

        # Batched GPU inference (bs=2 stays < 700 MB reserved on 4 GB laptop GPUs)
        bs = 2
        for i in range(0, len(req_items), bs):
            chunk = req_items[i : i + bs]
            aug_clouds = [it[1] for it in chunk]
            requeried_frames += len(chunk)
            batch_preds = detector.predict_batch(
                aug_clouds,
                [calib] * len(chunk),
                [image_size] * len(chunk),
                score_thr=min(cfg.tau_requery, 0.15),
                fov_filter=True,
            )
            for (fid, _, cand_info), re_dets in zip(chunk, batch_preds, strict=True):
                for c, _n_added in cand_info:
                    tr = c["track"]
                    cand_b3: Box3D = c["box3d"]
                    best_det: Detection3D | None = None
                    best_iou = 0.0
                    for rd in re_dets:
                        if rd.canonical_class != tr["canonical_class"]:
                            continue
                        ov = compute_bev_iou(rd.box3d, cand_b3)
                        if ov >= cfg.requery_match_bev_iou and ov > best_iou:
                            best_iou = ov
                            best_det = rd
                    score_before = float(c["score_before"])
                    if (
                        best_det is None
                        or best_det.score < cfg.tau_requery
                        or best_det.score < score_before + cfg.min_score_gain
                    ):
                        continue
                    # For well-aligned Type-A gaps, preserve RTS-locked (h, w, l, y, yaw)
                    # to avoid vertical/size drift in 3D IoU@0.70.
                    if tr["track_type"] == "type_a" and best_iou >= 0.45:
                        out_box = Box3D(
                            h=cand_b3.h,
                            w=cand_b3.w,
                            l=cand_b3.l,
                            x=0.5 * (best_det.box3d.x + cand_b3.x),
                            y=cand_b3.y,
                            z=0.5 * (best_det.box3d.z + cand_b3.z),
                            rotation_y=cand_b3.rotation_y,
                        )
                    else:
                        out_box = best_det.box3d
                    if any(
                        d.canonical_class == tr["canonical_class"]
                        and compute_bev_iou(d.box3d, out_box) >= 0.30
                        for d in output_by_fid[fid]
                    ):
                        continue
                    # Rank-preserving calibration: rescued detections stay strictly below
                    # tau_high so top-of-curve high-confidence PR ordering is never corrupted.
                    cal_score = round(
                        min(cfg.tau_high - 1e-4, 0.5 * cfg.tau_high + 0.5 * best_det.score),
                        5,
                    )
                    output_by_fid[fid].append(
                        Detection3D(
                            canonical_class=best_det.canonical_class,
                            score=cal_score,
                            box3d=out_box,
                            track_id=tr["track_id"],
                        )
                    )
                    if tr["track_type"] == "type_a":
                        rescued_a += 1
                    else:
                        rescued_b += 1

    return output_by_fid, {
        "seq_id": seq_id,
        "mode": mode,
        "requeried_frames": requeried_frames,
        "total_candidates": total_candidates,
        "free_space_rejected": free_space_rejected,
        "rescued_type_a": rescued_a,
        "rescued_type_b": rescued_b,
    }
