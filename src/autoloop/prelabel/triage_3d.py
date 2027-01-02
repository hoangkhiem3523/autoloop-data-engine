"""Track-centric Auto-QC Triage and 4D Multi-Frame Missing-ID Cluster Detector for CVAT 3D."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from autoloop.config import GeometryConfig, MissingIdConfig, TrackTriageConfig
from autoloop.core.geometry import (
    box3d_cam_to_velo,
    box3d_velo_to_cam,
    compute_bev_iou,
    identity_velo_calib,
    velo_to_cam_rect,
)
from autoloop.core.schemas import (
    Box3D,
    Calibration,
    MissingIdCandidate,
    TrackObject,
    TrackTriageItem,
)
from autoloop.prelabel.refiner_4d import is_dimension_outlier, wrap_angle

_DRAFT_TRACK_ID_START = 900001


def _rotation_y_T(ry: float) -> np.ndarray:
    c = float(math.cos(ry))
    s = float(math.sin(ry))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def triage_3d_tracks(
    seq_id: str,
    frames_objects: dict[int, list[TrackObject]],
    calib: Calibration | None = None,
    velodyne_loader: Callable[[int], np.ndarray | None] | None = None,
    triage_cfg: TrackTriageConfig | None = None,
    geom_cfg: GeometryConfig | None = None,
) -> tuple[list[TrackTriageItem], dict[str, Any]]:
    """Evaluate every 3D track_id across its timeline and separate AUTO_OK vs REVIEW_TRACK.

    Physics-consistent 3D LiDAR defect signals checked per track:
      1. Inter-object rotated BEV IoU collision (dense-traffic overlapping cuboids).
      2. Near/mid-range sparse or empty LiDAR support inside the 3D cuboid.
      3. Roof-height gap (catches oversized / dim-blowup and floating boxes where empty air
         sits between the highest LiDAR hit and the cuboid top face).
      4. Boundary halo spill ratio (catches center-drifted boxes where the real object's
         non-ground points sit immediately outside the cuboid shell).
      5. Physical class dimension outlier or frame-to-frame size jitter.
      6. Kinematic teleport jump or sudden yaw flip (> max_yaw_jump_rad).
      7. Ultra-short track fragments (<= 2 frames).
    """
    cfg = triage_cfg or TrackTriageConfig()
    eff_calib = calib or identity_velo_calib()
    z_cut_max = geom_cfg.z_cut_max_m if geom_cfg is not None else 0.15
    z_cut_ratio = geom_cfg.z_cut_height_ratio if geom_cfg is not None else 0.15

    by_track: dict[int, list[TrackObject]] = {}
    for fid in sorted(frames_objects.keys()):
        for obj in frames_objects[fid]:
            if obj.track_id >= 0:
                by_track.setdefault(obj.track_id, []).append(obj)

    if not by_track:
        return [], {
            "seq_id": seq_id,
            "total_tracks": 0,
            "auto_ok_tracks": 0,
            "review_tracks": 0,
            "auto_ok_pct": 0.0,
        }

    max_bev_overlap: dict[int, float] = {tid: 0.0 for tid in by_track}
    overlap_frames: dict[int, list[int]] = {tid: [] for tid in by_track}
    near_frames_total: dict[int, int] = {tid: 0 for tid in by_track}
    near_frames_sparse: dict[int, int] = {tid: 0 for tid in by_track}
    sparse_frames: dict[int, list[int]] = {tid: [] for tid in by_track}
    roof_gaps_by_track: dict[int, list[float]] = {tid: [] for tid in by_track}
    roof_bad_frames: dict[int, list[int]] = {tid: [] for tid in by_track}
    halo_spills_by_track: dict[int, list[float]] = {tid: [] for tid in by_track}
    halo_bad_frames: dict[int, list[int]] = {tid: [] for tid in by_track}
    pt_counts_by_track: dict[int, list[int]] = {tid: [] for tid in by_track}

    for fid in sorted(frames_objects.keys()):
        objs = [o for o in frames_objects[fid] if o.track_id >= 0]
        if not objs:
            continue

        # 1. Pairwise rotated BEV overlap check (stricter for rigid vehicles than crowds of peds)
        n_obj = len(objs)
        for i in range(n_obj):
            for j in range(i + 1, n_obj):
                if objs[i].track_id == objs[j].track_id:
                    continue
                iou = compute_bev_iou(objs[i].box3d, objs[j].box3d)
                ov_thr = (
                    cfg.max_bev_overlap_iou
                    if (
                        objs[i].canonical_class == "car"
                        or objs[j].canonical_class == "car"
                    )
                    else min(0.40, cfg.max_bev_overlap_iou + 0.12)
                )
                if iou > ov_thr:
                    for o in (objs[i], objs[j]):
                        if iou > max_bev_overlap[o.track_id]:
                            max_bev_overlap[o.track_id] = iou
                        overlap_frames[o.track_id].append(fid)

        # 2. Single-pass LiDAR support, roof-gap fit, and boundary halo spill check
        pts_velo = velodyne_loader(fid) if velodyne_loader is not None else None
        if pts_velo is not None and pts_velo.size > 0:
            pts_cam = velo_to_cam_rect(pts_velo, eff_calib)
            in_range = (pts_cam[:, 2] >= 0.5) & (pts_cam[:, 2] <= 75.0)
            pts_cam = pts_cam[in_range]
        else:
            pts_cam = None

        if pts_cam is not None:
            # First pass: mark which points belong inside ANY box in this frame
            # so a nearby car's points don't count as "halo spill" for its neighbor!
            owned_by_any = np.zeros((pts_cam.shape[0],), dtype=bool)
            per_obj_local: list[tuple[TrackObject, np.ndarray, np.ndarray, np.ndarray]] = []
            halo_m = cfg.halo_margin_m

            for obj in objs:
                b = obj.box3d
                if pts_cam.shape[0] == 0:
                    empty_idx = np.empty((0,), dtype=np.int64)
                    empty_loc = np.empty((0, 3), dtype=np.float64)
                    per_obj_local.append((obj, empty_idx, empty_loc, np.zeros((0,), dtype=bool)))
                    continue
                dx = pts_cam[:, 0] - b.x
                dz = pts_cam[:, 2] - b.z
                r_lim = 0.55 * math.hypot(b.l + 2.0 * halo_m, b.w + 2.0 * halo_m) + 0.1
                near_idx = np.where((dx * dx + dz * dz) <= (r_lim * r_lim))[0]
                if near_idx.size == 0:
                    empty_loc = np.empty((0, 3), dtype=np.float64)
                    per_obj_local.append((obj, near_idx, empty_loc, np.zeros((0,), dtype=bool)))
                    continue
                sub = pts_cam[near_idx] - np.array([b.x, b.y, b.z], dtype=np.float64)
                local = (_rotation_y_T(b.rotation_y) @ sub.T).T
                z_cut = (
                    min(z_cut_max, z_cut_ratio * b.h)
                    if (z_cut_max > 0.0 and z_cut_ratio > 0.0)
                    else 0.0
                )
                inside = (
                    (np.abs(local[:, 0]) <= b.l * 0.5)
                    & (local[:, 1] >= -b.h)
                    & (local[:, 1] <= -z_cut)
                    & (np.abs(local[:, 2]) <= b.w * 0.5)
                )
                if np.any(inside):
                    owned_by_any[near_idx[inside]] = True
                per_obj_local.append((obj, near_idx, local, inside))

            # Second pass: compute per-object inside pts, roof gap, and unowned halo spill
            for obj, near_idx, local, inside in per_obj_local:
                b = obj.box3d
                tid = obj.track_id
                local_in = local[inside]
                n_pts = int(local_in.shape[0])
                pt_counts_by_track[tid].append(n_pts)

                if b.range_m < cfg.near_range_m:
                    near_frames_total[tid] += 1
                    if n_pts < cfg.min_box_lidar_pts_near:
                        near_frames_sparse[tid] += 1
                        sparse_frames[tid].append(fid)

                # Roof-gap check on dense near/mid-range boxes (catches dim_blowup & floating)
                if n_pts >= 12 and b.range_m < cfg.near_range_m:
                    # +Y is downward: roof is at -b.h, ground at 0.0
                    top_height_m = float(-np.percentile(local_in[:, 1], 2.0))
                    roof_gap_m = max(0.0, b.h - top_height_m)
                    roof_gaps_by_track[tid].append(roof_gap_m)
                    if roof_gap_m > cfg.max_roof_gap_m:
                        roof_bad_frames[tid].append(fid)

                # Unowned halo spill check (catches center-drifted boxes shifted off the cloud)
                if near_idx.size > 0 and b.range_m < cfg.near_range_m:
                    z_cut_halo = max(0.28, z_cut_max)
                    in_halo_geom = (
                        (~inside)
                        & (np.abs(local[:, 0]) <= b.l * 0.5 + halo_m)
                        & (np.abs(local[:, 2]) <= b.w * 0.5 + halo_m)
                        & (local[:, 1] >= -(b.h + 0.20))
                        & (local[:, 1] <= -z_cut_halo)
                    )
                    unowned_halo = in_halo_geom & (~owned_by_any[near_idx])
                    n_halo = int(np.count_nonzero(unowned_halo))
                    if (n_pts + n_halo) >= 12:
                        spill = n_halo / float(n_pts + n_halo)
                        halo_spills_by_track[tid].append(spill)
                        if spill > cfg.max_halo_spill_ratio:
                            halo_bad_frames[tid].append(fid)

    items: list[TrackTriageItem] = []
    for tid in sorted(by_track.keys()):
        objs = sorted(by_track[tid], key=lambda o: o.frame_id)
        cls_name = objs[0].canonical_class
        fids = [o.frame_id for o in objs]
        reasons: list[str] = []
        worst_set: set[int] = set()

        # 1. BEV overlap risk
        ov = max_bev_overlap[tid]
        overlap_risk = 0.0
        if ov > 0.0:
            overlap_risk = min(1.0, ov / 0.45)
            reasons.append(f"bev_overlap(max_iou={ov:.2f})")
            worst_set.update(overlap_frames[tid][:5])

        # 2. Near-range sparse LiDAR risk
        near_empty_risk = 0.0
        if near_frames_total[tid] > 0 and near_frames_sparse[tid] > 0:
            near_empty_risk = near_frames_sparse[tid] / near_frames_total[tid]
            if near_empty_risk >= 0.20 or near_frames_sparse[tid] >= 2:
                reasons.append(
                    f"near_sparse_lidar({near_frames_sparse[tid]}/{near_frames_total[tid]}fr)"
                )
                worst_set.update(sparse_frames[tid][:5])

        # 3. Roof-height gap risk (oversized / dim-blowup / floating boxes)
        med_roof_gap = (
            float(np.median(roof_gaps_by_track[tid])) if roof_gaps_by_track[tid] else 0.0
        )
        roof_gap_risk = 0.0
        if roof_gaps_by_track[tid] and med_roof_gap > cfg.max_roof_gap_m:
            roof_gap_risk = min(
                1.0, (med_roof_gap - cfg.max_roof_gap_m) / max(0.25, cfg.max_roof_gap_m)
            )
            reasons.append(f"roof_gap_oversized(med={med_roof_gap:.2f}m)")
            worst_set.update(roof_bad_frames[tid][:5])

        # 4. Halo spill risk (shifted/drifted box missing real cloud outside boundary)
        med_halo_spill = (
            float(np.median(halo_spills_by_track[tid])) if halo_spills_by_track[tid] else 0.0
        )
        halo_spill_risk = 0.0
        if halo_spills_by_track[tid] and med_halo_spill > cfg.max_halo_spill_ratio:
            halo_spill_risk = min(
                1.0,
                (med_halo_spill - cfg.max_halo_spill_ratio)
                / max(0.15, 1.0 - cfg.max_halo_spill_ratio),
            )
            reasons.append(f"halo_point_spill(med={med_halo_spill:.2f})")
            worst_set.update(halo_bad_frames[tid][:5])

        # 5. Physical dimension outlier & size jitter
        dim_outliers = [o.frame_id for o in objs if is_dimension_outlier(cls_name, o.box3d)]
        dims = np.array([[o.box3d.h, o.box3d.w, o.box3d.l] for o in objs], dtype=np.float64)
        size_std = float(np.mean(np.std(dims, axis=0))) if len(objs) >= 2 else 0.0
        dim_risk = 0.0
        if dim_outliers:
            dim_risk = 1.0
            reasons.append(f"dimension_outlier({len(dim_outliers)}fr)")
            worst_set.update(dim_outliers[:5])
        elif size_std > 0.22:
            dim_risk = min(1.0, size_std / 0.45)
            reasons.append(f"size_jitter(std={size_std:.2f}m)")

        # 6. Kinematic teleport & yaw flip jump
        max_jump_m = 0.0
        max_yaw_jump = 0.0
        jump_frames: list[int] = []
        yaw_frames: list[int] = []
        for idx in range(1, len(objs)):
            dt = objs[idx].frame_id - objs[idx - 1].frame_id
            if dt <= 0 or dt > 3:
                continue
            b0, b1 = objs[idx - 1].box3d, objs[idx].box3d
            dist = math.sqrt((b1.x - b0.x) ** 2 + (b1.y - b0.y) ** 2 + (b1.z - b0.z) ** 2)
            per_frame_jump = dist / dt
            if per_frame_jump > max_jump_m:
                max_jump_m = per_frame_jump
            if per_frame_jump > cfg.max_frame_jump_m:
                jump_frames.append(objs[idx].frame_id)

            dyaw = abs(float(wrap_angle(b1.rotation_y - b0.rotation_y)))
            if dyaw > max_yaw_jump:
                max_yaw_jump = dyaw
            if dyaw > cfg.max_yaw_jump_rad:
                yaw_frames.append(objs[idx].frame_id)

        kinematic_risk = 0.0
        if jump_frames:
            kinematic_risk = min(1.0, max_jump_m / (1.8 * cfg.max_frame_jump_m))
            reasons.append(f"teleport_jump(max={max_jump_m:.1f}m/fr)")
            worst_set.update(jump_frames[:5])

        yaw_risk = 0.0
        if yaw_frames:
            yaw_risk = min(1.0, max_yaw_jump / math.pi)
            reasons.append(f"yaw_jump(max={math.degrees(max_yaw_jump):.0f}deg)")
            worst_set.update(yaw_frames[:5])

        # 7. Very short fragment risk
        short_risk = 0.0
        if len(objs) <= 2:
            short_risk = 0.25
            reasons.append(f"short_fragment({len(objs)}fr)")
            worst_set.update(fids)

        risk_score = round(
            min(
                1.0,
                0.45 * overlap_risk
                + 0.50 * near_empty_risk
                + 0.55 * roof_gap_risk
                + 0.55 * halo_spill_risk
                + 0.40 * dim_risk
                + 0.45 * kinematic_risk
                + 0.45 * yaw_risk
                + short_risk,
            ),
            4,
        )
        status = "REVIEW_TRACK" if risk_score >= cfg.auto_ok_risk_threshold else "AUTO_OK"
        mean_pts = (
            round(float(np.mean(pt_counts_by_track[tid])), 1) if pt_counts_by_track[tid] else None
        )
        items.append(
            TrackTriageItem(
                seq_id=seq_id,
                track_id=tid,
                canonical_class=cls_name,
                status=status,
                risk_score=risk_score,
                frame_start=fids[0],
                frame_end=fids[-1],
                num_frames=len(objs),
                reasons=reasons,
                worst_frames=sorted(worst_set)[:8],
                metrics={
                    "max_bev_overlap": round(ov, 4),
                    "mean_lidar_pts": mean_pts,
                    "near_sparse_ratio": round(near_empty_risk, 4),
                    "median_roof_gap_m": round(med_roof_gap, 4),
                    "median_halo_spill": round(med_halo_spill, 4),
                    "size_std_m": round(size_std, 4),
                    "max_jump_m": round(max_jump_m, 3),
                    "max_yaw_jump_deg": round(math.degrees(max_yaw_jump), 1),
                },
            )
        )

    items.sort(key=lambda it: (-it.risk_score, it.track_id))
    auto_ok = sum(1 for it in items if it.status == "AUTO_OK")
    review = len(items) - auto_ok
    summary = {
        "seq_id": seq_id,
        "total_tracks": len(items),
        "auto_ok_tracks": auto_ok,
        "review_tracks": review,
        "auto_ok_pct": round(auto_ok / len(items) * 100.0, 2) if items else 0.0,
    }
    return items, summary


def _filter_ground_and_overhead_velo(
    pts_xyz: np.ndarray,
    cfg: MissingIdConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized local BEV grid ground-plane separation and overhead canopy extraction.

    Returns:
        (object_band_pts (M, 3), object_ground_z (M,), overhead_xy (K, 2))
    """
    if pts_xyz.shape[0] == 0:
        empty3 = np.empty((0, 3), dtype=np.float64)
        return empty3, np.empty((0,), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    cell = cfg.ground_grid_m
    x0, y0 = cfg.roi_x_velo_m[0], cfg.roi_y_velo_m[0]
    gx = np.floor((pts_xyz[:, 0] - x0) / cell).astype(np.int32)
    gy = np.floor((pts_xyz[:, 1] - y0) / cell).astype(np.int32)
    ny = int(math.ceil((cfg.roi_y_velo_m[1] - y0) / cell)) + 2
    keys = gx * ny + gy

    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_z = pts_xyz[order, 2]
    uniq_keys, start_idx, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )

    cell_ground = np.empty(uniq_keys.shape[0], dtype=np.float64)
    for i in range(uniq_keys.shape[0]):
        s = int(start_idx[i])
        c = int(counts[i])
        z_slice = sorted_z[s : s + c]
        if c >= 4:
            k_pct = max(0, int(0.10 * (c - 1)))
            g_val = float(np.partition(z_slice, k_pct)[k_pct])
        else:
            g_val = float(np.min(z_slice))
        cell_ground[i] = float(np.clip(g_val, -2.25, -1.35))

    inv_idx = np.searchsorted(uniq_keys, keys)
    pt_ground = cell_ground[inv_idx]
    rel_h = pts_xyz[:, 2] - pt_ground
    obj_mask = (rel_h > cfg.ground_height_margin_m) & (rel_h <= cfg.overhead_min_height_m)
    overhead_mask = (rel_h > cfg.overhead_min_height_m) & (rel_h <= 6.0)
    return pts_xyz[obj_mask], pt_ground[obj_mask], pts_xyz[overhead_mask, :2]


def _mask_out_existing_boxes_velo(
    pts_xyz: np.ndarray,
    boxes_velo: list[tuple[np.ndarray, float, tuple[float, float, float]]],
    margin_m: float,
) -> np.ndarray:
    """Return boolean mask of points strictly OUTSIDE all expanded existing 3D boxes."""
    if pts_xyz.shape[0] == 0 or not boxes_velo:
        return np.ones((pts_xyz.shape[0],), dtype=bool)

    keep = np.ones((pts_xyz.shape[0],), dtype=bool)
    for center_v, yaw_v, (length, width, height) in boxes_velo:
        hl = 0.5 * length + margin_m
        hw = 0.5 * width + margin_m
        hh = 0.5 * height + margin_m
        dx = pts_xyz[:, 0] - center_v[0]
        dy = pts_xyz[:, 1] - center_v[1]
        dz = pts_xyz[:, 2] - center_v[2]
        r2 = hl * hl + hw * hw
        cand = keep & ((dx * dx + dy * dy) <= r2) & (np.abs(dz) <= hh)
        if not np.any(cand):
            continue
        c_yaw = math.cos(yaw_v)
        s_yaw = math.sin(yaw_v)
        lx = c_yaw * dx[cand] + s_yaw * dy[cand]
        ly = -s_yaw * dx[cand] + c_yaw * dy[cand]
        inside_sub = (np.abs(lx) <= hl) & (np.abs(ly) <= hw)
        if np.any(inside_sub):
            cand_idx = np.where(cand)[0]
            keep[cand_idx[inside_sub]] = False
    return keep


def _cluster_bev_grid_components(
    pts_xyz: np.ndarray,
    pt_ground_z: np.ndarray,
    overhead_xy: np.ndarray,
    cfg: MissingIdConfig,
) -> list[dict[str, Any]]:
    """Vectorized pure-NumPy 2D BEV grid connected-component clustering + canopy/wall filtering."""
    if pts_xyz.shape[0] < cfg.min_cluster_pts:
        return []

    cell = cfg.cluster_cell_size_m
    x0, y0 = cfg.roi_x_velo_m[0], cfg.roi_y_velo_m[0]
    ny = int(math.ceil((cfg.roi_y_velo_m[1] - y0) / cell)) + 4
    cx = np.floor((pts_xyz[:, 0] - x0) / cell).astype(np.int32)
    cy = np.floor((pts_xyz[:, 1] - y0) / cell).astype(np.int32)
    cell_keys = cx * ny + cy

    order = np.argsort(cell_keys, kind="mergesort")
    sorted_keys = cell_keys[order]
    uniq_keys, starts, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )

    # Keep only dense cells (>= 2 pts) to break 1-point noise/foliage bridges
    dense_mask = counts >= 2
    if not np.any(dense_mask):
        return []
    dense_keys = uniq_keys[dense_mask]
    dense_starts = starts[dense_mask]
    dense_counts = counts[dense_mask]
    cell_slices: dict[tuple[int, int], tuple[int, int]] = {}
    for k_val, s_val, c_val in zip(dense_keys, dense_starts, dense_counts, strict=True):
        kv = int(k_val)
        cell_slices[(kv // ny, kv % ny)] = (int(s_val), int(s_val + c_val))

    # Build sparse overhead cell counts to reject tree trunks, lampposts & building facades
    overhead_cells: dict[tuple[int, int], int] = {}
    if overhead_xy.shape[0] > 0:
        ox = np.floor((overhead_xy[:, 0] - x0) / cell).astype(np.int32)
        oy = np.floor((overhead_xy[:, 1] - y0) / cell).astype(np.int32)
        okeys = ox * ny + oy
        ou, oc = np.unique(okeys, return_counts=True)
        for kv, cv in zip(ou, oc, strict=True):
            ki = int(kv)
            overhead_cells[(ki // ny, ki % ny)] = int(cv)

    visited: set[tuple[int, int]] = set()
    clusters: list[dict[str, Any]] = []
    min_l, min_w, min_h = cfg.min_cluster_extent_m
    max_l, max_w, max_h = cfg.max_cluster_extent_m

    for seed in cell_slices:
        if seed in visited:
            continue
        q: deque[tuple[int, int]] = deque([seed])
        visited.add(seed)
        comp_slices: list[tuple[int, int]] = []
        comp_overhead = 0
        total_pts = 0
        while q:
            ux, uy = q.popleft()
            sl = cell_slices[(ux, uy)]
            comp_slices.append(sl)
            total_pts += sl[1] - sl[0]
            comp_overhead += overhead_cells.get((ux, uy), 0)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (ux + dx, uy + dy)
                    if nb in cell_slices and nb not in visited:
                        visited.add(nb)
                        q.append(nb)

        if total_pts < cfg.min_cluster_pts:
            continue
        # Reject tree trunks, lampposts, streetlights, and building walls extending > 2.65m up
        if comp_overhead >= cfg.overhead_max_pts:
            continue

        comp_idx = np.concatenate([order[s:e] for s, e in comp_slices])
        c_pts = pts_xyz[comp_idx]
        c_gnd = float(np.median(pt_ground_z[comp_idx]))
        z_min = float(np.percentile(c_pts[:, 2], 5.0))
        z_max = float(np.percentile(c_pts[:, 2], 95.0))
        if (z_min - c_gnd) > 1.05:
            continue
        extent_h = max(0.0, z_max - c_gnd)
        if not (min_h <= extent_h <= max_h):
            continue

        xy = c_pts[:, :2]
        mean_xy = np.mean(xy, axis=0)
        centered = xy - mean_xy
        cov = (centered.T @ centered) / max(1, xy.shape[0] - 1)
        _, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        minor = eigvecs[:, 0]
        yaw_v = math.atan2(float(major[1]), float(major[0]))
        proj_l = centered @ major
        proj_w = centered @ minor
        l_lo, l_hi = float(np.percentile(proj_l, 2.0)), float(np.percentile(proj_l, 98.0))
        w_lo, w_hi = float(np.percentile(proj_w, 2.0)), float(np.percentile(proj_w, 98.0))
        extent_l = l_hi - l_lo
        extent_w = w_hi - w_lo
        if extent_l < extent_w:
            extent_l, extent_w = extent_w, extent_l
            yaw_v = float(wrap_angle(yaw_v + math.pi / 2.0))
        if not (min_l <= extent_l <= max_l and min_w <= extent_w <= max_w):
            continue
        # Reject thin flat fences / walls
        if extent_l > 4.0 and extent_w < 0.60:
            continue

        mid_l = 0.5 * (l_lo + l_hi)
        mid_w = 0.5 * (w_lo + w_hi)
        center_xy = mean_xy + mid_l * major + mid_w * minor
        box_h = float(np.clip(extent_h, 1.15, 2.35))
        center_z = c_gnd + 0.5 * box_h

        if extent_l >= 2.1 and extent_w >= 1.05:
            cls_guess = "car"
            box_l = float(np.clip(extent_l, 3.0, 5.2))
            box_w = float(np.clip(extent_w, 1.5, 2.2))
        elif extent_l >= 0.95 and extent_w < 1.15:
            cls_guess = "cyclist"
            box_l = float(np.clip(extent_l, 1.3, 2.1))
            box_w = float(np.clip(extent_w, 0.55, 1.0))
        else:
            cls_guess = "pedestrian"
            box_l = float(np.clip(extent_l, 0.55, 1.0))
            box_w = float(np.clip(extent_w, 0.50, 0.95))

        clusters.append(
            {
                "center_velo": np.array([center_xy[0], center_xy[1], center_z], dtype=np.float64),
                "yaw_velo": yaw_v,
                "lwh": (box_l, box_w, box_h),
                "num_points": total_pts,
                "canonical_class": cls_guess,
            }
        )
    return clusters


def detect_missing_id_candidates(
    seq_id: str,
    frames_objects: dict[int, list[TrackObject]],
    frame_ids: list[int],
    velodyne_loader: Callable[[int], np.ndarray | None],
    calib: Calibration | None = None,
    oxts_poses: dict[int, np.ndarray] | None = None,
    missing_cfg: MissingIdConfig | None = None,
) -> list[MissingIdCandidate]:
    """Detect persistent multi-frame unboxed 3D point clusters as Missing-ID candidates for CVAT.

    Pipeline per frame:
      ROI crop -> vectorized grid ground & overhead canopy separation -> mask out existing 3D
      prelabel boxes -> BEV connected components -> World ENU multi-frame persistence tracking
      -> moving road-user / static vehicle-sized acceptance filter.
    """
    cfg = missing_cfg or MissingIdConfig()
    eff_calib = calib or identity_velo_calib()

    t_world_velo: dict[int, np.ndarray] = {}
    if oxts_poses and eff_calib.Tr_imu_to_velo is not None:
        t_imu_velo = np.linalg.inv(eff_calib.Tr_imu_to_velo)
        for fid, t_wi in oxts_poses.items():
            t_world_velo[fid] = t_wi @ t_imu_velo

    active_tracks: list[dict[str, Any]] = []
    finished_tracks: list[dict[str, Any]] = []

    for fid in sorted(frame_ids):
        pts_raw = velodyne_loader(fid)
        if pts_raw is None or pts_raw.size == 0:
            continue
        xyz = np.asarray(pts_raw, dtype=np.float64)[:, :3]
        in_roi = (
            (xyz[:, 0] >= cfg.roi_x_velo_m[0])
            & (xyz[:, 0] <= cfg.roi_x_velo_m[1])
            & (xyz[:, 1] >= cfg.roi_y_velo_m[0])
            & (xyz[:, 1] <= cfg.roi_y_velo_m[1])
            & (xyz[:, 2] >= cfg.roi_z_velo_m[0])
            & (xyz[:, 2] <= cfg.roi_z_velo_m[1])
        )
        roi_pts = xyz[in_roi]
        if roi_pts.shape[0] < cfg.min_cluster_pts:
            continue

        non_ground, pt_gnd, overhead_xy = _filter_ground_and_overhead_velo(roi_pts, cfg)
        if non_ground.shape[0] < cfg.min_cluster_pts:
            continue

        existing_velo = [
            box3d_cam_to_velo(o.box3d, eff_calib) for o in frames_objects.get(fid, [])
        ]
        unboxed_mask = _mask_out_existing_boxes_velo(
            non_ground, existing_velo, margin_m=cfg.box_exclusion_margin_m
        )
        rem_pts = non_ground[unboxed_mask]
        rem_gnd = pt_gnd[unboxed_mask]
        clusters = _cluster_bev_grid_components(rem_pts, rem_gnd, overhead_xy, cfg)

        still_active: list[dict[str, Any]] = []
        for tr in active_tracks:
            if fid - tr["last_fid"] > cfg.max_assoc_gap_frames:
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

        t_wv = t_world_velo.get(fid)
        for cl in clusters:
            cv = cl["center_velo"]
            if t_wv is not None:
                cl["world_pos"] = t_wv[:3, :3] @ cv + t_wv[:3, 3]
                cl["has_world"] = True
            else:
                cl["world_pos"] = cv.copy()
                cl["has_world"] = False

        pairs: list[tuple[float, int, int]] = []
        for t_idx, tr in enumerate(active_tracks):
            lp = tr["last_world_pos"]
            for c_idx, cl in enumerate(clusters):
                wp = cl["world_pos"]
                dist = float(math.hypot(wp[0] - lp[0], wp[1] - lp[1]))
                if dist <= cfg.assoc_max_dist_m:
                    pairs.append((dist, t_idx, c_idx))
        pairs.sort(key=lambda x: x[0])

        matched_t: set[int] = set()
        matched_c: set[int] = set()
        for _, t_idx, c_idx in pairs:
            if t_idx in matched_t or c_idx in matched_c:
                continue
            matched_t.add(t_idx)
            matched_c.add(c_idx)
            cl = clusters[c_idx]
            tr = active_tracks[t_idx]
            tr["last_fid"] = fid
            tr["last_world_pos"] = cl["world_pos"]
            tr["obs"].append((fid, cl))

        for c_idx, cl in enumerate(clusters):
            if c_idx not in matched_c:
                active_tracks.append(
                    {
                        "last_fid": fid,
                        "last_world_pos": cl["world_pos"],
                        "obs": [(fid, cl)],
                    }
                )

    finished_tracks.extend(active_tracks)

    candidates: list[MissingIdCandidate] = []
    for tr in finished_tracks:
        obs = tr["obs"]
        if len(obs) < cfg.min_persistence_frames:
            continue
        fids = [f for f, _ in obs]
        cls_votes: dict[str, int] = {}
        lwh_list = []
        pts_list = []
        ranges = []
        lat_dists = []
        world_pts = []
        has_world_all = True
        for _, cl in obs:
            cls_votes[cl["canonical_class"]] = cls_votes.get(cl["canonical_class"], 0) + 1
            lwh_list.append(cl["lwh"])
            pts_list.append(cl["num_points"])
            cv = cl["center_velo"]
            ranges.append(float(math.hypot(cv[0], cv[1])))
            lat_dists.append(abs(float(cv[1])))
            world_pts.append(cl["world_pos"])
            if not cl["has_world"]:
                has_world_all = False

        canon_cls = max(cls_votes.items(), key=lambda kv: kv[1])[0]
        mean_pts = float(np.mean(pts_list))
        mean_rng = float(np.mean(ranges))
        mean_lat = float(np.mean(lat_dists))

        # World ENU net displacement separates real moving road users from static poles/bushes
        w_arr = np.vstack(world_pts)
        net_disp_m = float(math.hypot(w_arr[-1, 0] - w_arr[0, 0], w_arr[-1, 1] - w_arr[0, 1]))
        is_moving = has_world_all and (net_disp_m >= cfg.min_moving_disp_m)

        # Static roadside small clusters (poles, bollards, trash cans, bushes) are filtered out;
        # keep ALL moving road users (car/ped/cyclist) AND static vehicle-sized cars in corridor.
        if has_world_all and not is_moving:
            if canon_cls != "car" or mean_pts < cfg.min_static_car_pts:
                continue

        med_lwh = tuple(float(v) for v in np.median(np.array(lwh_list), axis=0))
        boxes_by_frame: dict[int, Box3D] = {}
        for fid, cl in obs:
            b3 = box3d_velo_to_cam(
                center_velo=cl["center_velo"],
                yaw_velo=cl["yaw_velo"],
                lwh=med_lwh,  # type: ignore[arg-type]
                calib=eff_calib,
            )
            boxes_by_frame[fid] = b3

        persist_term = min(1.0, len(obs) / 10.0)
        density_term = min(1.0, mean_pts / 80.0)
        motion_term = 1.0 if is_moving else 0.55
        corridor_term = 1.0 if mean_lat <= 5.5 else max(0.30, 1.0 - (mean_lat - 5.5) / 8.0)
        conf = round(
            min(
                1.0,
                0.35 * motion_term
                + 0.30 * persist_term
                + 0.20 * density_term
                + 0.15 * corridor_term,
            ),
            4,
        )
        candidates.append(
            MissingIdCandidate(
                seq_id=seq_id,
                draft_track_id=0,
                canonical_class=canon_cls,
                confidence=conf,
                frame_start=fids[0],
                frame_end=fids[-1],
                num_frames=len(obs),
                mean_points=round(mean_pts, 1),
                mean_range_m=round(mean_rng, 2),
                boxes_by_frame=boxes_by_frame,
            )
        )

    candidates.sort(key=lambda c: (-c.confidence, c.frame_start))
    ranked: list[MissingIdCandidate] = []
    for idx, c in enumerate(candidates):
        ranked.append(
            MissingIdCandidate(
                seq_id=c.seq_id,
                draft_track_id=_DRAFT_TRACK_ID_START + idx,
                canonical_class=c.canonical_class,
                confidence=c.confidence,
                frame_start=c.frame_start,
                frame_end=c.frame_end,
                num_frames=c.num_frames,
                mean_points=c.mean_points,
                mean_range_m=c.mean_range_m,
                boxes_by_frame=c.boxes_by_frame,
            )
        )
    return ranked
