"""Mathematically verified KITTI 3D <-> 2D coordinate transforms and LiDAR consistency."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autoloop.core.schemas import Box2D, Box3D, Calibration, DepthConsistency


def _to_homogeneous_4x4(mat: np.ndarray) -> np.ndarray:
    """Promote a (3, 3) or (3, 4) matrix to a (4, 4) homogeneous matrix."""
    out = np.eye(4, dtype=np.float64)
    if mat.shape == (3, 3):
        out[:3, :3] = mat
    elif mat.shape == (3, 4):
        out[:3, :4] = mat
    elif mat.shape == (4, 4):
        out = mat.astype(np.float64, copy=True)
    else:
        raise ValueError(f"Unsupported matrix shape for homogeneous transform: {mat.shape}")
    return out


def _normalize_calib_key(raw_key: str) -> str:
    """Normalize KITTI Tracking and Object calibration keys to canonical names."""
    key = raw_key.rstrip(":").strip()
    aliases = {
        "R0_rect": "R_rect",
        "R_rect": "R_rect",
        "Tr_velo_to_cam": "Tr_velo_to_cam",
        "Tr_velo_cam": "Tr_velo_to_cam",
        "Tr_imu_to_velo": "Tr_imu_to_velo",
        "Tr_imu_velo": "Tr_imu_to_velo",
    }
    return aliases.get(key, key)


def parse_kitti_calib(path: Path) -> Calibration:
    """Parse KITTI calibration file supporting both Tracking and Object key conventions.

    Supported key aliases:
        - ``R_rect`` / ``R0_rect:``
        - ``Tr_velo_cam`` / ``Tr_velo_to_cam:``
        - ``Tr_imu_velo`` / ``Tr_imu_to_velo:`` (optional)
    """
    parsed: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        key = _normalize_calib_key(parts[0])
        values = np.array([float(v) for v in parts[1:]], dtype=np.float64)
        parsed[key] = values

    for req in ("P2", "R_rect", "Tr_velo_to_cam"):
        if req not in parsed:
            raise ValueError(f"Missing required calibration key '{req}' in {path}")

    p2 = parsed["P2"].reshape(3, 4)
    r_rect = _to_homogeneous_4x4(parsed["R_rect"].reshape(3, 3))
    tr_velo = _to_homogeneous_4x4(parsed["Tr_velo_to_cam"].reshape(3, 4))
    tr_imu = (
        _to_homogeneous_4x4(parsed["Tr_imu_to_velo"].reshape(3, 4))
        if "Tr_imu_to_velo" in parsed
        else None
    )
    return Calibration(P2=p2, R_rect=r_rect, Tr_velo_to_cam=tr_velo, Tr_imu_to_velo=tr_imu)


def _ensure_xyz(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected point array of shape (N, >=3), got {arr.shape}")
    return arr[:, :3]


def _to_hom_points(xyz: np.ndarray) -> np.ndarray:
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    return np.hstack([xyz, ones])


def velo_to_cam_rect(points_velo: np.ndarray, calib: Calibration) -> np.ndarray:
    """Transform Velodyne LiDAR points (N, 3|4) into rectified cam0 coordinates (N, 3)."""
    xyz = _ensure_xyz(points_velo)
    if xyz.shape[0] == 0:
        return xyz
    transform = calib.R_rect @ calib.Tr_velo_to_cam
    pts_hom = _to_hom_points(xyz)
    return (transform @ pts_hom.T).T[:, :3]


def cam_rect_to_velo(points_cam: np.ndarray, calib: Calibration) -> np.ndarray:
    """Inverse transform from rectified cam0 coordinates (N, 3) back to Velodyne (N, 3)."""
    xyz = _ensure_xyz(points_cam)
    if xyz.shape[0] == 0:
        return xyz
    inv_transform = np.linalg.inv(calib.R_rect @ calib.Tr_velo_to_cam)
    pts_hom = _to_hom_points(xyz)
    return (inv_transform @ pts_hom.T).T[:, :3]


def cam_rect_to_image(points_cam: np.ndarray, calib: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """Project rectified camera points (N, 3) onto cam2 image plane via P2.

    Returns:
        uv: (N, 2) pixel coordinates (NaN where depth_z <= 1e-6).
        depth_z: (N,) forward depth in meters.
    """
    xyz = _ensure_xyz(points_cam)
    if xyz.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)

    pts_hom = _to_hom_points(xyz)
    proj = (calib.P2 @ pts_hom.T).T  # (N, 3)
    depth_z = proj[:, 2]
    uv = np.full((xyz.shape[0], 2), np.nan, dtype=np.float64)
    valid = depth_z > 1e-6
    uv[valid] = proj[valid, :2] / depth_z[valid, None]
    return uv, depth_z


def velo_to_image(points_velo: np.ndarray, calib: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """Project Velodyne LiDAR points (N, 3|4) directly onto cam2 image plane."""
    pts_cam = velo_to_cam_rect(points_velo, calib)
    return cam_rect_to_image(pts_cam, calib)


def identity_velo_calib() -> Calibration:
    """Return a pure-LiDAR calibration mapping Velodyne (+X fwd, +Y left, +Z up) to cam_rect."""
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
    return Calibration(P2=p2, R_rect=r_rect, Tr_velo_to_cam=tr_velo, Tr_imu_to_velo=None)


def box3d_cam_to_velo(
    box: Box3D, calib: Calibration
) -> tuple[np.ndarray, float, tuple[float, float, float]]:
    """Convert KITTI cam_rect Box3D (bottom-center) to Velodyne/CVAT center, yaw_z, (l, w, h)."""
    t_cv = calib.R_rect @ calib.Tr_velo_to_cam
    t_vc = np.linalg.inv(t_cv)
    center_cam = np.array([box.x, box.y - 0.5 * box.h, box.z], dtype=np.float64)
    center_velo = t_vc[:3, :3] @ center_cam + t_vc[:3, 3]
    heading_cam = np.array(
        [float(np.cos(box.rotation_y)), 0.0, -float(np.sin(box.rotation_y))],
        dtype=np.float64,
    )
    heading_velo = t_vc[:3, :3] @ heading_cam
    yaw_velo = float(np.arctan2(heading_velo[1], heading_velo[0]))
    return center_velo, yaw_velo, (float(box.l), float(box.w), float(box.h))


def box3d_velo_to_cam(
    center_velo: np.ndarray,
    yaw_velo: float,
    lwh: tuple[float, float, float],
    calib: Calibration,
) -> Box3D:
    """Convert Velodyne/CVAT geometric center, yaw_z, (l, w, h) back to KITTI cam_rect Box3D."""
    t_cv = calib.R_rect @ calib.Tr_velo_to_cam
    c_velo = np.asarray(center_velo, dtype=np.float64).reshape(3)
    c_cam = t_cv[:3, :3] @ c_velo + t_cv[:3, 3]
    length, width, height = float(lwh[0]), float(lwh[1]), float(lwh[2])
    heading_velo = np.array([float(np.cos(yaw_velo)), float(np.sin(yaw_velo)), 0.0])
    heading_cam = t_cv[:3, :3] @ heading_velo
    ry = float(np.arctan2(-heading_cam[2], heading_cam[0]))
    return Box3D(
        h=height,
        w=width,
        l=length,
        x=float(c_cam[0]),
        y=float(c_cam[1] + 0.5 * height),
        z=float(c_cam[2]),
        rotation_y=ry,
    )


def _rotation_y_matrix(ry: float) -> np.ndarray:
    c = float(np.cos(ry))
    s = float(np.sin(ry))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def box3d_to_corners_cam(box: Box3D) -> np.ndarray:
    """Compute 8 corners (8, 3) of a KITTI bottom-center Box3D in rectified camera coordinates.

    Indices 0..3 form the bottom face (y_local = 0); indices 4..7 form the top face (y_local = -h).
    """
    length, w, h = box.l, box.w, box.h
    half_l = length / 2
    x_corners = np.array([half_l, half_l, -half_l, -half_l, half_l, half_l, -half_l, -half_l])
    y_corners = np.array([0.0, 0.0, 0.0, 0.0, -h, -h, -h, -h])
    z_corners = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2])

    rot = _rotation_y_matrix(box.rotation_y)
    corners = (rot @ np.vstack([x_corners, y_corners, z_corners])).T
    corners += np.array([box.x, box.y, box.z], dtype=np.float64)
    return corners


def _polygon_signed_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _polygon_area(poly: list[tuple[float, float]]) -> float:
    return abs(_polygon_signed_area(poly))


def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return list(reversed(poly)) if _polygon_signed_area(poly) < 0.0 else poly


def _box3d_bev_polygon(box: Box3D) -> list[tuple[float, float]]:
    """Extract bottom-face (x, z) footprint normalized strictly to CCW winding."""
    corners = box3d_to_corners_cam(box)
    pts = [(float(corners[i, 0]), float(corners[i, 2])) for i in range(4)]
    return _ensure_ccw(pts)


def _is_inside_left(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> bool:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12


def _line_intersection(
    s: tuple[float, float],
    e: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    dcx, dcy = a[0] - b[0], a[1] - b[1]
    dpx, dpy = s[0] - e[0], s[1] - e[1]
    n1 = a[0] * b[1] - a[1] * b[0]
    n2 = s[0] * e[1] - s[1] * e[0]
    denom = dcx * dpy - dcy * dpx
    if abs(denom) < 1e-12:
        return e
    x = (n1 * dpx - n2 * dcx) / denom
    y = (n1 * dpy - n2 * dcy) / denom
    return (x, y)


def _clip_convex_polygon(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Clip a CCW convex polygon against a CCW convex clipping polygon (Sutherland-Hodgman)."""
    output = list(subject)
    if not output or len(clip) < 3:
        return []
    cp1 = clip[-1]
    for cp2 in clip:
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if _is_inside_left(e, cp1, cp2):
                if not _is_inside_left(s, cp1, cp2):
                    output.append(_line_intersection(s, e, cp1, cp2))
                output.append(e)
            elif _is_inside_left(s, cp1, cp2):
                output.append(_line_intersection(s, e, cp1, cp2))
            s = e
        cp1 = cp2
    return output


def compute_bev_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Compute exact rotated Bird's-Eye-View IoU on the KITTI (x, z) ground plane."""
    area_a = max(0.0, float(box_a.l) * float(box_a.w))
    area_b = max(0.0, float(box_b.l) * float(box_b.w))
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    # Fast broad-phase circle rejection before polygon clipping
    r_sum = 0.5 * (math.hypot(box_a.l, box_a.w) + math.hypot(box_b.l, box_b.w))
    if math.hypot(box_a.x - box_b.x, box_a.z - box_b.z) >= r_sum:
        return 0.0
    poly_a = _box3d_bev_polygon(box_a)
    poly_b = _box3d_bev_polygon(box_b)
    inter_poly = _clip_convex_polygon(poly_a, poly_b)
    inter_area = _polygon_area(inter_poly)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter_area / union)))


def compute_3d_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Compute exact rotated 3D IoU using KITTI bottom-center (+Y down) vertical bounds."""
    vol_a = max(0.0, float(box_a.h) * float(box_a.w) * float(box_a.l))
    vol_b = max(0.0, float(box_b.h) * float(box_b.w) * float(box_b.l))
    if vol_a <= 0.0 or vol_b <= 0.0:
        return 0.0
    y_bot = min(float(box_a.y), float(box_b.y))
    y_top = max(float(box_a.y - box_a.h), float(box_b.y - box_b.h))
    inter_h = max(0.0, y_bot - y_top)
    if inter_h <= 0.0:
        return 0.0
    r_sum = 0.5 * (math.hypot(box_a.l, box_a.w) + math.hypot(box_b.l, box_b.w))
    if math.hypot(box_a.x - box_b.x, box_a.z - box_b.z) >= r_sum:
        return 0.0
    inter_bev = _polygon_area(
        _clip_convex_polygon(_box3d_bev_polygon(box_a), _box3d_bev_polygon(box_b))
    )
    inter_vol = inter_bev * inter_h
    union = vol_a + vol_b - inter_vol
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter_vol / union)))


_CUBOID_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
)


def project_box3d_to_2d(
    box: Box3D,
    calib: Calibration,
    image_size: tuple[int, int],
    min_z_m: float = 0.1,
) -> Box2D | None:
    """Project a KITTI Box3D into a clipped 2D bounding box on cam2 with near-plane clipping.

    Clips all 12 cuboid edges against ``z = min_z_m`` before projection so close/overtaking
    boxes straddling the camera plane project accurately without corner drop truncation.
    """
    corners_cam = box3d_to_corners_cam(box)
    clipped_pts: list[np.ndarray] = []
    for p in corners_cam:
        if p[2] >= min_z_m:
            clipped_pts.append(p)
    for i0, i1 in _CUBOID_EDGES:
        p0, p1 = corners_cam[i0], corners_cam[i1]
        in0 = p0[2] >= min_z_m
        in1 = p1[2] >= min_z_m
        if in0 != in1:
            t = (min_z_m - p0[2]) / (p1[2] - p0[2])
            clipped_pts.append(p0 + t * (p1 - p0))

    if not clipped_pts:
        return None

    pts_cam = np.vstack(clipped_pts)
    uv, depth_z = cam_rect_to_image(pts_cam, calib)
    valid = (depth_z > 1e-6) & np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
    if not np.any(valid):
        return None

    pts = uv[valid]
    width, height = image_size
    x1 = float(np.clip(np.min(pts[:, 0]), 0.0, width))
    y1 = float(np.clip(np.min(pts[:, 1]), 0.0, height))
    x2 = float(np.clip(np.max(pts[:, 0]), 0.0, width))
    y2 = float(np.clip(np.max(pts[:, 1]), 0.0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return Box2D(x1=x1, y1=y1, x2=x2, y2=y2)


def points_in_box3d_velo(
    points_velo: np.ndarray,
    box: Box3D,
    calib: Calibration,
    z_cut_max_m: float = 0.0,
    z_cut_height_ratio: float = 0.0,
) -> np.ndarray:
    """Return boolean mask (N,) of Velodyne points falling inside a KITTI Box3D.

    Applies optional adaptive ground cut from the bottom face upward:
        ``z_cut = min(z_cut_max_m, z_cut_height_ratio * box.h)``.
    In camera coordinates (+Y down), kept points satisfy ``-box.h <= ly <= -z_cut``.
    """
    xyz = _ensure_xyz(points_velo)
    if xyz.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    pts_cam = velo_to_cam_rect(xyz, calib)
    shifted = pts_cam - np.array([box.x, box.y, box.z], dtype=np.float64)
    local = (_rotation_y_matrix(box.rotation_y).T @ shifted.T).T

    z_cut = 0.0
    if z_cut_max_m > 0.0 and z_cut_height_ratio > 0.0:
        z_cut = min(z_cut_max_m, z_cut_height_ratio * box.h)

    mask = (
        (np.abs(local[:, 0]) <= box.l / 2.0)
        & (local[:, 1] >= -box.h)
        & (local[:, 1] <= -z_cut)
        & (np.abs(local[:, 2]) <= box.w / 2.0)
    )
    return mask


def compute_lidar_depth_consistency_from_uv(
    uv: np.ndarray,
    depth_z: np.ndarray,
    box2d: Box2D,
    min_depth_m: float = 1.0,
    max_depth_m: float = 80.0,
    min_pts: int = 3,
    max_iqr_m: float = 6.0,
    core_crop_ratio: float = 1.0,
) -> DepthConsistency:
    """Evaluate LiDAR point count and depth spread (IQR) from pre-projected (uv, depth_z).

    ``is_empty`` is always computed on the full 2D box. When ``core_crop_ratio < 1.0``, depth
    median/IQR are computed inside a centered core box to suppress corner background bleed,
    falling back cleanly to the full box when the core contains fewer than ``min_pts`` points.
    """
    if not (0.0 < core_crop_ratio <= 1.0):
        raise ValueError(f"core_crop_ratio must be in (0, 1], got {core_crop_ratio}")
    if depth_z.size == 0:
        return DepthConsistency(
            num_points=0,
            median_depth_m=None,
            iqr_depth_m=None,
            is_empty=True,
            is_noisy=False,
        )

    valid_depth = (depth_z >= min_depth_m) & (depth_z <= max_depth_m)
    in_box = (
        valid_depth
        & (uv[:, 0] >= box2d.x1)
        & (uv[:, 0] <= box2d.x2)
        & (uv[:, 1] >= box2d.y1)
        & (uv[:, 1] <= box2d.y2)
    )
    full_depths = depth_z[in_box]
    n_pts = int(full_depths.size)
    if n_pts == 0:
        return DepthConsistency(
            num_points=0,
            median_depth_m=None,
            iqr_depth_m=None,
            is_empty=True,
            is_noisy=False,
        )

    iqr_depths = full_depths
    core_used = False
    core_n = 0
    if n_pts >= min_pts and core_crop_ratio < 1.0:
        cx = 0.5 * (box2d.x1 + box2d.x2)
        cy = 0.5 * (box2d.y1 + box2d.y2)
        rw = 0.5 * box2d.width * core_crop_ratio
        rh = 0.5 * box2d.height * core_crop_ratio
        in_core = (
            in_box
            & (uv[:, 0] >= cx - rw)
            & (uv[:, 0] <= cx + rw)
            & (uv[:, 1] >= cy - rh)
            & (uv[:, 1] <= cy + rh)
        )
        core_depths = depth_z[in_core]
        core_n = int(core_depths.size)
        if core_n >= min_pts:
            iqr_depths = core_depths
            core_used = True

    q25, q50, q75 = np.percentile(iqr_depths, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    is_empty = n_pts < min_pts
    is_noisy = (n_pts >= min_pts) and (iqr > max_iqr_m)
    return DepthConsistency(
        num_points=n_pts,
        median_depth_m=float(q50),
        iqr_depth_m=iqr,
        is_empty=is_empty,
        is_noisy=is_noisy,
        core_used=core_used,
        core_num_points=core_n,
    )


def compute_lidar_depth_consistency(
    points_velo: np.ndarray,
    box2d: Box2D,
    calib: Calibration,
    min_depth_m: float = 1.0,
    max_depth_m: float = 80.0,
    min_pts: int = 3,
    max_iqr_m: float = 6.0,
    core_crop_ratio: float = 1.0,
) -> DepthConsistency:
    """Evaluate LiDAR point count and depth spread (IQR) projected inside a 2D bounding box."""
    xyz = _ensure_xyz(points_velo)
    if xyz.shape[0] == 0:
        return compute_lidar_depth_consistency_from_uv(
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            box2d,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            min_pts=min_pts,
            max_iqr_m=max_iqr_m,
            core_crop_ratio=core_crop_ratio,
        )
    # Transform and cull in camera frame (avoids dropping valid near points for any min_depth_m)
    pts_cam = velo_to_cam_rect(xyz, calib)
    pts_cam = pts_cam[pts_cam[:, 2] >= max(0.05, min_depth_m * 0.5)]
    uv, depth_z = cam_rect_to_image(pts_cam, calib)
    return compute_lidar_depth_consistency_from_uv(
        uv,
        depth_z,
        box2d,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_pts=min_pts,
        max_iqr_m=max_iqr_m,
        core_crop_ratio=core_crop_ratio,
    )
