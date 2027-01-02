"""Core typed schemas shared across 3D geometry, data loaders, QC, refinement, and CVAT I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """KITTI camera-LiDAR calibration matrices.

    Attributes:
        P2: (3, 4) projection matrix for rectified left color camera (cam2).
        R_rect: (4, 4) homogeneous rectification matrix for reference camera (cam0).
        Tr_velo_to_cam: (4, 4) homogeneous rigid transform from Velodyne to cam0.
        Tr_imu_to_velo: Optional (4, 4) homogeneous rigid transform from IMU/OxTS to Velodyne.
    """

    P2: np.ndarray
    R_rect: np.ndarray
    Tr_velo_to_cam: np.ndarray
    Tr_imu_to_velo: np.ndarray | None = None


@dataclass(frozen=True)
class Box2D:
    """Axis-aligned 2D bounding box in image pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_valid(self) -> bool:
        return self.x2 > self.x1 and self.y2 > self.y1

    def iou(self, other: Box2D) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter = inter_w * inter_h
        union = self.area + other.area - inter
        if union <= 0.0:
            return 0.0
        return inter / union

    def ioa(self, other: Box2D) -> float:
        """Intersection over self's area (used for KITTI DontCare crowd ignore checks)."""
        if self.area <= 0.0:
            return 0.0
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return inter / self.area


@dataclass(frozen=True)
class Box3D:
    """KITTI 3D bounding box in rectified left camera coordinates.

    Convention (CRITICAL):
        - Axis: +X right, +Y down, +Z forward (optical axis).
        - (x, y, z) is the BOTTOM-CENTER of the 3D box, NOT the geometric center.
        - Roof top face lies at y - h (since +Y points downward).
        - (h, w, l) are height, width, length in meters.
        - rotation_y is yaw around the +Y (downward) axis in [-pi, pi].
    """

    h: float
    w: float
    l: float  # noqa: E741 - canonical KITTI Box3D dimension name (length)
    x: float
    y: float
    z: float
    rotation_y: float

    @property
    def range_m(self) -> float:
        return float(np.sqrt(self.x**2 + self.y**2 + self.z**2))


@dataclass(frozen=True)
class TrackObject:
    """Single annotated or prelabeled 3D object instance in a sequence frame."""

    frame_id: int
    track_id: int
    raw_type: str
    canonical_class: str
    truncation: float
    occluded: int
    alpha: float
    box2d: Box2D
    box3d: Box3D
    score: float | None = None


@dataclass(frozen=True)
class Detection3D:
    """3D bounding-box detection / prelabel in KITTI rectified camera coordinates."""

    canonical_class: str
    score: float
    box3d: Box3D
    track_id: int = -1


@dataclass(frozen=True)
class SliceTag:
    """Evaluation slice metadata attached to each object."""

    difficulty: Literal["easy", "moderate", "hard", "unclassified"]
    is_occluded: bool
    is_truncated: bool
    is_far: bool
    is_small: bool


@dataclass(frozen=True)
class DepthConsistency:
    """LiDAR point density and depth dispersion projected inside a 2D box."""

    num_points: int
    median_depth_m: float | None
    iqr_depth_m: float | None
    is_empty: bool
    is_noisy: bool
    core_used: bool = False
    core_num_points: int = 0


@dataclass(frozen=True)
class QCFlag:
    """Structured Auto-QC issue flagged on a frame/track."""

    seq_id: str
    frame_id: int
    track_id: int
    rule_id: str
    severity: Literal["info", "warning", "error"]
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackTriageItem:
    """Track-level Auto-QC triage verdict for CVAT multi-frame review."""

    seq_id: str
    track_id: int
    canonical_class: str
    status: Literal["AUTO_OK", "REVIEW_TRACK"]
    risk_score: float
    frame_start: int
    frame_end: int
    num_frames: int
    reasons: list[str] = field(default_factory=list)
    worst_frames: list[int] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MissingIdCandidate:
    """Persistent unboxed 3D point cluster flagged as a potential Missing ID for CVAT."""

    seq_id: str
    draft_track_id: int
    canonical_class: str
    confidence: float
    frame_start: int
    frame_end: int
    num_frames: int
    mean_points: float
    mean_range_m: float
    boxes_by_frame: dict[int, Box3D] = field(default_factory=dict)
