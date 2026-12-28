"""Append-only human review ledger and lightweight 2D+LiDAR frame review bundles."""

from __future__ import annotations

import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from autoloop.config import DatasetConfig
from autoloop.core.geometry import (
    cam_rect_to_image,
    parse_kitti_calib,
    velo_to_cam_rect,
)
from autoloop.data.kitti_tracking import (
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)

_SAFE_ROUND_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_SAFE_SEQ_ID_RE = re.compile(r"^\d{4}\Z")
_LEDGER_LOCKS: dict[Path, threading.Lock] = {}
_LEDGER_LOCKS_GUARD = threading.Lock()


def _get_ledger_lock(path: Path) -> threading.Lock:
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _LEDGER_LOCKS[path] = lock
        return lock


class BoxOverrideItem(BaseModel):
    """Validated human-edited 2D bounding box override."""

    canonical_class: str = Field(min_length=1, max_length=64)
    box2d: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _validate_box(self) -> BoxOverrideItem:
        import math

        x1, y1, x2, y2 = self.box2d
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("box2d coordinates must be finite")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box2d requires x2 > x1 and y2 > y1")
        return self


class ReviewDecision(BaseModel):
    """Single human review decision recorded in an append-only JSONL ledger."""

    round_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]{1,64}\z")
    seq_id: str = Field(pattern=r"^\d{4}\z")
    frame_id: int = Field(ge=0)
    decision: Literal["approve", "reject", "flag"]
    actor: Literal["human", "auto_policy"] = "human"
    policy_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}\z")
    notes: str = Field(default="", max_length=2000)
    boxes_override: list[BoxOverrideItem] | None = None
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())

    @model_validator(mode="after")
    def _validate_policy_provenance(self) -> ReviewDecision:
        if self.actor == "auto_policy" and not self.policy_sha256:
            raise ValueError("actor='auto_policy' requires a 64-hex policy_sha256")
        return self


def _safe_ledger_path(reviews_dir: Path, round_id: str) -> Path:
    if not _SAFE_ROUND_ID_RE.match(round_id):
        raise ValueError(f"Invalid round_id: {round_id!r}")
    base = reviews_dir.resolve()
    target = (base / f"{round_id}.jsonl").resolve()
    if target.parent != base:
        raise ValueError("Path traversal attempt blocked")
    return target


def append_review_decision(reviews_dir: Path, decision: ReviewDecision) -> Path:
    """Append a validated ReviewDecision as one UTF-8 JSON line (thread-safe per ledger)."""
    path = _safe_ledger_path(reviews_dir, decision.round_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _get_ledger_lock(path):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(decision.model_dump_json() + "\n")
    return path


def load_review_decisions(
    reviews_dir: Path, round_id: str
) -> dict[tuple[str, int], ReviewDecision]:
    """Replay JSONL review ledger so the latest decision per (seq_id, frame_id) wins."""
    path = _safe_ledger_path(reviews_dir, round_id)
    if not path.is_file():
        return {}
    decisions: dict[tuple[str, int], ReviewDecision] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        item = ReviewDecision.model_validate_json(raw)
        decisions[(item.seq_id, item.frame_id)] = item
    return decisions


def summarize_review_ledger(reviews_dir: Path, round_id: str = "round_current") -> dict[str, Any]:
    """Compute counts of approve / reject / flag decisions for a review round."""
    decisions = load_review_decisions(reviews_dir, round_id)
    counts = {"approve": 0, "reject": 0, "flag": 0}
    for d in decisions.values():
        counts[d.decision] = counts.get(d.decision, 0) + 1
    return {
        "round_id": round_id,
        "total_reviewed": len(decisions),
        "counts": counts,
    }


def _parse_ignored_boxes_for_frame(
    label_path: Path, frame_id: int, ignore_classes: set[str]
) -> list[dict[str, Any]]:
    """Extract raw ignored 2D boxes (DontCare, Truck, Tram, Misc, Person) for one frame."""
    if not label_path.is_file() or not ignore_classes:
        return []
    out: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 10:
            continue
        if int(parts[0]) != frame_id:
            continue
        raw_type = parts[2]
        if raw_type not in ignore_classes:
            continue
        x1, y1, x2, y2 = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(
            {
                "raw_type": raw_type,
                "box2d": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
    return out


def build_frame_review_bundle(
    root_dir: Path,
    seq_id: str,
    frame_id: int,
    dataset_cfg: DatasetConfig,
    max_lidar_pts: int = 5000,
    max_bev_pts: int = 2500,
) -> dict[str, Any]:
    """Build a compact 2D/3D box + projected LiDAR + BEV bundle for Review-by-Exception."""
    if not _SAFE_SEQ_ID_RE.match(seq_id):
        raise ValueError(f"Invalid seq_id: {seq_id!r}")
    if frame_id < 0:
        raise ValueError(f"Invalid frame_id: {frame_id}")

    img_w, img_h = dataset_cfg.image_size
    img_path = root_dir / "training" / "image_02" / seq_id / f"{frame_id:06d}.png"
    image_available = img_path.is_file()
    if image_available:
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except OSError:
            pass

    label_path = root_dir / "training" / "label_02" / f"{seq_id}.txt"
    ignore_set = set(dataset_cfg.ignore_classes)
    boxes: list[dict[str, Any]] = []
    boxes3d: list[dict[str, Any]] = []
    ignored_boxes: list[dict[str, Any]] = []
    if label_path.is_file():
        frames, _ = parse_kitti_tracking_labels(label_path, dataset_cfg.class_map, ignore_set)
        ignored_boxes = _parse_ignored_boxes_for_frame(label_path, frame_id, ignore_set)
        for obj in frames.get(frame_id, []):
            sl = tag_object_slices(obj, dataset_cfg.slices)
            boxes.append(
                {
                    "track_id": obj.track_id,
                    "canonical_class": obj.canonical_class,
                    "raw_type": obj.raw_type,
                    "box2d": [
                        round(obj.box2d.x1, 2),
                        round(obj.box2d.y1, 2),
                        round(obj.box2d.x2, 2),
                        round(obj.box2d.y2, 2),
                    ],
                    "range_m": round(obj.box3d.range_m, 2),
                    "occluded": obj.occluded,
                    "truncation": round(obj.truncation, 2),
                    "slice": {
                        "difficulty": sl.difficulty,
                        "is_occluded": sl.is_occluded,
                        "is_truncated": sl.is_truncated,
                        "is_far": sl.is_far,
                        "is_small": sl.is_small,
                    },
                }
            )
            boxes3d.append(
                {
                    "track_id": obj.track_id,
                    "canonical_class": obj.canonical_class,
                    "x": round(obj.box3d.x, 3),
                    "y": round(obj.box3d.y, 3),
                    "z": round(obj.box3d.z, 3),
                    "h": round(obj.box3d.h, 3),
                    "w": round(obj.box3d.w, 3),
                    "l": round(obj.box3d.l, 3),
                    "rotation_y": round(obj.box3d.rotation_y, 4),
                }
            )

    calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
    velo_path = root_dir / "training" / "velodyne" / seq_id / f"{frame_id:06d}.bin"
    lidar_points: list[list[float]] = []
    bev_lidar_xz: list[list[float]] = []
    lidar_available = False
    if calib_path.is_file() and velo_path.is_file():
        lidar_available = True
        calib = parse_kitti_calib(calib_path)
        pts_velo = load_velodyne_bin(velo_path)
        pts_cam = velo_to_cam_rect(pts_velo, calib)
        uv, depth_z = cam_rect_to_image(pts_cam, calib)
        geom = dataset_cfg.geometry
        mask = (
            (depth_z >= geom.min_depth_m)
            & (depth_z <= geom.max_depth_m)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] <= img_w)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] <= img_h)
        )
        uv_in = uv[mask]
        z_in = depth_z[mask]
        n = int(z_in.size)
        if n > 0:
            step = max(1, (n + max_lidar_pts - 1) // max_lidar_pts)
            idxs = range(0, n, step)
            lidar_points = [
                [
                    round(float(uv_in[i, 0]), 1),
                    round(float(uv_in[i, 1]), 1),
                    round(float(z_in[i]), 2),
                ]
                for i in idxs
            ]

        bev_mask = (
            (pts_cam[:, 2] >= 0.5)
            & (pts_cam[:, 2] <= 65.0)
            & (pts_cam[:, 0] >= -30.0)
            & (pts_cam[:, 0] <= 30.0)
        )
        bev_pts = pts_cam[bev_mask]
        nb = int(bev_pts.shape[0])
        if nb > 0:
            bstep = max(1, (nb + max_bev_pts - 1) // max_bev_pts)
            bev_lidar_xz = [
                [round(float(bev_pts[i, 0]), 2), round(float(bev_pts[i, 2]), 2)]
                for i in range(0, nb, bstep)
            ]

    return {
        "seq_id": seq_id,
        "frame_id": frame_id,
        "image_available": image_available,
        "image_url": f"/api/kitti/image/{seq_id}/{frame_id}" if image_available else None,
        "image_size": [img_w, img_h],
        "lidar_available": lidar_available,
        "lidar_points": lidar_points,
        "bev_lidar_xz": bev_lidar_xz,
        "boxes": boxes,
        "boxes3d": boxes3d,
        "ignored_boxes": ignored_boxes,
    }
