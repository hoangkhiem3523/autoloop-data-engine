"""CVAT Datumaro 3D 1.0 JSON, PCD/BIN point-cloud loader, and KITTI 3D label exporter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from autoloop.core.geometry import (
    box3d_cam_to_velo,
    box3d_velo_to_cam,
    identity_velo_calib,
    project_box3d_to_2d,
)
from autoloop.core.schemas import (
    Box2D,
    Calibration,
    MissingIdCandidate,
    TrackObject,
    TrackTriageItem,
)
from autoloop.data.kitti_tracking import load_velodyne_bin

_PCD_DTYPE_MAP: dict[tuple[str, int], str] = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "<i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("U", 1): "<u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
}

_CANONICAL_TO_KITTI_RAW: dict[str, str] = {
    "car": "Car",
    "pedestrian": "Pedestrian",
    "cyclist": "Cyclist",
}


def load_pcd(pcd_path: Path) -> np.ndarray:
    """Read an ASCII or uncompressed binary .pcd file as float32 array of shape (N, 4)."""
    if not pcd_path.is_file():
        raise FileNotFoundError(f"PCD file not found: {pcd_path}")
    raw_bytes = pcd_path.read_bytes()
    header_lines: list[str] = []
    offset = 0
    while offset < len(raw_bytes):
        nl = raw_bytes.find(b"\n", offset)
        if nl == -1:
            line = raw_bytes[offset:].decode("ascii", errors="replace").strip()
            offset = len(raw_bytes)
        else:
            line = raw_bytes[offset:nl].decode("ascii", errors="replace").strip()
            offset = nl + 1
        if line and not line.startswith("#"):
            header_lines.append(line)
        if line.upper().startswith("DATA "):
            break

    meta: dict[str, list[str]] = {}
    for line in header_lines:
        parts = line.split()
        if parts:
            meta[parts[0].upper()] = parts[1:]

    fields = [f.lower() for f in meta.get("FIELDS", [])]
    sizes = [int(s) for s in meta.get("SIZE", [])]
    types = [t.upper() for t in meta.get("TYPE", [])]
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    data_mode = (meta.get("DATA", ["ascii"])[0]).lower()
    points_n = int(meta.get("POINTS", ["0"])[0])

    if not {"x", "y", "z"}.issubset(set(fields)):
        raise ValueError(f"PCD header missing x/y/z fields in {pcd_path}: {fields}")

    if data_mode == "ascii":
        text = raw_bytes[offset:].decode("ascii", errors="replace").strip()
        if not text:
            return np.empty((0, 4), dtype=np.float32)
        rows = np.loadtxt(text.splitlines(), dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
        intensity = (
            rows[:, fields.index("intensity")]
            if "intensity" in fields
            else np.zeros((rows.shape[0],), dtype=np.float32)
        )
        return np.column_stack([rows[:, ix], rows[:, iy], rows[:, iz], intensity]).astype(
            np.float32
        )

    if data_mode == "binary":
        dtype_fields: list[tuple[str, str] | tuple[str, str, tuple[int, ...]]] = []
        for f, sz, tp, cnt in zip(fields, sizes, types, counts, strict=True):
            np_dt = _PCD_DTYPE_MAP.get((tp, sz))
            if np_dt is None:
                raise ValueError(f"Unsupported PCD field ({f}: {tp}/{sz}) in {pcd_path}")
            if cnt == 1:
                dtype_fields.append((f, np_dt))
            else:
                dtype_fields.append((f, np_dt, (cnt,)))
        struct_dt = np.dtype(dtype_fields)
        payload = raw_bytes[offset:]
        expected = points_n * struct_dt.itemsize
        if len(payload) < expected:
            raise ValueError(f"Truncated binary PCD payload in {pcd_path}")
        arr = np.frombuffer(payload[:expected], dtype=struct_dt)
        intensity = (
            arr["intensity"].astype(np.float32)
            if "intensity" in fields
            else np.zeros((arr.shape[0],), dtype=np.float32)
        )
        return np.column_stack(
            [
                arr["x"].astype(np.float32),
                arr["y"].astype(np.float32),
                arr["z"].astype(np.float32),
                intensity,
            ]
        )

    raise ValueError(f"Unsupported PCD DATA mode '{data_mode}' in {pcd_path}")


def load_point_cloud(path: Path) -> np.ndarray:
    """Load either KITTI Velodyne .bin or Point Cloud Data .pcd as float32 (N, 4)."""
    suffix = path.suffix.lower()
    if suffix == ".bin":
        return load_velodyne_bin(path)
    if suffix == ".pcd":
        return load_pcd(path)
    raise ValueError(f"Unsupported point cloud extension '{suffix}': {path}")


def _extract_frame_id(item_id: str, fallback_idx: int) -> int:
    matches = re.findall(r"\d+", item_id)
    return int(matches[-1]) if matches else fallback_idx


def export_datumaro_3d(
    frames_objects: dict[int, list[TrackObject]],
    output_json: Path,
    calib: Calibration | None = None,
    canonical_classes: list[str] | None = None,
    triage_by_track: dict[int, TrackTriageItem] | None = None,
    missing_candidates: list[MissingIdCandidate] | None = None,
    all_frame_ids: list[int] | None = None,
    refined_track_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Export multi-frame 3D tracks to CVAT-compatible Datumaro 3D 1.0 JSON.

    Coordinates are written in the Velodyne/LiDAR right-handed frame (+X fwd, +Y left, +Z up)
    with geometric center ``position=[x, y, z]``, ``rotation=[0, 0, yaw]``, ``scale=[l, w, h]``.
    Both top-level ``track_id`` and ``attributes.track_id`` are populated for broad CVAT compat.
    """
    eff_calib = calib or identity_velo_calib()
    classes = list(canonical_classes or ["car", "pedestrian", "cyclist"])
    for objs in frames_objects.values():
        for obj in objs:
            if obj.canonical_class not in classes:
                classes.append(obj.canonical_class)
    if missing_candidates:
        for cand in missing_candidates:
            if cand.canonical_class not in classes:
                classes.append(cand.canonical_class)
    class_to_id = {c: idx for idx, c in enumerate(classes)}

    # Collect draft boxes by frame from missing-ID candidates
    drafts_by_frame: dict[int, list[tuple[MissingIdCandidate, Any]]] = {}
    for cand in missing_candidates or []:
        for fid, box in cand.boxes_by_frame.items():
            drafts_by_frame.setdefault(fid, []).append((cand, box))

    frame_ids = sorted(
        set(all_frame_ids or []) | set(frames_objects.keys()) | set(drafts_by_frame.keys())
    )

    items: list[dict[str, Any]] = []
    ann_uid = 0
    for fid in frame_ids:
        anns: list[dict[str, Any]] = []
        for obj in frames_objects.get(fid, []):
            center_v, yaw_v, (length, width, height) = box3d_cam_to_velo(obj.box3d, eff_calib)
            tri = (triage_by_track or {}).get(obj.track_id)
            attrs: dict[str, Any] = {
                "track_id": int(obj.track_id),
                "occluded": bool(obj.occluded > 0),
                "triage_status": tri.status if tri is not None else "AUTO_OK",
                "triage_reasons": "; ".join(tri.reasons) if tri is not None else "",
                "refined": bool(refined_track_ids and obj.track_id in refined_track_ids),
            }
            if obj.score is not None:
                attrs["score"] = round(float(obj.score), 4)
            anns.append(
                {
                    "id": ann_uid,
                    "type": "cuboid_3d",
                    "label_id": class_to_id[obj.canonical_class],
                    "group": 0,
                    "track_id": int(obj.track_id),
                    "attributes": attrs,
                    "position": [round(float(v), 4) for v in center_v],
                    "rotation": [0.0, 0.0, round(float(yaw_v), 5)],
                    "scale": [round(length, 4), round(width, 4), round(height, 4)],
                }
            )
            ann_uid += 1

        for cand, draft_box in drafts_by_frame.get(fid, []):
            center_v, yaw_v, (length, width, height) = box3d_cam_to_velo(draft_box, eff_calib)
            anns.append(
                {
                    "id": ann_uid,
                    "type": "cuboid_3d",
                    "label_id": class_to_id[cand.canonical_class],
                    "group": 0,
                    "track_id": int(cand.draft_track_id),
                    "attributes": {
                        "track_id": int(cand.draft_track_id),
                        "occluded": False,
                        "triage_status": "MISSING_DRAFT",
                        "triage_reasons": (
                            f"persistent_unboxed_cluster({cand.num_frames}fr,"
                            f"{cand.mean_points:.0f}pts)"
                        ),
                        "refined": False,
                        "confidence": round(float(cand.confidence), 4),
                    },
                    "position": [round(float(v), 4) for v in center_v],
                    "rotation": [0.0, 0.0, round(float(yaw_v), 5)],
                    "scale": [round(length, 4), round(width, 4), round(height, 4)],
                }
            )
            ann_uid += 1

        items.append(
            {
                "id": f"{fid:06d}",
                "subset": "default",
                "annotations": anns,
            }
        )

    payload: dict[str, Any] = {
        "info": {
            "source": "autoloop-3d-post-prelabel",
            "coordinate_frame": "velodyne_xyz_fwd_left_up",
        },
        "categories": {
            "label": {
                "labels": [
                    {
                        "name": cls_name,
                        "parent": "",
                        "attributes": [
                            "track_id",
                            "occluded",
                            "triage_status",
                            "triage_reasons",
                            "refined",
                        ],
                    }
                    for cls_name in classes
                ]
            }
        },
        "items": items,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def import_datumaro_3d(
    json_path: Path,
    calib: Calibration | None = None,
    class_map: dict[str, str] | None = None,
    include_drafts: bool = False,
) -> dict[int, list[TrackObject]]:
    """Import CVAT Datumaro 3D 1.0 JSON into canonical KITTI-convention TrackObject frames."""
    eff_calib = calib or identity_velo_calib()
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    labels_meta = raw.get("categories", {}).get("label", {}).get("labels", [])
    id_to_label = {idx: str(entry["name"]) for idx, entry in enumerate(labels_meta)}

    frames: dict[int, list[TrackObject]] = {}
    for item_idx, item in enumerate(raw.get("items", [])):
        fid = _extract_frame_id(str(item.get("id", item_idx)), item_idx)
        for ann in item.get("annotations", []):
            if ann.get("type") not in ("cuboid_3d", "cuboid"):
                continue
            attrs = dict(ann.get("attributes") or {})
            if not include_drafts and attrs.get("triage_status") == "MISSING_DRAFT":
                continue
            raw_cls = id_to_label.get(int(ann.get("label_id", 0)), "car")
            if class_map is not None:
                canon_cls = class_map.get(raw_cls, raw_cls.lower())
            else:
                canon_cls = raw_cls.lower()
            raw_tid = ann.get("track_id", attrs.get("track_id", -1))
            track_id = int(raw_tid) if raw_tid is not None else -1

            pos = ann["position"]
            rot = ann.get("rotation", [0.0, 0.0, 0.0])
            scale = ann["scale"]
            box3d = box3d_velo_to_cam(
                center_velo=np.array([float(pos[0]), float(pos[1]), float(pos[2])]),
                yaw_velo=float(rot[2]),
                lwh=(float(scale[0]), float(scale[1]), float(scale[2])),
                calib=eff_calib,
            )
            occ = 1 if attrs.get("occluded") else 0
            score = float(attrs["score"]) if "score" in attrs else None
            box2d = project_box3d_to_2d(box3d, eff_calib, (1242, 375)) or Box2D(
                0.0, 0.0, 1.0, 1.0
            )
            frames.setdefault(fid, []).append(
                TrackObject(
                    frame_id=fid,
                    track_id=track_id,
                    raw_type=_CANONICAL_TO_KITTI_RAW.get(canon_cls, raw_cls),
                    canonical_class=canon_cls,
                    truncation=0.0,
                    occluded=occ,
                    alpha=0.0,
                    box2d=box2d,
                    box3d=box3d,
                    score=score,
                )
            )
    return frames


def export_kitti_tracking_labels(
    frames_objects: dict[int, list[TrackObject]],
    output_txt: Path,
    calib: Calibration | None = None,
    image_size: tuple[int, int] = (1242, 375),
) -> Path:
    """Write refined 3D track objects in standard KITTI Tracking label_02 format."""
    lines: list[str] = []
    for fid in sorted(frames_objects.keys()):
        for obj in sorted(frames_objects[fid], key=lambda o: o.track_id):
            b2 = obj.box2d
            if calib is not None:
                proj = project_box3d_to_2d(obj.box3d, calib, image_size)
                if proj is not None:
                    b2 = proj
            raw_type = _CANONICAL_TO_KITTI_RAW.get(obj.canonical_class, obj.raw_type)
            base = (
                f"{fid} {obj.track_id} {raw_type} "
                f"{obj.truncation:.2f} {obj.occluded} {obj.alpha:.2f} "
                f"{b2.x1:.2f} {b2.y1:.2f} {b2.x2:.2f} {b2.y2:.2f} "
                f"{obj.box3d.h:.3f} {obj.box3d.w:.3f} {obj.box3d.l:.3f} "
                f"{obj.box3d.x:.3f} {obj.box3d.y:.3f} {obj.box3d.z:.3f} "
                f"{obj.box3d.rotation_y:.4f}"
            )
            if obj.score is not None:
                base += f" {obj.score:.4f}"
            lines.append(base)
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output_txt
