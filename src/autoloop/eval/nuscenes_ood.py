"""Zero-devkit nuScenes v1.0-mini CAM_FRONT 2D OOD stress-test evaluator."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from autoloop.core.schemas import Box2D
from autoloop.data.nuscenes_adapter import (
    NUSCENES_TAXONOMY_MAP,
    classify_scene_condition,
    nusc_quat_to_rotation_matrix,
    transform_global_to_camera,
)
from autoloop.eval.slice_eval import compute_ap50
from autoloop.eval.yolo_infer import format_ultralytics_boxes, validate_model_class_names

_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9_.-]+\Z")

_CUBOID_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

# Map unified nuScenes classes into KITTI 3-class detector taxonomy for cross-dataset eval.
_NUSC_TO_KITTI_CLASS: dict[str, str] = {
    "car": "car",
    "pedestrian": "pedestrian",
    "two_wheeler": "cyclist",
}


def nuscenes_box_corners_global(
    translation: list[float],
    size_wlh: list[float],
    rotation_wxyz: list[float],
) -> np.ndarray:
    """Compute 8 global corners (8, 3) for a nuScenes box (local: +X=l, +Y=w, +Z=h)."""
    w, length, h = (float(v) for v in size_wlh)
    hl, hw, hh = length / 2.0, w / 2.0, h / 2.0
    local = np.array(
        [
            [hl, hw, -hh],
            [hl, -hw, -hh],
            [-hl, -hw, -hh],
            [-hl, hw, -hh],
            [hl, hw, hh],
            [hl, -hw, hh],
            [-hl, -hw, hh],
            [-hl, hw, hh],
        ],
        dtype=np.float64,
    )
    rot = nusc_quat_to_rotation_matrix(rotation_wxyz)
    return (rot @ local.T).T + np.asarray(translation, dtype=np.float64)


def project_corners_cam_to_box2d(
    corners_cam: np.ndarray,
    cam_intrinsic: np.ndarray,
    img_size: tuple[int, int] = (1600, 900),
    min_z_m: float = 0.1,
) -> Box2D | None:
    """Clip 8 camera-frame box corners at near plane ``z=min_z_m`` and project to 2D Box2D."""
    clipped: list[np.ndarray] = []
    for p in corners_cam:
        if p[2] >= min_z_m:
            clipped.append(p)
    for i0, i1 in _CUBOID_EDGES:
        p0, p1 = corners_cam[i0], corners_cam[i1]
        in0 = p0[2] >= min_z_m
        in1 = p1[2] >= min_z_m
        if in0 != in1:
            t = (min_z_m - p0[2]) / (p1[2] - p0[2])
            clipped.append(p0 + t * (p1 - p0))
    if not clipped:
        return None

    pts = np.vstack(clipped)
    k_mat = np.asarray(cam_intrinsic, dtype=np.float64).reshape(3, 3)
    proj = (k_mat @ pts.T).T
    valid = proj[:, 2] > 1e-6
    if not np.any(valid):
        return None
    u = proj[valid, 0] / proj[valid, 2]
    v = proj[valid, 1] / proj[valid, 2]

    w, h = img_size
    x1 = float(np.clip(np.min(u), 0.0, w))
    y1 = float(np.clip(np.min(v), 0.0, h))
    x2 = float(np.clip(np.max(u), 0.0, w))
    y2 = float(np.clip(np.max(v), 0.0, h))
    if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
        return None
    return Box2D(x1=x1, y1=y1, x2=x2, y2=y2)


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing nuScenes table: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_nuscenes_cam_front_gt(
    root_dir: Path,
    version: str = "v1.0-mini",
    min_box_height_px: float = 16.0,
    min_box_width_px: float = 12.0,
) -> list[dict[str, Any]]:
    """Build projected CAM_FRONT 2D GT frames with weather/lighting condition tags.

    Uses ``visibility != v0-40`` for evaluated GT, moves ``cycle.without_rider`` and ``v0-40``
    into ``ignore_boxes`` (IoU), and puts ``truck_bus`` into ``ioa_ignore_by_cls['car']``
    (IoA >= threshold) so detections on heavy vehicles or riderless bikes are not unfairly
    penalized against a 3-class KITTI detector (R3-03 / R3-06 / R3-07).
    """
    if not _SAFE_VERSION_RE.match(version) or ".." in version:
        raise ValueError(f"Invalid nuScenes version: {version!r}")
    root_resolved = root_dir.resolve()
    meta_dir = (root_resolved / version).resolve()
    if not meta_dir.is_relative_to(root_resolved):
        raise ValueError("Path traversal attempt blocked in nuScenes version")
    scenes = _load_json(meta_dir / "scene.json")
    samples = _load_json(meta_dir / "sample.json")
    sample_data = _load_json(meta_dir / "sample_data.json")
    sample_ann = _load_json(meta_dir / "sample_annotation.json")
    instances = _load_json(meta_dir / "instance.json")
    categories = _load_json(meta_dir / "category.json")
    visibilities = _load_json(meta_dir / "visibility.json")
    ego_poses = _load_json(meta_dir / "ego_pose.json")
    cal_sensors = _load_json(meta_dir / "calibrated_sensor.json")
    attr_path = meta_dir / "attribute.json"
    attr_by_tok = (
        {a["token"]: a.get("name", "") for a in _load_json(attr_path)}
        if attr_path.is_file()
        else {}
    )

    cat_by_tok = {c["token"]: c["name"] for c in categories}
    inst_cat = {i["token"]: cat_by_tok.get(i["category_token"], "") for i in instances}
    vis_by_tok = {v["token"]: v["level"] for v in visibilities}
    ego_by_tok = {e["token"]: e for e in ego_poses}
    cal_by_tok = {c["token"]: c for c in cal_sensors}
    scene_cond = {s["token"]: classify_scene_condition(s.get("description", "")) for s in scenes}
    sample_to_cond = {s["token"]: scene_cond.get(s["scene_token"], "day") for s in samples}

    anns_by_sample: dict[str, list[dict[str, Any]]] = {}
    for ann in sample_ann:
        anns_by_sample.setdefault(ann["sample_token"], []).append(ann)

    frames: list[dict[str, Any]] = []
    for sd in sample_data:
        if not sd.get("is_key_frame") or "CAM_FRONT/" not in sd.get("filename", ""):
            continue
        sample_tok = sd["sample_token"]
        ego = ego_by_tok.get(sd["ego_pose_token"])
        cal = cal_by_tok.get(sd["calibrated_sensor_token"])
        if ego is None or cal is None:
            continue
        img_w = int(sd.get("width") or 1600)
        img_h = int(sd.get("height") or 900)
        img_path = (root_resolved / sd["filename"]).resolve()
        if not img_path.is_relative_to(root_resolved):
            raise ValueError(f"Unsafe nuScenes image filename blocked: {sd['filename']!r}")
        condition = sample_to_cond.get(sample_tok, "day")
        k_mat = np.asarray(cal["camera_intrinsic"], dtype=np.float64)

        gt_by_cls: dict[str, list[Box2D]] = {}
        ig_by_cls: dict[str, list[Box2D]] = {}
        ioa_ig_by_cls: dict[str, list[Box2D]] = {}
        for ann in anns_by_sample.get(sample_tok, []):
            raw_cat = inst_cat.get(ann["instance_token"], "")
            unified = NUSCENES_TAXONOMY_MAP.get(raw_cat)
            if unified is None:
                continue
            corners_g = nuscenes_box_corners_global(
                ann["translation"], ann["size"], ann["rotation"]
            )
            corners_c = transform_global_to_camera(
                corners_g,
                ego["translation"],
                ego["rotation"],
                cal["translation"],
                cal["rotation"],
            )
            if float(np.max(corners_c[:, 2])) <= 0.1:
                continue
            b2d = project_corners_cam_to_box2d(corners_c, k_mat, img_size=(img_w, img_h))
            if b2d is None or b2d.height < min_box_height_px or b2d.width < min_box_width_px:
                continue

            vis_level = vis_by_tok.get(ann.get("visibility_token", ""), "v0-40")
            attrs = [attr_by_tok.get(t, "") for t in ann.get("attribute_tokens", [])]
            kitti_cls = _NUSC_TO_KITTI_CLASS.get(unified)
            if kitti_cls is None:
                # truck_bus -> IoA ignore overlapping car predictions (R3-03)
                ioa_ig_by_cls.setdefault("car", []).append(b2d)
            elif kitti_cls == "cyclist" and "cycle.without_rider" in attrs:
                # Riderless parked bicycle/motorcycle != KITTI cyclist (R3-03)
                ig_by_cls.setdefault("cyclist", []).append(b2d)
            elif vis_level == "v0-40":
                ig_by_cls.setdefault(kitti_cls, []).append(b2d)
            else:
                gt_by_cls.setdefault(kitti_cls, []).append(b2d)

        frames.append(
            {
                "sample_token": sample_tok,
                "filename": sd["filename"],
                "image_path": img_path,
                "condition": condition,
                "gt_by_cls": gt_by_cls,
                "ignore_by_cls": ig_by_cls,
                "ioa_ignore_by_cls": ioa_ig_by_cls,
            }
        )
    frames.sort(key=lambda f: f["filename"])
    return frames


def _eval_frames(
    frames: list[dict[str, Any]],
    preds_by_token: dict[str, list[dict[str, Any]]],
    classes: list[str],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    per_class: dict[str, dict[str, float | int]] = {}
    valid_aps: list[float] = []
    total_gt = 0
    total_tp = 0

    for cls_name in classes:
        gt_map: dict[tuple[str, int], list[Box2D]] = {}
        ig_map: dict[tuple[str, int], list[Box2D]] = {}
        ioa_map: dict[tuple[str, int], list[Box2D]] = {}
        pr_map: dict[tuple[str, int], list[tuple[float, Box2D]]] = {}
        for idx, fr in enumerate(frames):
            key = ("nusc", idx)
            gboxes = fr["gt_by_cls"].get(cls_name)
            if gboxes:
                gt_map[key] = gboxes
            iboxes = fr["ignore_by_cls"].get(cls_name)
            if iboxes:
                ig_map[key] = iboxes
            ioa_boxes = (fr.get("ioa_ignore_by_cls") or {}).get(cls_name)
            if ioa_boxes:
                ioa_map[key] = ioa_boxes
            for d in preds_by_token.get(fr["sample_token"], []):
                if d["canonical_class"] == cls_name:
                    x1, y1, x2, y2 = d["box2d"]
                    pr_map.setdefault(key, []).append((float(d["score"]), Box2D(x1, y1, x2, y2)))

        metrics = compute_ap50(
            gt_map,
            pr_map,
            iou_threshold=iou_threshold,
            ignore_by_key=ig_map or None,
            ioa_ignore_by_key=ioa_map or None,
        )
        per_class[cls_name] = metrics
        if int(metrics["gt_count"]) > 0:
            valid_aps.append(float(metrics["ap50"]))
            total_gt += int(metrics["gt_count"])
            total_tp += int(metrics["tp"])

    map50 = (sum(valid_aps) / len(valid_aps)) if valid_aps else 0.0
    recall = (total_tp / total_gt) if total_gt > 0 else 0.0
    return {
        "frames": len(frames),
        "gt_count": total_gt,
        "mAP50": round(map50, 4),
        "recall": round(recall, 4),
        "per_class": per_class,
    }


def evaluate_nuscenes_ood(
    root_dir: Path,
    weights_path: Path,
    canonical_classes: list[str],
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.60,
    device: str = "0",
    batch: int = 4,
    version: str = "v1.0-mini",
) -> dict[str, Any]:
    """Run a trained KITTI detector on nuScenes CAM_FRONT keyframes and score lighting/rain OOD."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    from ultralytics import YOLO

    frames = build_nuscenes_cam_front_gt(root_dir, version=version)
    existing = [fr for fr in frames if fr["image_path"].is_file()]
    if not existing:
        raise FileNotFoundError(f"No CAM_FRONT images found under {root_dir}")

    model = YOLO(str(weights_path), task="detect")
    validate_model_class_names(model, canonical_classes)
    preds_by_token: dict[str, list[dict[str, Any]]] = {}
    step = 1 if weights_path.suffix.lower() == ".onnx" else max(1, batch)
    use_dev = None if weights_path.suffix.lower() == ".onnx" else device

    for start in range(0, len(existing), step):
        chunk = existing[start : start + step]
        kwargs: dict[str, Any] = {"imgsz": imgsz, "conf": conf, "iou": iou, "verbose": False}
        if use_dev is not None:
            kwargs["device"] = use_dev
        results = model.predict([str(c["image_path"]) for c in chunk], **kwargs)
        for fr, res in zip(chunk, results, strict=True):
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                dets: list[dict[str, Any]] = []
            else:
                dets = format_ultralytics_boxes(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy(),
                    canonical_classes,
                )
            preds_by_token[fr["sample_token"]] = dets

    cond_counts = Counter(fr["condition"] for fr in existing)
    overall = _eval_frames(existing, preds_by_token, canonical_classes)
    by_condition: dict[str, Any] = {}
    for cond in sorted(cond_counts.keys()):
        sub = [fr for fr in existing if fr["condition"] == cond]
        by_condition[cond] = _eval_frames(sub, preds_by_token, canonical_classes)

    def _shared_class_delta(cond_a: str, cond_b: str) -> dict[str, Any] | None:
        info_a = by_condition.get(cond_a)
        info_b = by_condition.get(cond_b)
        if not info_a or not info_b:
            return None
        pc_a = info_a.get("per_class") or {}
        pc_b = info_b.get("per_class") or {}
        shared = [
            c
            for c in canonical_classes
            if int((pc_a.get(c) or {}).get("gt_count", 0)) > 0
            and int((pc_b.get(c) or {}).get("gt_count", 0)) > 0
        ]
        if not shared:
            return None
        per_cls = {
            c: round(float(pc_a[c]["ap50"]) - float(pc_b[c]["ap50"]), 4) for c in shared
        }
        macro_delta = round(sum(per_cls.values()) / len(shared), 4)
        return {"shared_classes": shared, "macro_delta_mAP50": macro_delta, "per_class": per_cls}

    return {
        "dataset": f"nuscenes_{version}",
        "weights": str(weights_path),
        "imgsz": imgsz,
        "min_visibility_included": "v40-60",
        "ignored_note": (
            "truck_bus IoA-ignored for car; cycle.without_rider ignored for cyclist; "
            "v0-40 ignored per class (global 6-cam visibility)"
        ),
        "overall": overall,
        "by_condition": by_condition,
        "domain_shift": {
            "night_vs_day": _shared_class_delta("night", "day"),
            "night_after_rain_vs_day": _shared_class_delta("night_after_rain", "day"),
        },
    }
