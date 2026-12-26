"""Zero-devkit nuScenes v1.0-mini downloader, OOD lighting/weather parser, and CAM projector."""

from __future__ import annotations

import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from autoloop.data.download_kitti import download_file_parallel

NUSCENES_MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"

NUSCENES_TAXONOMY_MAP: dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.emergency.police": "car",
    "vehicle.truck": "truck_bus",
    "vehicle.bus.bendy": "truck_bus",
    "vehicle.bus.rigid": "truck_bus",
    "vehicle.construction": "truck_bus",
    "vehicle.trailer": "truck_bus",
    "vehicle.motorcycle": "two_wheeler",
    "vehicle.bicycle": "two_wheeler",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
}


def nusc_quat_to_rotation_matrix(quat_wxyz: list[float] | np.ndarray) -> np.ndarray:
    """Convert nuScenes [w, x, y, z] quaternion to a (3, 3) rotation matrix."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    # Explicitly reorder to SciPy [x, y, z, w] convention for cross-version safety.
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def transform_global_to_camera(
    points_global: np.ndarray,
    ego_translation: list[float],
    ego_rotation_wxyz: list[float],
    cam_translation: list[float],
    cam_rotation_wxyz: list[float],
) -> np.ndarray:
    """Transform (N, 3) global coordinates into nuScenes camera coordinates via ego & sensor."""
    pts = np.asarray(points_global, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)

    # Global -> Ego frame: R_ego^T @ (p_global - t_ego)
    r_ego = nusc_quat_to_rotation_matrix(ego_rotation_wxyz)
    t_ego = np.asarray(ego_translation, dtype=np.float64)
    pts_ego = (r_ego.T @ (pts - t_ego).T).T

    # Ego -> Camera frame: R_cam^T @ (p_ego - t_cam)
    r_cam = nusc_quat_to_rotation_matrix(cam_rotation_wxyz)
    t_cam = np.asarray(cam_translation, dtype=np.float64)
    return (r_cam.T @ (pts_ego - t_cam).T).T


def classify_scene_condition(description: str) -> str:
    """Classify a nuScenes scene description into day, night, or night_after_rain."""
    low = description.lower()
    is_night = "night" in low
    is_rain = "rain" in low or "wet" in low or "after rain" in low
    if is_night and is_rain:
        return "night_after_rain"
    if is_night:
        return "night"
    if is_rain:
        return "day_rain"
    return "day"


def safe_extract_tar_gz(archive_path: Path, target_dir: Path) -> int:
    """Safely extract a .tar.gz archive blocking TarSlip, symlinks, hardlinks, and device nodes."""
    target_root = target_dir.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"TarSlip unsafe entry type blocked: {member.name!r}")
            member_path = (target_root / member.name).resolve()
            if not member_path.is_relative_to(target_root):
                raise ValueError(f"TarSlip path traversal blocked: {member.name!r}")
        for member in members:
            tf.extract(member, path=target_root, filter="data")
            extracted += 1
    return extracted


def download_nuscenes_mini(
    root_dir: Path,
    connections: int = 8,
    extract: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download and safely extract official nuScenes v1.0-mini (~3.88 GB, no login required)."""
    archive_dir = root_dir / "_archives"
    archive_path = archive_dir / "v1.0-mini.tgz"
    if dry_run:
        return {
            "url": NUSCENES_MINI_URL,
            "archive_path": str(archive_path),
            "status": "planned",
        }
    download_file_parallel(NUSCENES_MINI_URL, archive_path, connections=connections)
    status = "downloaded"
    members_extracted = 0
    if extract:
        members_extracted = safe_extract_tar_gz(archive_path, root_dir)
        status = "extracted"
    return {
        "url": NUSCENES_MINI_URL,
        "archive_path": str(archive_path),
        "status": status,
        "members_extracted": members_extracted,
    }


def _load_table(meta_dir: Path, name: str) -> list[dict[str, Any]]:
    path = meta_dir / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing nuScenes table: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def run_nuscenes_eda(root_dir: Path, version: str = "v1.0-mini") -> dict[str, Any]:
    """Run zero-devkit EDA across nuScenes scenes, conditions, and unified two-wheeler taxonomy."""
    meta_dir = root_dir / version
    scenes = _load_table(meta_dir, "scene")
    samples = _load_table(meta_dir, "sample")
    annotations = _load_table(meta_dir, "sample_annotation")
    instances = _load_table(meta_dir, "instance")
    categories = _load_table(meta_dir, "category")
    visibilities = _load_table(meta_dir, "visibility")

    cat_by_token = {c["token"]: c["name"] for c in categories}
    inst_cat = {i["token"]: cat_by_token.get(i["category_token"], "unknown") for i in instances}
    vis_by_token = {v["token"]: v["level"] for v in visibilities}
    scene_by_token = {s["token"]: s for s in scenes}
    sample_scene = {s["token"]: s["scene_token"] for s in samples}

    scene_conditions: dict[str, str] = {}
    scenes_by_cond: Counter[str] = Counter()
    scene_rows: list[dict[str, Any]] = []
    for s in scenes:
        cond = classify_scene_condition(s.get("description", ""))
        scene_conditions[s["token"]] = cond
        scenes_by_cond[cond] += 1
        scene_rows.append(
            {
                "name": s["name"],
                "condition": cond,
                "nbr_samples": s["nbr_samples"],
                "description": s.get("description", ""),
            }
        )

    samples_by_cond: Counter[str] = Counter()
    for samp in samples:
        cond = scene_conditions.get(samp["scene_token"], "unknown")
        samples_by_cond[cond] += 1

    class_counts: Counter[str] = Counter()
    vis_counts: Counter[str] = Counter()
    by_cond_classes: dict[str, Counter[str]] = {}
    ignored_counts: Counter[str] = Counter()
    cam_front_sample_count = 0

    for ann in annotations:
        stoken = sample_scene.get(ann["sample_token"])
        cond = scene_conditions.get(stoken, "unknown") if stoken else "unknown"
        raw_cat = inst_cat.get(ann["instance_token"], "unknown")
        unified = NUSCENES_TAXONOMY_MAP.get(raw_cat)
        if unified is None:
            ignored_counts[raw_cat] += 1
            continue
        class_counts[unified] += 1
        by_cond_classes.setdefault(cond, Counter())[unified] += 1
        vis_counts[vis_by_token.get(ann.get("visibility_token", ""), "unknown")] += 1

    # Count CAM_FRONT sample_data presence for quick verification
    sample_data_path = meta_dir / "sample_data.json"
    if sample_data_path.is_file():
        sdata = json.loads(sample_data_path.read_text(encoding="utf-8"))
        cam_front_sample_count = sum(
            1
            for sd in sdata
            if sd.get("is_key_frame") and "CAM_FRONT/" in sd.get("filename", "")
        )

    total_mapped = sum(class_counts.values())
    two_wheeler_share = (
        round(class_counts["two_wheeler"] / total_mapped * 100.0, 2) if total_mapped else 0.0
    )

    return {
        "dataset": f"nuscenes_{version}",
        "root_dir": str(root_dir),
        "totals": {
            "scenes": len(scenes),
            "samples": len(samples),
            "cam_front_keyframes": cam_front_sample_count,
            "mapped_objects": total_mapped,
            "two_wheeler_share_pct": two_wheeler_share,
            "ignored_objects": sum(ignored_counts.values()),
        },
        "scenes_by_condition": dict(sorted(scenes_by_cond.items())),
        "samples_by_condition": dict(sorted(samples_by_cond.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "by_condition": {
            cond: dict(sorted(cnt.items())) for cond, cnt in sorted(by_cond_classes.items())
        },
        "visibility_counts": dict(sorted(vis_counts.items())),
        "ignored_categories": dict(sorted(ignored_counts.items())),
        "scenes": scene_rows,
        "ood_slices": {
            "night_scenes": [
                s["name"]
                for s in scene_rows
                if s["condition"] in ("night", "night_after_rain")
            ],
            "night_samples": sum(
                v for k, v in samples_by_cond.items() if k in ("night", "night_after_rain")
            ),
            "total_scenes_checked": len(scene_by_token),
        },
    }
