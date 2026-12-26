"""Real KITTI Tracking EDA, split balance diagnostics, and metadata-capable Auto-QC."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from autoloop.config import DatasetConfig
from autoloop.core.geometry import parse_kitti_calib
from autoloop.core.schemas import TrackObject
from autoloop.data.kitti_tracking import (
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags

_MAX_SAMPLE_FLAGS = 500


def _split_lookup(dataset_cfg: DatasetConfig) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for seq_id in dataset_cfg.sequence_split.train_pool:
        lookup[seq_id] = "train_pool"
    for seq_id in dataset_cfg.sequence_split.val:
        lookup[seq_id] = "val"
    for seq_id in dataset_cfg.sequence_split.golden_test:
        lookup[seq_id] = "golden_test"
    return lookup


def resolve_sequence_image_size(
    root_dir: Path, seq_id: str, fallback: tuple[int, int]
) -> tuple[int, int]:
    """Read actual (width, height) from the first PNG in a sequence, falling back to config."""
    img_dir = root_dir / "training" / "image_02" / seq_id
    if img_dir.is_dir():
        for png in sorted(img_dir.glob("*.png"))[:1]:
            try:
                with Image.open(png) as im:
                    w, h = im.size
                    if w > 0 and h > 0:
                        return (int(w), int(h))
            except OSError:
                continue
    return fallback


def count_sequence_frames(
    root_dir: Path, seq_id: str, frames_objects: dict[int, list[TrackObject]]
) -> int:
    """Count total frames in a sequence via oxts line count (includes empty 0-object frames)."""
    oxts_path = root_dir / "training" / "oxts" / f"{seq_id}.txt"
    if oxts_path.is_file():
        lines = [ln for ln in oxts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            return len(lines)
    if frames_objects:
        return max(frames_objects.keys()) + 1
    return 0


def _make_optional_velo_loader(velo_dir: Path):
    if not velo_dir.is_dir():
        return None

    def _loader(frame_id: int) -> np.ndarray | None:
        bin_path = velo_dir / f"{frame_id:06d}.bin"
        if not bin_path.is_file():
            return None
        return load_velodyne_bin(bin_path)

    return _loader


def run_kitti_eda(
    root_dir: Path,
    dataset_cfg: DatasetConfig,
    run_qc: bool = True,
) -> dict[str, Any]:
    """Compute per-sequence and per-split EDA metrics across all available KITTI sequences."""
    label_dir = root_dir / "training" / "label_02"
    if not label_dir.is_dir():
        raise FileNotFoundError(f"KITTI Tracking label directory not found: {label_dir}")

    seq_ids = sorted(p.stem for p in label_dir.glob("*.txt"))
    split_map = _split_lookup(dataset_cfg)
    ignore_set = set(dataset_cfg.ignore_classes)

    per_sequence: list[dict[str, Any]] = []
    split_totals: dict[str, dict[str, Any]] = {
        name: {
            "sequences": 0,
            "total_frames": 0,
            "labeled_frames": 0,
            "total_objects": 0,
            "unique_tracks": 0,
            "class_counts": {c: 0 for c in dataset_cfg.canonical_classes},
            "slice_counts": Counter(),
            "ignored_classes": Counter(),
            "qc_flag_count": 0,
            "qc_by_rule": Counter(),
        }
        for name in ("train_pool", "val", "golden_test", "unassigned")
    }

    global_ignored: Counter[str] = Counter()
    all_flags = []
    lidar_seqs_used = 0

    for seq_id in seq_ids:
        split_name = split_map.get(seq_id, "unassigned")
        label_path = label_dir / f"{seq_id}.txt"
        calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
        velo_dir = root_dir / "training" / "velodyne" / seq_id

        frames, ignored = parse_kitti_tracking_labels(
            label_path, dataset_cfg.class_map, ignore_set
        )
        total_frames = count_sequence_frames(root_dir, seq_id, frames)
        labeled_frames = len(frames)

        class_counts: Counter[str] = Counter()
        slice_counts: Counter[str] = Counter()
        track_ids: set[int] = set()
        total_objects = 0

        for objs in frames.values():
            for obj in objs:
                total_objects += 1
                class_counts[obj.canonical_class] += 1
                if obj.track_id >= 0:
                    track_ids.add(obj.track_id)
                tag = tag_object_slices(obj, dataset_cfg.slices)
                slice_counts[tag.difficulty] += 1
                if tag.is_occluded:
                    slice_counts["occluded"] += 1
                if tag.is_truncated:
                    slice_counts["truncated"] += 1
                if tag.is_far:
                    slice_counts["far"] += 1
                if tag.is_small:
                    slice_counts["small"] += 1

        qc_summary: dict[str, dict[str, int]] = {"by_rule": {}, "by_severity": {}}
        seq_flag_count = 0
        if run_qc and calib_path.is_file():
            calib = parse_kitti_calib(calib_path)
            velo_loader = _make_optional_velo_loader(velo_dir)
            if velo_loader is not None:
                lidar_seqs_used += 1
            img_size = resolve_sequence_image_size(root_dir, seq_id, dataset_cfg.image_size)
            flags = run_sequence_qc(
                seq_id=seq_id,
                frames_objects=frames,
                calib=calib,
                velodyne_loader=velo_loader,
                dataset_cfg=dataset_cfg,
                image_size=img_size,
            )
            seq_flag_count = len(flags)
            qc_summary = summarize_qc_flags(flags)
            all_flags.extend(flags)

        global_ignored.update(ignored)
        per_sequence.append(
            {
                "seq_id": seq_id,
                "split": split_name,
                "total_frames": total_frames,
                "labeled_frames": labeled_frames,
                "total_objects": total_objects,
                "unique_tracks": len(track_ids),
                "class_counts": {
                    c: int(class_counts.get(c, 0)) for c in dataset_cfg.canonical_classes
                },
                "slice_counts": dict(sorted(slice_counts.items())),
                "ignored_classes": dict(sorted(ignored.items())),
                "qc_flag_count": seq_flag_count,
                "qc_by_rule": qc_summary["by_rule"],
            }
        )

        bucket = split_totals[split_name]
        bucket["sequences"] += 1
        bucket["total_frames"] += total_frames
        bucket["labeled_frames"] += labeled_frames
        bucket["total_objects"] += total_objects
        bucket["unique_tracks"] += len(track_ids)
        for cls_name in dataset_cfg.canonical_classes:
            bucket["class_counts"][cls_name] += int(class_counts.get(cls_name, 0))
        bucket["slice_counts"].update(slice_counts)
        bucket["ignored_classes"].update(ignored)
        bucket["qc_flag_count"] += seq_flag_count
        bucket["qc_by_rule"].update(qc_summary["by_rule"])

    grand_frames = sum(split_totals[k]["total_frames"] for k in split_totals)
    grand_objects = sum(split_totals[k]["total_objects"] for k in split_totals)
    grand_tracks = sum(split_totals[k]["unique_tracks"] for k in split_totals)

    by_split: dict[str, dict[str, Any]] = {}
    balance_warnings: list[str] = []
    for name in ("train_pool", "val", "golden_test", "unassigned"):
        b = split_totals[name]
        if name == "unassigned" and b["sequences"] == 0:
            continue
        frame_share = (b["total_frames"] / grand_frames) if grand_frames > 0 else 0.0
        obj_share = (b["total_objects"] / grand_objects) if grand_objects > 0 else 0.0
        by_split[name] = {
            "sequences": b["sequences"],
            "total_frames": b["total_frames"],
            "frame_share_pct": round(frame_share * 100.0, 2),
            "labeled_frames": b["labeled_frames"],
            "total_objects": b["total_objects"],
            "object_share_pct": round(obj_share * 100.0, 2),
            "unique_tracks": b["unique_tracks"],
            "class_counts": b["class_counts"],
            "slice_counts": dict(sorted(b["slice_counts"].items())),
            "ignored_classes": dict(sorted(b["ignored_classes"].items())),
            "qc_flag_count": b["qc_flag_count"],
            "qc_by_rule": dict(sorted(b["qc_by_rule"].items())),
        }
        if name in ("train_pool", "val", "golden_test"):
            for cls_name, cnt in b["class_counts"].items():
                if cnt == 0:
                    balance_warnings.append(
                        f"Split '{name}' has 0 objects for canonical class '{cls_name}'."
                    )
            if name in ("val", "golden_test") and grand_frames > 0 and frame_share < 0.05:
                balance_warnings.append(
                    f"Split '{name}' has only {frame_share:.1%} of frames (< 5% threshold)."
                )

    # Class-share skew warnings comparing val/golden_test against train_pool (ADR-010)
    train_b = split_totals["train_pool"]
    train_obj_total = train_b["total_objects"]
    if train_obj_total > 0:
        for eval_split in ("val", "golden_test"):
            eb = split_totals[eval_split]
            eb_total = eb["total_objects"]
            if eb_total == 0:
                continue
            for cls_name in dataset_cfg.canonical_classes:
                p_train = train_b["class_counts"][cls_name] / train_obj_total
                p_eval = eb["class_counts"][cls_name] / eb_total
                if p_eval == 0.0:
                    continue  # already reported by zero-object check above (R2-15)
                diff = abs(p_eval - p_train)
                if p_train == 0.0:
                    balance_warnings.append(
                        f"Class-share skew on '{eval_split}' for '{cls_name}': "
                        f"{p_eval:.1%} vs train_pool 0.0% (absent in train_pool)."
                    )
                    continue
                ratio = p_eval / p_train
                if diff > 0.15 or ratio > 2.0 or ratio < 0.5:
                    balance_warnings.append(
                        f"Class-share skew on '{eval_split}' for '{cls_name}': "
                        f"{p_eval:.1%} vs train_pool {p_train:.1%} "
                        f"(Δ={p_eval - p_train:+.1%}, {ratio:.2f}×)."
                    )

    qc_overall = summarize_qc_flags(all_flags)
    return {
        "root_dir": str(root_dir),
        "qc_enabled": run_qc,
        "qc_mode": (
            "full_lidar_and_metadata"
            if lidar_seqs_used == len(seq_ids) and seq_ids
            else "partial_lidar"
            if lidar_seqs_used > 0
            else "metadata_only"
        ),
        "totals": {
            "sequences": len(seq_ids),
            "total_frames": grand_frames,
            "total_objects": grand_objects,
            "unique_tracks": grand_tracks,
            "qc_flags": len(all_flags),
            "ignored_classes": dict(sorted(global_ignored.items())),
        },
        "by_split": by_split,
        "balance_warnings": balance_warnings,
        "qc_summary": qc_overall,
        "qc_flags_truncated": len(all_flags) > _MAX_SAMPLE_FLAGS,
        "qc_flags_sample": [f.__dict__ for f in all_flags[:_MAX_SAMPLE_FLAGS]],
        "sequences": per_sequence,
    }
