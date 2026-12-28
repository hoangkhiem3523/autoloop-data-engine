"""Sequence-isolated KITTI Tracking -> KITTI Object 3D exporter for PointPillars."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from autoloop.config import DatasetConfig, compute_dict_sha256
from autoloop.core.splits import select_diverse_frames, validate_sequence_split
from autoloop.data.eda import count_sequence_frames
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels
from autoloop.data.yolo_export import _allocate_counts_proportionally


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _format_tracking_labels_as_object15(
    label_path: Path,
    allowed_raw_types: set[str],
) -> dict[int, list[str]]:
    """Convert KITTI Tracking 17-column labels into KITTI Object 15-column per-frame lines."""
    by_frame: dict[int, list[str]] = {}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 17:
            continue
        frame_id = int(parts[0])
        raw_type = parts[2]
        if raw_type not in allowed_raw_types:
            continue
        # Drop frame_id (0) and track_id (1) -> exact 15-column KITTI Object format
        obj_cols = parts[2:17]
        by_frame.setdefault(frame_id, []).append(" ".join(obj_cols))
    return by_frame


def export_kitti3d_dataset(
    root_dir: Path,
    output_dir: Path,
    dataset_cfg: DatasetConfig,
    pool_fraction: float = 0.10,
    min_stride: int = 5,
    seed: int = 42,
    labels_only: bool = True,
) -> dict[str, Any]:
    """Export sequence-isolated KITTI Tracking frames into KITTI Object 3D layout.

    Writes:
        - ``ImageSets/{train,val,test}.txt``
        - ``training/label_2/<sample_id>.txt`` (15-column KITTI Object format)
        - optional ``training/{calib,velodyne,image_2}/<sample_id>.*`` when ``labels_only=False``
        - ``sample_map.json`` linking 6-digit sample IDs to ``(seq_id, frame_id, split)``
        - ``export_manifest_3d.json`` with ``selection_sha256``
    """
    if not (0.0 < pool_fraction <= 1.0):
        raise ValueError(f"pool_fraction must be in (0, 1], got {pool_fraction}")
    validate_sequence_split(dataset_cfg.sequence_split)

    label_dir = root_dir / "training" / "label_02"
    ignore_set = set(dataset_cfg.ignore_classes)
    allowed_raw = set(dataset_cfg.class_map.keys()) | {"DontCare"}

    split_specs = [
        ("train", dataset_cfg.sequence_split.train_pool),
        ("val", dataset_cfg.sequence_split.val),
        ("test", dataset_cfg.sequence_split.golden_test),
    ]

    loaded_frames: dict[str, dict[int, list]] = {}
    seq_total_frames: dict[str, int] = {}
    raw_obj15: dict[str, dict[int, list[str]]] = {}

    for _, seqs in split_specs:
        for seq_id in seqs:
            lbl_path = label_dir / f"{seq_id}.txt"
            if not lbl_path.is_file():
                continue
            frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
            loaded_frames[seq_id] = frames
            seq_total_frames[seq_id] = count_sequence_frames(root_dir, seq_id, frames)
            raw_obj15[seq_id] = _format_tracking_labels_as_object15(lbl_path, allowed_raw)

    train_avail = {
        s: seq_total_frames[s]
        for s in dataset_cfg.sequence_split.train_pool
        if s in seq_total_frames
    }
    if not train_avail:
        raise FileNotFoundError(f"No train_pool sequences found under {label_dir}")

    target_train = max(1, round(sum(train_avail.values()) * pool_fraction))
    train_alloc = _allocate_counts_proportionally(train_avail, target_train)

    imagesets_dir = output_dir / "ImageSets"
    out_lbl_dir = output_dir / "training" / "label_2"
    imagesets_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    sample_map: dict[str, dict[str, Any]] = {}
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_counts: dict[str, dict[str, int]] = {}
    selected_records: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}, "test": {}}

    for split_name, seqs in split_specs:
        obj_counter: Counter[str] = Counter()
        for seq_id in sorted(seqs):
            if seq_id not in seq_total_frames:
                continue
            all_fids = list(range(seq_total_frames[seq_id]))
            if split_name == "train":
                chosen = select_diverse_frames(
                    all_fids,
                    scores=None,
                    k=train_alloc[seq_id],
                    min_stride=min_stride,
                    seed=seed + int(seq_id),
                )
            else:
                chosen = all_fids
            selected_records[split_name][seq_id] = chosen

            for fid in chosen:
                sid = f"{sample_idx:06d}"
                sample_idx += 1
                split_ids[split_name].append(sid)
                sample_map[sid] = {"seq_id": seq_id, "frame_id": fid, "split": split_name}

                lines = raw_obj15[seq_id].get(fid, [])
                (out_lbl_dir / f"{sid}.txt").write_text("\n".join(lines), encoding="utf-8")
                for ln in lines:
                    obj_counter[ln.split()[0]] += 1

                if not labels_only:
                    calib_src = root_dir / "training" / "calib" / f"{seq_id}.txt"
                    velo_src = root_dir / "training" / "velodyne" / seq_id / f"{fid:06d}.bin"
                    img_src = root_dir / "training" / "image_02" / seq_id / f"{fid:06d}.png"
                    if calib_src.is_file():
                        _link_or_copy(calib_src, output_dir / "training" / "calib" / f"{sid}.txt")
                    if velo_src.is_file():
                        _link_or_copy(
                            velo_src, output_dir / "training" / "velodyne" / f"{sid}.bin"
                        )
                    if img_src.is_file():
                        _link_or_copy(img_src, output_dir / "training" / "image_2" / f"{sid}.png")

        split_counts[split_name] = {
            "frames": len(split_ids[split_name]),
            "objects": sum(v for k, v in obj_counter.items() if k != "DontCare"),
            "dontcare": obj_counter.get("DontCare", 0),
        }
        (imagesets_dir / f"{split_name}.txt").write_text(
            "\n".join(split_ids[split_name]) + ("\n" if split_ids[split_name] else ""),
            encoding="utf-8",
        )

    (output_dir / "sample_map.json").write_text(
        json.dumps(sample_map, indent=2), encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        "format": "kitti_object_3d",
        "pool_fraction": pool_fraction,
        "min_stride": min_stride,
        "seed": seed,
        "labels_only": labels_only,
        "splits": split_counts,
        "selection_sha256": compute_dict_sha256(selected_records),
    }
    (output_dir / "export_manifest_3d.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
