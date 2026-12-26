"""Deterministic Ultralytics YOLO dataset exporter with strict sequence-level split lock."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml

from autoloop.config import ActiveLearningConfig, DatasetConfig, compute_dict_sha256
from autoloop.core.schemas import Box2D
from autoloop.core.splits import select_diverse_frames, validate_sequence_split
from autoloop.data.eda import count_sequence_frames, resolve_sequence_image_size
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels


def box2d_to_yolo_norm(box: Box2D, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Clip a 2D pixel box to image bounds and convert to normalized YOLO (cx, cy, w, h)."""
    if not all(math.isfinite(v) for v in (box.x1, box.y1, box.x2, box.y2)):
        return (0.0, 0.0, 0.0, 0.0)
    x1 = max(0.0, min(float(img_w), box.x1))
    y1 = max(0.0, min(float(img_h), box.y1))
    x2 = max(0.0, min(float(img_w), box.x2))
    y2 = max(0.0, min(float(img_h), box.y2))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return (
        min(1.0, max(0.0, cx / img_w)),
        min(1.0, max(0.0, cy / img_h)),
        min(1.0, max(0.0, w / img_w)),
        min(1.0, max(0.0, h / img_h)),
    )


def _allocate_counts_proportionally(
    seq_frame_counts: dict[str, int], target_total: int
) -> dict[str, int]:
    """Allocate target frame budget across sequences proportionally (at least 1 if possible)."""
    total_avail = sum(seq_frame_counts.values())
    if target_total >= total_avail:
        return dict(seq_frame_counts)

    alloc: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for seq_id in sorted(seq_frame_counts.keys()):
        avail = seq_frame_counts[seq_id]
        exact = (avail / total_avail) * target_total
        base = min(avail, int(exact))
        alloc[seq_id] = base
        assigned += base
        remainders.append((exact - base, seq_id))

    for _, seq_id in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if assigned >= target_total:
            break
        if alloc[seq_id] < seq_frame_counts[seq_id]:
            alloc[seq_id] += 1
            assigned += 1
    return alloc


def export_yolo_dataset(
    root_dir: Path,
    output_dir: Path,
    dataset_cfg: DatasetConfig,
    al_cfg: ActiveLearningConfig,
    pool_fraction: float = 0.10,
    strategy: Literal["seed_diverse", "random"] = "seed_diverse",
    labels_only: bool = True,
) -> dict[str, Any]:
    """Export KITTI Tracking sequences into Ultralytics YOLO format.

    Enforces strict sequence-level split isolation across ``train_pool`` (subsampled to
    ``pool_fraction``), ``val`` (full), and ``golden_test`` (full).
    """
    if not (0.0 < pool_fraction <= 1.0):
        raise ValueError(f"pool_fraction must be in (0, 1], got {pool_fraction}")
    validate_sequence_split(dataset_cfg.sequence_split)

    class_to_id = {cls_name: idx for idx, cls_name in enumerate(dataset_cfg.canonical_classes)}
    ignore_set = set(dataset_cfg.ignore_classes)
    img_w, img_h = dataset_cfg.image_size

    split_specs = [
        ("train", dataset_cfg.sequence_split.train_pool),
        ("val", dataset_cfg.sequence_split.val),
        ("golden_test", dataset_cfg.sequence_split.golden_test),
    ]

    # Pre-load labels for all sequences present on disk
    loaded_frames: dict[str, dict[int, list]] = {}
    seq_total_frames: dict[str, int] = {}
    label_dir = root_dir / "training" / "label_02"
    for _, seqs in split_specs:
        for seq_id in seqs:
            lbl_path = label_dir / f"{seq_id}.txt"
            if not lbl_path.is_file():
                continue
            frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
            loaded_frames[seq_id] = frames
            seq_total_frames[seq_id] = count_sequence_frames(root_dir, seq_id, frames)

    train_available = {
        s: seq_total_frames[s]
        for s in dataset_cfg.sequence_split.train_pool
        if s in seq_total_frames
    }
    if not train_available:
        raise FileNotFoundError(f"No train_pool sequences found under {label_dir}")

    target_train = max(1, round(sum(train_available.values()) * pool_fraction))
    train_alloc = _allocate_counts_proportionally(train_available, target_train)
    stride = al_cfg.temporal_min_stride_frames if strategy == "seed_diverse" else 1

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_by_split: dict[str, dict[str, list[int]]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    for out_split, seqs in split_specs:
        lbl_out_dir = output_dir / "labels" / out_split
        img_out_dir = output_dir / "images" / out_split
        if lbl_out_dir.is_dir():
            shutil.rmtree(lbl_out_dir)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        if not labels_only:
            if img_out_dir.is_dir():
                shutil.rmtree(img_out_dir)
            img_out_dir.mkdir(parents=True, exist_ok=True)

        selected_by_split[out_split] = {}
        class_counts: Counter[str] = Counter()
        frames_written = 0
        images_copied = 0
        boxes_written = 0

        for seq_id in sorted(seqs):
            if seq_id not in loaded_frames:
                continue
            seq_img_w, seq_img_h = resolve_sequence_image_size(root_dir, seq_id, (img_w, img_h))
            all_fids = list(range(seq_total_frames[seq_id]))
            if out_split == "train":
                k = train_alloc[seq_id]
                seed_val = al_cfg.seed + int(seq_id)
                chosen = select_diverse_frames(
                    all_fids, scores=None, k=k, min_stride=stride, seed=seed_val
                )
            else:
                chosen = all_fids

            frames_map = loaded_frames[seq_id]
            img_src_dir = root_dir / "training" / "image_02" / seq_id
            written_fids: list[int] = []

            for fid in chosen:
                stem = f"{seq_id}_{fid:06d}"
                src_img = img_src_dir / f"{fid:06d}.png"
                if not labels_only and not src_img.is_file():
                    continue
                lines: list[str] = []
                for obj in frames_map.get(fid, []):
                    cx, cy, w, h = box2d_to_yolo_norm(obj.box2d, seq_img_w, seq_img_h)
                    if w <= 0.0 or h <= 0.0:
                        continue
                    cid = class_to_id[obj.canonical_class]
                    lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    class_counts[obj.canonical_class] += 1
                    boxes_written += 1

                (lbl_out_dir / f"{stem}.txt").write_text(
                    ("\n".join(lines) + "\n") if lines else "",
                    encoding="utf-8",
                )
                frames_written += 1
                written_fids.append(fid)

                if not labels_only:
                    shutil.copy2(src_img, img_out_dir / f"{stem}.png")
                    images_copied += 1

            selected_by_split[out_split][seq_id] = written_fids

        split_stats[out_split] = {
            "sequences": sorted(selected_by_split[out_split].keys()),
            "frames": frames_written,
            "images_copied": images_copied,
            "boxes": boxes_written,
            "class_counts": {c: int(class_counts.get(c, 0)) for c in dataset_cfg.canonical_classes},
        }

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/golden_test",
        "names": {idx: name for idx, name in enumerate(dataset_cfg.canonical_classes)},
    }
    data_yaml_path = output_dir / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    selection_sha256 = compute_dict_sha256(selected_by_split)
    manifest: dict[str, Any] = {
        "dataset_name": dataset_cfg.dataset_name,
        "output_dir": str(output_dir),
        "data_yaml": str(data_yaml_path),
        "pool_fraction": pool_fraction,
        "strategy": strategy,
        "labels_only": labels_only,
        "seed": al_cfg.seed,
        "temporal_min_stride_frames": stride,
        "selection_sha256": selection_sha256,
        "splits": split_stats,
        "selected_frames": selected_by_split,
    }
    manifest_path = output_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
