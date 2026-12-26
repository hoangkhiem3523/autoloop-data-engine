"""Active Learning round builder with replay mix, human review overrides, and zero-leak."""

from __future__ import annotations

import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml

from autoloop.config import ActiveLearningConfig, DatasetConfig, compute_dict_sha256
from autoloop.core.schemas import Box2D
from autoloop.core.splits import validate_sequence_split
from autoloop.data.eda import count_sequence_frames, resolve_sequence_image_size
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels
from autoloop.data.yolo_export import box2d_to_yolo_norm
from autoloop.review.store import BoxOverrideItem, ReviewDecision, load_review_decisions


def _assert_train_pool_only(seq_id: str, forbidden: set[str], context: str) -> None:
    if seq_id in forbidden:
        raise ValueError(
            f"DATA LEAKAGE BLOCKED in {context}: sequence '{seq_id}' belongs to val/golden_test."
        )


def _format_boxes_override(
    boxes_override: list[BoxOverrideItem] | list[dict[str, Any]],
    class_to_id: dict[str, int],
    img_w: int,
    img_h: int,
) -> tuple[list[str], Counter[str]]:
    lines: list[str] = []
    counts: Counter[str] = Counter()
    for raw in boxes_override:
        if isinstance(raw, BoxOverrideItem):
            cls_name = raw.canonical_class
            coords = raw.box2d
        elif isinstance(raw, dict):
            cls_name = str(raw.get("canonical_class", ""))
            coords_raw = raw.get("box2d")
            if not isinstance(coords_raw, (list, tuple)) or len(coords_raw) != 4:
                continue
            coords = (
                float(coords_raw[0]),
                float(coords_raw[1]),
                float(coords_raw[2]),
                float(coords_raw[3]),
            )
        else:
            continue

        if cls_name not in class_to_id:
            continue
        if not all(math.isfinite(float(v)) for v in coords):
            continue
        b = Box2D(
            x1=float(coords[0]), y1=float(coords[1]), x2=float(coords[2]), y2=float(coords[3])
        )
        cx, cy, w, h = box2d_to_yolo_norm(b, img_w, img_h)
        if w <= 0.0 or h <= 0.0:
            continue
        lines.append(f"{class_to_id[cls_name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        counts[cls_name] += 1
    return lines, counts


def build_active_learning_round(
    root_dir: Path,
    prev_manifest_path: Path,
    output_dir: Path,
    dataset_cfg: DatasetConfig,
    al_cfg: ActiveLearningConfig,
    round_id: str,
    target_pool_fraction: float,
    strategy: Literal["al", "random"] = "al",
    mining_queue_path: Path | None = None,
    reviews_dir: Path | None = None,
    labels_only: bool = True,
) -> dict[str, Any]:
    """Build the next YOLO training round merging prior Gold GT replay with new frames."""
    if not (0.0 < target_pool_fraction <= 1.0):
        raise ValueError(f"target_pool_fraction must be in (0, 1], got {target_pool_fraction}")
    if strategy not in ("al", "random"):
        raise ValueError(f"strategy must be 'al' or 'random', got {strategy!r}")

    validate_sequence_split(dataset_cfg.sequence_split)
    forbidden = set(dataset_cfg.sequence_split.val) | set(dataset_cfg.sequence_split.golden_test)
    class_to_id = {cls_name: idx for idx, cls_name in enumerate(dataset_cfg.canonical_classes)}
    ignore_set = set(dataset_cfg.ignore_classes)
    default_img_size = dataset_cfg.image_size

    prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
    prev_train_map: dict[str, list[int]] = prev_manifest.get("selected_frames", {}).get("train", {})
    prev_train_set: set[tuple[str, int]] = set()
    for seq_id, fids in prev_train_map.items():
        _assert_train_pool_only(seq_id, forbidden, "prev_manifest")
        for fid in fids:
            prev_train_set.add((seq_id, int(fid)))

    # Cumulative review ledger merge across prior rounds + current round (RT-08)
    prev_round_ids = [str(r) for r in prev_manifest.get("review_round_ids", []) if str(r)]
    review_round_ids = list(dict.fromkeys([*prev_round_ids, round_id]))
    decisions: dict[tuple[str, int], ReviewDecision] = {}
    if reviews_dir is not None:
        for rid in review_round_ids:
            decisions.update(load_review_decisions(reviews_dir, rid))
    rejected_keys = {k for k, d in decisions.items() if d.decision == "reject"}

    # Load all available sequences on disk
    label_dir = root_dir / "training" / "label_02"
    loaded_frames: dict[str, dict[int, list]] = {}
    seq_total_frames: dict[str, int] = {}
    all_target_seqs = (
        dataset_cfg.sequence_split.train_pool
        + dataset_cfg.sequence_split.val
        + dataset_cfg.sequence_split.golden_test
    )
    for seq_id in all_target_seqs:
        lbl_path = label_dir / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
        loaded_frames[seq_id] = frames
        seq_total_frames[seq_id] = count_sequence_frames(root_dir, seq_id, frames)

    pool_seqs = [s for s in dataset_cfg.sequence_split.train_pool if s in seq_total_frames]
    if not pool_seqs:
        raise FileNotFoundError(f"No train_pool sequences found under {label_dir}")

    # Apply replay mix ratio to prior Gold GT and purge rejected frames (RT-08 + RT-15)
    eligible_prev = sorted(prev_train_set - rejected_keys)
    if al_cfg.replay_mix_ratio >= 1.0:
        replay_keys = set(eligible_prev)
    else:
        replay_rng = random.Random(al_cfg.seed)
        replay_n = round(len(eligible_prev) * al_cfg.replay_mix_ratio)
        replay_keys = set(replay_rng.sample(eligible_prev, replay_n)) if replay_n > 0 else set()

    total_pool_frames = sum(seq_total_frames[s] for s in pool_seqs)
    target_total = max(len(replay_keys), round(total_pool_frames * target_pool_fraction))
    delta_k = max(0, target_total - len(replay_keys))
    min_stride = al_cfg.temporal_min_stride_frames

    # Build ordered candidate stream strictly from train_pool
    ordered_candidates: list[tuple[str, int]] = []
    if strategy == "al":
        if mining_queue_path is None or not mining_queue_path.is_file():
            raise FileNotFoundError("strategy='al' requires an existing mining_queue_path")
        queue_payload = json.loads(mining_queue_path.read_text(encoding="utf-8"))
        for item in queue_payload.get("queue", []):
            seq_id = str(item["seq_id"])
            fid = int(item["frame_id"])
            _assert_train_pool_only(seq_id, forbidden, "mining_queue")
            if seq_id in loaded_frames and 0 <= fid < seq_total_frames[seq_id]:
                ordered_candidates.append((seq_id, fid))
    else:
        rng = random.Random(al_cfg.seed + len(prev_train_set))
        for seq_id in sorted(pool_seqs):
            for fid in range(seq_total_frames[seq_id]):
                ordered_candidates.append((seq_id, fid))
        rng.shuffle(ordered_candidates)

    chosen_by_seq: dict[str, list[int]] = {}
    for seq_id, fid in replay_keys:
        chosen_by_seq.setdefault(seq_id, []).append(fid)

    newly_added: list[tuple[str, int]] = []
    leftover: list[tuple[str, int]] = []
    seen_candidates: set[tuple[str, int]] = set()
    for key in ordered_candidates:
        if len(newly_added) >= delta_k:
            break
        if key in prev_train_set or key in rejected_keys or key in seen_candidates:
            continue
        seen_candidates.add(key)
        seq_id, fid = key
        seq_fids = chosen_by_seq.setdefault(seq_id, [])
        if all(abs(fid - prev_fid) >= min_stride for prev_fid in seq_fids):
            newly_added.append(key)
            seq_fids.append(fid)
        else:
            leftover.append(key)

    if len(newly_added) < delta_k:
        for key in leftover:
            if len(newly_added) >= delta_k:
                break
            newly_added.append(key)
            chosen_by_seq.setdefault(key[0], []).append(key[1])

    shortfall_frames = max(0, delta_k - len(newly_added))

    planned_train_map: dict[str, list[int]] = {}
    for seq_id, fid in replay_keys | set(newly_added):
        planned_train_map.setdefault(seq_id, []).append(fid)
    for seq_id in planned_train_map:
        planned_train_map[seq_id].sort()

    planned_by_split: dict[str, dict[str, list[int]]] = {
        "train": planned_train_map,
        "val": {
            s: list(range(seq_total_frames[s]))
            for s in sorted(dataset_cfg.sequence_split.val)
            if s in seq_total_frames
        },
        "golden_test": {
            s: list(range(seq_total_frames[s]))
            for s in sorted(dataset_cfg.sequence_split.golden_test)
            if s in seq_total_frames
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    split_stats: dict[str, dict[str, Any]] = {}
    selected_by_split: dict[str, dict[str, list[int]]] = {}
    override_count = 0

    for out_split, seq_map in planned_by_split.items():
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

        for seq_id in sorted(seq_map.keys()):
            frames_map = loaded_frames[seq_id]
            img_src_dir = root_dir / "training" / "image_02" / seq_id
            seq_img_w, seq_img_h = resolve_sequence_image_size(root_dir, seq_id, default_img_size)
            written_fids: list[int] = []

            for fid in seq_map[seq_id]:
                stem = f"{seq_id}_{fid:06d}"
                src_img = img_src_dir / f"{fid:06d}.png"
                if not labels_only and not src_img.is_file():
                    continue
                dec = decisions.get((seq_id, fid)) if out_split == "train" else None
                if dec is not None and dec.boxes_override is not None:
                    lines, local_counts = _format_boxes_override(
                        dec.boxes_override, class_to_id, seq_img_w, seq_img_h
                    )
                    class_counts.update(local_counts)
                    boxes_written += len(lines)
                    override_count += 1
                else:
                    lines = []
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

            if written_fids:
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
        "round_id": round_id,
        "review_round_ids": review_round_ids,
        "strategy": strategy,
        "target_pool_fraction": target_pool_fraction,
        "replay_mix_ratio": al_cfg.replay_mix_ratio,
        "prev_train_frames": len(prev_train_set),
        "replay_train_frames": len(replay_keys),
        "newly_added_frames": len(newly_added),
        "shortfall_frames": shortfall_frames,
        "total_train_frames": split_stats["train"]["frames"],
        "rejected_count": len(rejected_keys),
        "human_reviewed_count": len(decisions),
        "human_override_count": override_count,
        "labels_only": labels_only,
        "data_yaml": str(data_yaml_path),
        "selection_sha256": selection_sha256,
        "splits": split_stats,
        "selected_frames": selected_by_split,
    }
    (output_dir / "round_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
