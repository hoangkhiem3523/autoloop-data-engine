"""Sequence-level split validation and temporally diverse frame sampling."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from autoloop.config import DatasetConfig, SequenceSplitConfig, compute_dict_sha256


def validate_sequence_split(split_cfg: SequenceSplitConfig) -> None:
    """Assert that train_pool, val, and golden_test are strictly disjoint and duplicate-free."""
    sets: dict[str, set[str]] = {}
    for split_name in ("train_pool", "val", "golden_test"):
        items = [s.strip() for s in getattr(split_cfg, split_name)]
        if not items:
            raise ValueError(f"Split '{split_name}' must not be empty")
        seen = set(items)
        if len(seen) != len(items):
            raise ValueError(f"Split '{split_name}' contains duplicate sequence IDs")
        sets[split_name] = seen

    pairs = [("train_pool", "val"), ("train_pool", "golden_test"), ("val", "golden_test")]
    for a, b in pairs:
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(
                f"DATA LEAKAGE DETECTED: splits '{a}' and '{b}' share sequences {sorted(overlap)}"
            )


def select_diverse_frames(
    frame_ids: list[int],
    scores: dict[int, float] | None,
    k: int,
    min_stride: int = 5,
    seed: int = 42,
) -> list[int]:
    """Select up to ``k`` frames while enforcing minimum temporal spacing ``min_stride``.

    - When ``scores`` is provided: greedy selection by descending score (Active Learning).
    - When ``scores`` is ``None``: deterministic seeded random order (Random Baseline).
    If fewer than ``k`` frames satisfy ``min_stride``, the remaining quota is filled in order
    from leftover candidates to match exact budget ``k``.
    """
    if k <= 0 or not frame_ids:
        return []
    unique_frames = sorted(set(frame_ids))
    if k >= len(unique_frames):
        return unique_frames

    if scores is None:
        rng = random.Random(seed)
        ordered = list(unique_frames)
        rng.shuffle(ordered)
    else:
        ordered = sorted(unique_frames, key=lambda fid: (-scores.get(fid, 0.0), fid))

    chosen: list[int] = []
    leftover: list[int] = []
    for fid in ordered:
        if len(chosen) >= k:
            break
        if all(abs(fid - c) >= min_stride for c in chosen):
            chosen.append(fid)
        else:
            leftover.append(fid)

    if len(chosen) < k:
        for fid in leftover:
            if len(chosen) >= k:
                break
            chosen.append(fid)

    return sorted(chosen)


def build_split_manifest(dataset_cfg: DatasetConfig, config_sha256: str) -> dict[str, Any]:
    """Validate and build a fingerprinted sequence-level split manifest."""
    validate_sequence_split(dataset_cfg.sequence_split)
    payload: dict[str, Any] = {
        "dataset_name": dataset_cfg.dataset_name,
        "config_sha256": config_sha256,
        "counts": {
            "train_pool": len(dataset_cfg.sequence_split.train_pool),
            "val": len(dataset_cfg.sequence_split.val),
            "golden_test": len(dataset_cfg.sequence_split.golden_test),
        },
        "sequences": {
            "train_pool": sorted(dataset_cfg.sequence_split.train_pool),
            "val": sorted(dataset_cfg.sequence_split.val),
            "golden_test": sorted(dataset_cfg.sequence_split.golden_test),
        },
    }
    payload["split_sha256"] = compute_dict_sha256(payload["sequences"])
    return payload


def save_split_manifest(manifest: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
