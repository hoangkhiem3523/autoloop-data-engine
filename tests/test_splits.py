"""Unit tests for sequence-level split invariants and temporally diverse sampling."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoloop.config import SequenceSplitConfig, load_project_config
from autoloop.core.splits import (
    build_split_manifest,
    select_diverse_frames,
    validate_sequence_split,
)


def test_default_dataset_split_is_complete_and_disjoint() -> None:
    cfg, sha_map = load_project_config(Path("configs"))
    validate_sequence_split(cfg.dataset.sequence_split)

    split = cfg.dataset.sequence_split
    assert len(split.train_pool) == 13
    assert len(split.val) == 4
    assert len(split.golden_test) == 4
    all_seqs = sorted(split.train_pool + split.val + split.golden_test)
    assert all_seqs == [f"{i:04d}" for i in range(21)]

    manifest = build_split_manifest(cfg.dataset, sha_map["dataset"])
    assert len(manifest["split_sha256"]) == 64


def test_validate_sequence_split_rejects_leakage() -> None:
    leaked = SequenceSplitConfig(
        train_pool=["0000", "0001"],
        val=["0002"],
        golden_test=["0001"],
    )
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        validate_sequence_split(leaked)


def test_validate_sequence_split_rejects_duplicates() -> None:
    duped = SequenceSplitConfig(
        train_pool=["0000", "0000"],
        val=["0001"],
        golden_test=["0002"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_sequence_split(duped)


def test_select_diverse_frames_enforces_stride_and_determinism() -> None:
    frame_ids = list(range(30))
    # High scores clustered on adjacent frames 10..14
    scores = {fid: (10.0 - abs(fid - 12)) for fid in frame_ids}
    selected = select_diverse_frames(frame_ids, scores=scores, k=4, min_stride=5)
    assert len(selected) == 4
    assert 12 in selected
    for a, b in zip(selected, selected[1:], strict=False):
        assert abs(b - a) >= 5

    # Random baseline determinism
    r1 = select_diverse_frames(frame_ids, scores=None, k=4, min_stride=5, seed=42)
    r2 = select_diverse_frames(frame_ids, scores=None, k=4, min_stride=5, seed=42)
    assert r1 == r2
    assert len(r1) == 4
    for a, b in zip(r1, r1[1:], strict=False):
        assert abs(b - a) >= 5
