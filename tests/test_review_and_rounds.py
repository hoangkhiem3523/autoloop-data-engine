"""Unit tests for Review-by-Exception JSONL store, frame bundles, and AL round builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoloop.config import load_project_config
from autoloop.data.round_builder import build_active_learning_round
from autoloop.data.yolo_export import export_yolo_dataset
from autoloop.review.store import (
    ReviewDecision,
    append_review_decision,
    build_frame_review_bundle,
    load_review_decisions,
    summarize_review_ledger,
)


def test_review_ledger_latest_wins_and_blocks_traversal(tmp_path: Path) -> None:
    reviews_dir = tmp_path / "reviews"
    d1 = ReviewDecision(round_id="r2_al", seq_id="0000", frame_id=1, decision="flag", notes="low")
    d2 = ReviewDecision(
        round_id="r2_al", seq_id="0000", frame_id=1, decision="approve", notes="fixed"
    )
    d3 = ReviewDecision(round_id="r2_al", seq_id="0001", frame_id=3, decision="reject")
    append_review_decision(reviews_dir, d1)
    append_review_decision(reviews_dir, d2)
    append_review_decision(reviews_dir, d3)

    loaded = load_review_decisions(reviews_dir, "r2_al")
    assert len(loaded) == 2
    assert loaded[("0000", 1)].decision == "approve"
    assert loaded[("0000", 1)].notes == "fixed"
    assert loaded[("0001", 3)].decision == "reject"

    summary = summarize_review_ledger(reviews_dir, "r2_al")
    assert summary["total_reviewed"] == 2
    assert summary["counts"] == {"approve": 1, "reject": 1, "flag": 0}

    with pytest.raises(ValueError, match="Invalid round_id"):
        load_review_decisions(reviews_dir, "../escape")


def test_build_frame_review_bundle_projects_lidar(tmp_path: Path) -> None:
    from PIL import Image

    from autoloop.data.kitti_tracking import create_synthetic_kitti_tracking

    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0000"], num_frames=3, seed=42, inject_defects=False
    )
    # Match synthetic PNG dimensions to KITTI P2 projection space (1242x375)
    img_path = root / "training" / "image_02" / "0000" / "000000.png"
    Image.new("RGB", (1242, 375), color=(40, 48, 60)).save(img_path)

    bundle = build_frame_review_bundle(root, "0000", 0, cfg.dataset, max_lidar_pts=500)
    assert bundle["image_available"] is True
    assert bundle["lidar_available"] is True
    assert len(bundle["boxes"]) == 3
    assert len(bundle["lidar_points"]) > 0
    w, h = bundle["image_size"]
    assert (w, h) == (1242, 375)
    for u, v, z in bundle["lidar_points"]:
        assert 0.0 <= u <= w
        assert 0.0 <= v <= h
        assert z >= cfg.dataset.geometry.min_depth_m


def test_build_active_learning_round_replay_reject_and_leak_guard(tmp_path: Path) -> None:
    from autoloop.data.kitti_tracking import create_synthetic_kitti_tracking

    cfg, _ = load_project_config(Path("configs"))
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti",
        sequences=["0000", "0001", "0006", "0013"],
        num_frames=10,
        seed=42,
        inject_defects=False,
    )
    seed_dir = tmp_path / "seed"
    export_yolo_dataset(
        root, seed_dir, cfg.dataset, cfg.active_learning, pool_fraction=0.20, labels_only=True
    )
    seed_manifest = seed_dir / "export_manifest.json"
    seed_data = json.loads(seed_manifest.read_text(encoding="utf-8"))
    prev_count = seed_data["splits"]["train"]["frames"]

    # Reject frame (0000, 9) and write a mining queue prioritizing (0000, 9) then (0001, 5)
    reviews_dir = tmp_path / "reviews"
    append_review_decision(
        reviews_dir,
        ReviewDecision(round_id="r2_al", seq_id="0000", frame_id=9, decision="reject"),
    )
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(
        json.dumps(
            {
                "queue": [
                    {"seq_id": "0000", "frame_id": 9, "composite_score": 0.99},
                    {"seq_id": "0001", "frame_id": 5, "composite_score": 0.95},
                    {"seq_id": "0000", "frame_id": 4, "composite_score": 0.90},
                    {"seq_id": "0001", "frame_id": 0, "composite_score": 0.85},
                    {"seq_id": "0000", "frame_id": 0, "composite_score": 0.80},
                ]
            }
        ),
        encoding="utf-8",
    )

    al_out = tmp_path / "r2_al"
    manifest_al = build_active_learning_round(
        root_dir=root,
        prev_manifest_path=seed_manifest,
        output_dir=al_out,
        dataset_cfg=cfg.dataset,
        al_cfg=cfg.active_learning,
        round_id="r2_al",
        target_pool_fraction=0.40,
        strategy="al",
        mining_queue_path=queue_path,
        reviews_dir=reviews_dir,
        labels_only=True,
    )
    assert manifest_al["replay_train_frames"] == prev_count
    assert manifest_al["total_train_frames"] >= prev_count
    assert 9 not in manifest_al["selected_frames"]["train"].get("0000", [])

    # Ensure val/golden_test leakage in mining queue raises ValueError
    leaked_queue = tmp_path / "leaked_queue.json"
    leaked_queue.write_text(
        json.dumps({"queue": [{"seq_id": "0013", "frame_id": 0, "composite_score": 0.99}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        build_active_learning_round(
            root_dir=root,
            prev_manifest_path=seed_manifest,
            output_dir=tmp_path / "r2_leaked",
            dataset_cfg=cfg.dataset,
            al_cfg=cfg.active_learning,
            round_id="r2_leaked",
            target_pool_fraction=0.40,
            strategy="al",
            mining_queue_path=leaked_queue,
            labels_only=True,
        )

    # Random baseline is deterministic
    rand1 = build_active_learning_round(
        root_dir=root,
        prev_manifest_path=seed_manifest,
        output_dir=tmp_path / "r2_rand1",
        dataset_cfg=cfg.dataset,
        al_cfg=cfg.active_learning,
        round_id="r2_rand",
        target_pool_fraction=0.40,
        strategy="random",
        labels_only=True,
    )
    rand2 = build_active_learning_round(
        root_dir=root,
        prev_manifest_path=seed_manifest,
        output_dir=tmp_path / "r2_rand2",
        dataset_cfg=cfg.dataset,
        al_cfg=cfg.active_learning,
        round_id="r2_rand",
        target_pool_fraction=0.40,
        strategy="random",
        labels_only=True,
    )
    assert rand1["selection_sha256"] == rand2["selection_sha256"]
