"""Comprehensive unit, integration, and security tests for AutoLoop Decision Agent."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from autoloop.cli import app
from autoloop.config import DecisionPolicyConfig, load_project_config
from autoloop.core.geometry import cam_rect_to_velo, compute_lidar_depth_consistency
from autoloop.core.schemas import Box2D
from autoloop.data.kitti_tracking import (
    _default_synthetic_calib,
    create_synthetic_kitti_tracking,
)
from autoloop.decision.engine import (
    decide_model_release,
    decide_next_pipeline_action,
    triage_frame_candidate,
    triage_review_queue,
)
from autoloop.decision.ledger import load_decision_records
from autoloop.eval.slice_eval import check_regression_gate, evaluate_predictions_by_slice
from autoloop.models.base import Detection2D
from autoloop.review.store import (
    ReviewDecision,
    append_review_decision,
    load_review_decisions,
)
from autoloop.ui.server import _make_handler


def test_core_crop_depth_consistency_ignores_corner_clutter_and_keeps_full_empty() -> None:
    calib = _default_synthetic_calib()
    box = Box2D(x1=500.0, y1=100.0, x2=700.0, y2=260.0)

    # 4 foreground pts inside central core (~15m) + 4 background wall pts in corners (~40m)
    fg_cam = np.array(
        [
            [-0.2, -0.1, 15.0],
            [0.2, -0.1, 15.2],
            [0.0, 0.2, 15.1],
            [0.1, 0.1, 14.9],
        ]
    )
    # Corners project near top-left/top-right of box (outside central 50% crop)
    bg_cam = np.array(
        [
            [-5.2, -3.5, 40.0],
            [5.2, -3.5, 40.0],
            [-5.2, 3.8, 40.0],
            [5.2, 3.8, 40.0],
        ]
    )
    velo = cam_rect_to_velo(np.vstack([fg_cam, bg_cam]), calib)

    full_stats = compute_lidar_depth_consistency(
        velo, box, calib, min_pts=3, max_iqr_m=6.0, core_crop_ratio=1.0
    )
    core_stats = compute_lidar_depth_consistency(
        velo, box, calib, min_pts=3, max_iqr_m=6.0, core_crop_ratio=0.50
    )
    assert full_stats.is_noisy is True
    assert core_stats.is_noisy is False
    assert core_stats.num_points == full_stats.num_points

    # Empty check MUST stay on full box even when core has 0 points
    from autoloop.core.geometry import compute_lidar_depth_consistency_from_uv

    corner_uv = np.array([[510.0, 110.0], [690.0, 110.0], [690.0, 250.0]], dtype=np.float64)
    corner_z = np.array([39.0, 40.0, 41.0], dtype=np.float64)
    edge_stats = compute_lidar_depth_consistency_from_uv(
        corner_uv, corner_z, box, min_pts=3, max_iqr_m=6.0, core_crop_ratio=0.50
    )
    assert edge_stats.num_points == 3
    assert edge_stats.is_empty is False


def test_decision_policy_config_loaded_and_hashed() -> None:
    cfg, sha_map = load_project_config(Path("configs"))
    assert "decision_policy" in sha_map
    assert len(sha_map["decision_policy"]) == 64
    assert cfg.dataset.geometry.depth_core_crop_ratio == pytest.approx(0.50)
    assert "Person" in cfg.dataset.ignore_classes
    assert cfg.dataset.ignore_eval_map.get("Person") == "pedestrian"
    assert cfg.decision_policy.triage.max_auto_apply_per_run == 100


def test_triage_frame_candidate_rules_and_leakage_guard() -> None:
    policy = DecisionPolicyConfig()
    pool = {"0000", "0001"}

    # Strict leakage guard on locked golden_test seq 0013
    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        triage_frame_candidate(
            "0013", 0, {"composite_score": 0.1}, ["car"], [], pool, policy
        )

    # Low-risk VLM-evaluated -> auto_approve
    v_ok = triage_frame_candidate(
        "0000",
        1,
        {
            "composite_score": 0.12,
            "uncertainty_score": 0.10,
            "lidar_anomaly_score": 0.05,
            "vlm_disagreement_score": 0.05,
            "vlm_status": "evaluated",
        },
        ["car"],
        [],
        pool,
        policy,
    )
    assert v_ok.action == "auto_approve"

    # Low-risk NOT VLM-gated -> defer_stage1_only (never falsely VLM-verified!)
    v_defer = triage_frame_candidate(
        "0000",
        2,
        {
            "composite_score": 0.12,
            "uncertainty_score": 0.10,
            "lidar_anomaly_score": 0.05,
            "vlm_disagreement_score": None,
            "vlm_status": "not_gated",
        },
        ["car"],
        [],
        pool,
        policy,
    )
    assert v_defer.action == "defer_stage1_only"

    # High student/VLM/LiDAR disagreement MUST escalate_human (never auto_reject!)
    v_hard = triage_frame_candidate(
        "0000",
        3,
        {
            "composite_score": 0.90,
            "uncertainty_score": 0.85,
            "lidar_anomaly_score": 0.75,
            "vlm_disagreement_score": 0.95,
            "vlm_status": "evaluated",
        },
        ["car"],
        [],
        pool,
        policy,
    )
    assert v_hard.action == "escalate_human"

    # Deterministic label corruption (QC_DEGENERATE_2D): sole box -> auto_reject, multi -> escalate
    v_rej = triage_frame_candidate(
        "0000",
        4,
        {"composite_score": 0.1, "uncertainty_score": 0.1, "lidar_anomaly_score": 0.1},
        ["car"],
        ["QC_DEGENERATE_2D"],
        pool,
        policy,
        object_count=1,
    )
    assert v_rej.action == "auto_reject"

    v_multi = triage_frame_candidate(
        "0000",
        4,
        {"composite_score": 0.1, "uncertainty_score": 0.1, "lidar_anomaly_score": 0.1},
        ["car"],
        ["QC_DEGENERATE_2D"],
        pool,
        policy,
        object_count=3,
    )
    assert v_multi.action == "escalate_human"
    assert "QC_DEGENERATE_2D_MULTI_OBJ" in v_multi.rules_triggered

    # R2-01: gated frame missing explicit vlm_status=='evaluated' MUST fail closed to escalate_human
    v_gated_missing = triage_frame_candidate(
        "0000",
        8,
        {
            "composite_score": 0.05,
            "uncertainty_score": 0.05,
            "lidar_anomaly_score": 0.05,
            "vlm_disagreement_score": 0.0,
            "gated_for_vlm": True,
            "rationale": "gated (awaiting VLM)",
        },
        ["car"],
        [],
        pool,
        policy,
    )
    assert v_gated_missing.action == "escalate_human"
    assert v_gated_missing.vlm_status == "error"

    # Missing / NaN signals -> fail-closed escalate_human
    v_nan = triage_frame_candidate(
        "0000",
        5,
        {"composite_score": float("nan"), "uncertainty_score": 0.1, "lidar_anomaly_score": 0.1},
        ["car"],
        [],
        pool,
        policy,
    )
    assert v_nan.action == "escalate_human"
    assert "MISSING_OR_INVALID_SIGNALS" in v_nan.rules_triggered

    # Scarce cyclist with elevated risk -> escalate_human
    v_cyc = triage_frame_candidate(
        "0000",
        6,
        {
            "composite_score": 0.18,
            "uncertainty_score": 0.15,
            "lidar_anomaly_score": 0.10,
            "vlm_disagreement_score": 0.10,
            "vlm_status": "evaluated",
        },
        ["cyclist"],
        [],
        pool,
        policy,
    )
    assert v_cyc.action == "escalate_human"
    assert "RARE_CLASS_CYCLIST_PROTECT" in v_cyc.rules_triggered


def test_triage_review_queue_dry_run_and_apply_preserves_human(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    shutil.copytree("configs", cfg_dir)
    root = create_synthetic_kitti_tracking(
        tmp_path / "kitti", sequences=["0000"], num_frames=4, seed=42, inject_defects=False
    )
    # Match synthetic PNG dimensions to KITTI P2 projection space (1242x375)
    from PIL import Image

    for png in (root / "training" / "image_02" / "0000").glob("*.png"):
        Image.new("RGB", (1242, 375), color=(40, 48, 60)).save(png)
    # Point dataset config at synthetic root
    ds_yaml = (cfg_dir / "dataset.yaml").read_text(encoding="utf-8")
    (cfg_dir / "dataset.yaml").write_text(
        ds_yaml.replace('root_dir: "data/kitti_tracking"', f'root_dir: "{root.as_posix()}"'),
        encoding="utf-8",
    )

    mq_dir = tmp_path / "logs" / "runs"
    mq_dir.mkdir(parents=True, exist_ok=True)
    (mq_dir / "mining_queue.json").write_text(
        json.dumps(
            {
                "selected_count": 3,
                "queue": [
                    {
                        "seq_id": "0000",
                        "frame_id": 0,
                        "composite_score": 0.08,
                        "uncertainty_score": 0.05,
                        "lidar_anomaly_score": 0.02,
                        "vlm_disagreement_score": 0.02,
                        "vlm_status": "evaluated",
                    },
                    {
                        "seq_id": "0000",
                        "frame_id": 1,
                        "composite_score": 0.08,
                        "uncertainty_score": 0.05,
                        "lidar_anomaly_score": 0.02,
                        "vlm_disagreement_score": 0.02,
                        "vlm_status": "evaluated",
                    },
                    {
                        "seq_id": "0013",  # locked golden_test MUST be ignored!
                        "frame_id": 0,
                        "composite_score": 0.99,
                        "uncertainty_score": 0.99,
                        "lidar_anomaly_score": 0.70,
                        "vlm_disagreement_score": 0.99,
                        "vlm_status": "evaluated",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Record a human decision on frame 0 first -> auto_policy MUST NEVER overwrite it
    reviews_dir = tmp_path / "logs" / "reviews"
    append_review_decision(
        reviews_dir,
        ReviewDecision(
            round_id="r_test",
            seq_id="0000",
            frame_id=0,
            decision="flag",
            actor="human",
            notes="manual flag",
        ),
    )

    dry = triage_review_queue(tmp_path, config_dir=cfg_dir, round_id="r_test", apply=False)
    assert dry["dry_run"] is True
    assert dry["applied_count"] == 0
    assert dry["counts"]["skipped_human_reviewed"] == 1
    assert dry["counts"]["auto_approve"] == 1
    assert len(load_review_decisions(reviews_dir, "r_test")) == 1

    app_res = triage_review_queue(tmp_path, config_dir=cfg_dir, round_id="r_test", apply=True)
    assert app_res["applied_count"] == 1
    ledger = load_review_decisions(reviews_dir, "r_test")
    assert ledger[("0000", 0)].actor == "human"
    assert ledger[("0000", 0)].decision == "flag"
    assert ledger[("0000", 1)].actor == "auto_policy"
    assert ledger[("0000", 1)].decision == "approve"
    assert len(load_decision_records(tmp_path / "logs" / "decisions")) == 1


def test_decide_next_pipeline_action_transitions() -> None:
    cfg, _ = load_project_config(Path("configs"))
    p = cfg.decision_policy

    a1 = decide_next_pipeline_action({"dataset_layout": {"ready": False}}, p, cfg.active_learning)
    assert a1.action_id == "DOWNLOAD_DATASET"

    a2 = decide_next_pipeline_action({"dataset_layout": {"ready": True}}, p, cfg.active_learning)
    assert a2.action_id == "RUN_EDA"

    noisy_eda = {
        "by_split": {
            "train_pool": {"total_objects": 100, "qc_by_rule": {"QC_DEPTH_NOISY": 45}},
        }
    }
    a3 = decide_next_pipeline_action(
        {"dataset_layout": {"ready": True}, "eda_summary": noisy_eda}, p, cfg.active_learning
    )
    assert a3.action_id == "CALIBRATE_QC"

    clean_eda = {
        "by_split": {
            "train_pool": {"total_objects": 100, "qc_by_rule": {"QC_DEPTH_NOISY": 10}},
        }
    }
    a4 = decide_next_pipeline_action(
        {
            "dataset_layout": {"ready": True},
            "eda_summary": clean_eda,
            "yolo_manifest": {"splits": {"train": {"images_copied": 455}}},
            "mining_queue": {"selected_count": 4},
        },
        p,
        cfg.active_learning,
    )
    assert a4.action_id == "TRAIN_SEED_COLAB"


def test_decide_model_release_promote_hold_and_rollback() -> None:
    cfg, _ = load_project_config(Path("configs"))
    base = {
        "split": "val",
        "sequences": ["0006", "0010"],
        "iou_threshold": 0.5,
        "overall": {
            "mAP50": 0.700,
            "per_class": {"car": {"ap50": 0.80, "gt_count": 50}, "cyclist": {"ap50": 0.50, "gt_count": 20}},  # noqa: E501
        },
        "slices": {
            "easy": {"mAP50": 0.850, "gt_count": 100},
            "moderate": {"mAP50": 0.680, "gt_count": 50},
            "hard": {"mAP50": 0.550, "gt_count": 30},
            "occluded": {"mAP50": 0.500, "gt_count": 30},
            "truncated": {"mAP50": 0.500, "gt_count": 10},
            "far": {"mAP50": 0.450, "gt_count": 20},
            "small": {"mAP50": 0.400, "gt_count": 20},
        },
    }
    cand_ok = {
        **base,
        "overall": {
            "mAP50": 0.720,
            "per_class": {"car": {"ap50": 0.82, "gt_count": 50}, "cyclist": {"ap50": 0.51, "gt_count": 20}},  # noqa: E501
        },
        "slices": {**base["slices"], "hard": {"mAP50": 0.580, "gt_count": 30}},
    }
    assert (
        decide_model_release(
            base, cand_ok, {"p95_ms": 12.0}, cfg.decision_policy, cfg.active_learning, "gpu_640"
        ).verdict
        == "PROMOTE"
    )
    assert (
        decide_model_release(
            base, cand_ok, {"p95_ms": 22.0}, cfg.decision_policy, cfg.active_learning, "gpu_640"
        ).verdict
        == "ROLLBACK"
    )
    assert (
        decide_model_release(
            base, cand_ok, {"p95_ms": 80.0}, cfg.decision_policy, cfg.active_learning, "cpu_640"
        ).verdict
        == "PROMOTE"
    )

    cand_collapse = {
        **cand_ok,
        "overall": {
            "mAP50": 0.720,
            "per_class": {"car": {"ap50": 0.86, "gt_count": 50}, "cyclist": {"ap50": 0.42, "gt_count": 20}},  # noqa: E501
        },
    }
    assert (
        decide_model_release(
            base, cand_collapse, None, cfg.decision_policy, cfg.active_learning
        ).verdict
        == "ROLLBACK"
    )

    # Ambiguous multi-variant ONNX bench MUST NOT cherry-pick min() (R2-06)
    ambig = {"variants": [{"p95_ms": 5.0}, {"p95_ms": 99.0}]}
    assert (
        decide_model_release(
            base, cand_ok, ambig, cfg.decision_policy, cfg.active_learning, "gpu_640"
        ).verdict
        == "HOLD_FOR_REVIEW"
    )

    # Dropped baseline class fails closed to ROLLBACK (R2-04)
    cand_dropped_cls = {
        **cand_ok,
        "overall": {"mAP50": 0.720, "per_class": {"car": {"ap50": 0.82, "gt_count": 50}}},
    }
    assert (
        decide_model_release(
            base, cand_dropped_cls, None, cfg.decision_policy, cfg.active_learning
        ).verdict
        == "ROLLBACK"
    )

    # Sequence mismatch in regression gate fails closed
    cand_diff_seq = {**cand_ok, "sequences": ["0006", "0014"]}
    assert check_regression_gate(base, cand_diff_seq)["passed"] is False


def test_adr007_person_ignore_in_slice_eval(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    root = tmp_path / "kitti"
    lbl_dir = root / "training" / "label_02"
    lbl_dir.mkdir(parents=True)
    # 1 canonical Pedestrian + 1 ignored Person + 1 DontCare crowd box on seq 0013 frame 0
    (lbl_dir / "0013.txt").write_text(
        "0 1 Pedestrian 0.0 0 0.0 100 100 160 220 1.7 0.6 0.8 0.0 1.7 15.0 0.0\n"
        "0 2 Person 0.0 0 0.0 300 100 360 220 1.7 0.6 0.8 3.0 1.7 15.0 0.0\n"
        "0 -1 DontCare -1 -1 -10 500 100 900 300 -1 -1 -1 -1000 -1000 -1000 -10\n",
        encoding="utf-8",
    )
    preds = {
        ("0013", 0): [
            Detection2D("pedestrian", 0.95, Box2D(100.0, 100.0, 160.0, 220.0)),
            Detection2D("pedestrian", 0.90, Box2D(300.0, 100.0, 360.0, 220.0)),
            # Small box completely inside huge DontCare region -> IoU << 0.5, IoA == 1.0 (R2-09!)
            Detection2D("pedestrian", 0.85, Box2D(520.0, 120.0, 560.0, 200.0)),
        ]
    }
    report = evaluate_predictions_by_slice(
        root, preds, cfg.dataset, split="golden_test", dataset_config_sha256="abc123"
    )
    assert report["dataset_config_sha256"] == "abc123"
    # Detections overlapping raw Person (IoU) or inside DontCare (IoA) MUST NOT be scored as FP!
    assert report["overall"]["mAP50"] == pytest.approx(1.0)
    assert report["overall"]["per_class"]["pedestrian"]["fp"] == 0


def test_server_decision_endpoints_and_cli_smoke(tmp_path: Path) -> None:
    token = "csrf-dec-999"
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_handler(tmp_path.resolve(), Path("configs").resolve())
    )
    port = server.server_address[1]
    server.RequestHandlerClass = _make_handler(
        tmp_path.resolve(), Path("configs").resolve(), port=port, csrf_token=token
    )
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/decision/state?round_id=r1") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "next_action" in data

        # Missing CSRF -> 403
        req_no_csrf = urllib.request.Request(
            f"{base}/api/decision/triage",
            data=b'{"round_id":"r1","apply":false}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_no_csrf)
        assert exc.value.code == 403

        # Valid dry-run with CSRF -> 200
        req_ok = urllib.request.Request(
            f"{base}/api/decision/triage",
            data=b'{"round_id":"r1","apply":false}',
            headers={"Content-Type": "application/json", "X-AutoLoop-Token": token},
            method="POST",
        )
        with urllib.request.urlopen(req_ok) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["ok"] is True
            assert body["triage"]["dry_run"] is True
    finally:
        server.shutdown()
        server.server_close()

    # CLI smoke test
    cfg_dir = tmp_path / "configs"
    shutil.copytree("configs", cfg_dir)
    log_dir = (tmp_path / "logs" / "runs").as_posix()
    man_dir = (tmp_path / "logs" / "manifests").as_posix()
    (cfg_dir / "logging.yaml").write_text(
        f'level: "INFO"\nlog_dir: "{log_dir}"\nmanifest_dir: "{man_dir}"\n'
        "console_rich: false\njsonl_enabled: true\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "dec_out.json"
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["decide", "--config-dir", str(cfg_dir), "--mode", "all", "--output", str(out_json)],
    )
    assert res.exit_code == 0, res.output
    assert out_json.is_file()
