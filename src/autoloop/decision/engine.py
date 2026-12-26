"""Deterministic, fail-closed Autonomous Decision Engine for AutoLoop (ADR-009 / ADR-010)."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

from autoloop.config import ActiveLearningConfig, DecisionPolicyConfig, load_project_config
from autoloop.core.geometry import parse_kitti_calib
from autoloop.data.download_kitti import verify_kitti_tracking_layout
from autoloop.data.eda import resolve_sequence_image_size
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels
from autoloop.decision.ledger import append_decision_record, load_decision_records
from autoloop.decision.models import (
    DecisionRecord,
    PipelineActionDecision,
    ReleaseDecision,
    TriageItemVerdict,
    VlmStatus,
)
from autoloop.eval.slice_eval import check_regression_gate
from autoloop.qc.rules import run_sequence_qc
from autoloop.review.store import (
    ReviewDecision,
    append_review_decision,
    load_review_decisions,
    summarize_review_ledger,
)


def _safe_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _finite_unit_score(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return min(1.0, max(0.0, val))


def _infer_vlm_status(item: dict[str, Any]) -> VlmStatus:
    """Strictly determine VLM status without ever failing open to 'evaluated' (R2-01)."""
    raw = item.get("vlm_status")
    if raw == "evaluated":
        return "evaluated"
    if raw == "not_gated":
        return "not_gated"
    if raw in ("error", "missing"):
        return "error"
    if item.get("gated_for_vlm") is True:
        # Gated frame missing explicit vlm_status == 'evaluated' MUST fail closed
        return "error"
    return "not_gated"


def triage_frame_candidate(
    seq_id: str,
    frame_id: int,
    signals: dict[str, Any],
    classes_present: list[str],
    qc_error_rules: list[str],
    allowed_train_pool: set[str],
    policy: DecisionPolicyConfig,
    object_count: int = 1,
) -> TriageItemVerdict:
    """Classify one ``train_pool`` candidate frame using conservative, fail-closed rules.

    Important safety invariants (ADR-009 / ADR-010):
    - Raises ``ValueError`` if ``seq_id`` is outside ``allowed_train_pool``.
    - NEVER auto-rejects based on student-vs-VLM/LiDAR disagreement (those are hard AL samples).
    - Auto-rejects ONLY on deterministic label corruption (``QC_DEGENERATE_2D``).
    - Distinguishes VLM-verified ``auto_approve`` from ``defer_stage1_only`` (not VLM-gated).
    - Any missing/NaN signal or VLM error fails closed to ``escalate_human``.
    """
    if seq_id not in allowed_train_pool:
        raise ValueError(
            f"DATA LEAKAGE BLOCKED: sequence '{seq_id}' is outside train_pool."
        )

    tp = policy.triage
    vlm_status = _infer_vlm_status(signals)
    composite = _finite_unit_score(signals.get("composite_score"))
    uncertainty = _finite_unit_score(signals.get("uncertainty_score"))
    lidar = _finite_unit_score(signals.get("lidar_anomaly_score"))
    vlm_dis = _finite_unit_score(signals.get("vlm_disagreement_score"))

    cls_set = {c.lower() for c in classes_present}
    always_rare_hit = bool(cls_set.intersection(c.lower() for c in tp.always_escalate_classes))
    cond_rare_hit = bool(cls_set.intersection(c.lower() for c in tp.conditional_escalate_classes))

    base_metrics = {
        "composite_score": composite,
        "uncertainty_score": uncertainty,
        "lidar_anomaly_score": lidar,
        "vlm_disagreement_score": vlm_dis,
        "qc_error_rules": sorted(set(qc_error_rules)),
        "classes_present": sorted(cls_set),
    }

    # 1. Deterministic label corruption ONLY -> auto_reject only when frame has no valid neighbors
    if tp.auto_reject_on_degenerate_2d and "QC_DEGENERATE_2D" in qc_error_rules:
        if object_count <= 1:
            return TriageItemVerdict(
                seq_id=seq_id,
                frame_id=frame_id,
                action="auto_reject",
                vlm_status=vlm_status,
                confidence=0.98,
                effective_score=1.0,
                rules_triggered=["QC_DEGENERATE_2D"],
                rationale="Sole label box on frame is corrupt/degenerate.",
                metrics=base_metrics,
            )
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.92,
            effective_score=1.0,
            rules_triggered=["QC_DEGENERATE_2D_MULTI_OBJ"],
            rationale="Degenerate box coexists with valid objects; escalate to strip box only.",
            metrics=base_metrics,
        )

    # 2. Fail-closed on VLM error or missing/non-finite core signals
    if vlm_status == "error" or composite is None or uncertainty is None or lidar is None:
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.0,
            effective_score=1.0,
            rules_triggered=["MISSING_OR_INVALID_SIGNALS"],
            rationale="Missing/non-finite mining signals or VLM critic error (fail-closed).",
            metrics=base_metrics,
        )
    if vlm_status == "evaluated" and vlm_dis is None:
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.0,
            effective_score=1.0,
            rules_triggered=["MISSING_VLM_DISAGREEMENT"],
            rationale="Frame marked VLM-evaluated but disagreement score is missing/NaN.",
            metrics=base_metrics,
        )

    # Apply rare-class boost strictly to always_escalate_classes so conditional pedestrian
    # uncertainty thresholds are not silently bypassed (R2-08)
    eff = composite + (tp.rare_class_boost if always_rare_hit else 0.0)
    eff = min(1.0, max(0.0, round(eff, 4)))
    rules: list[str] = []

    # 3. Any remaining QC error (3D/2D mismatch, duplicate track_id, teleport) -> human review
    if tp.auto_approve_require_zero_qc_errors and qc_error_rules:
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.90,
            effective_score=eff,
            rules_triggered=["QC_ERROR_PRESENT", *sorted(set(qc_error_rules))],
            rationale=(
                f"Hard Auto-QC error(s) require human inspection: "
                f"{sorted(set(qc_error_rules))}."
            ),
            metrics=base_metrics,
        )

    # 4. Rare-class protection (ADR-010): strict for cyclist; conditional for pedestrian
    if always_rare_hit and (
        eff > tp.auto_approve_max_composite
        or (vlm_dis is not None and vlm_dis > tp.auto_approve_max_vlm_disagreement)
        or lidar > tp.auto_approve_max_lidar_anomaly
    ):
        rules.append("RARE_CLASS_CYCLIST_PROTECT")
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.82,
            effective_score=eff,
            rules_triggered=rules,
            rationale="Scarce cyclist frame with non-trivial risk escalated for human review.",
            metrics=base_metrics,
        )

    if cond_rare_hit and (
        uncertainty >= tp.conditional_escalate_min_uncertainty
        or (vlm_dis is not None and vlm_dis > tp.auto_approve_max_vlm_disagreement)
    ):
        rules.append("CONDITIONAL_PEDESTRIAN_ESCALATE")
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=0.78,
            effective_score=eff,
            rules_triggered=rules,
            rationale="Pedestrian frame with elevated uncertainty or VLM disagreement escalated.",
            metrics=base_metrics,
        )

    # 5. Elevated disagreement / anomaly / composite -> high-value human review
    if (
        eff > tp.auto_approve_max_composite
        or lidar > tp.auto_approve_max_lidar_anomaly
        or (vlm_dis is not None and vlm_dis > tp.auto_approve_max_vlm_disagreement)
    ):
        if eff > tp.auto_approve_max_composite:
            rules.append("HIGH_EFFECTIVE_SCORE")
        if lidar > tp.auto_approve_max_lidar_anomaly:
            rules.append("LIDAR_ANOMALY_ABOVE_MAX")
        if vlm_dis is not None and vlm_dis > tp.auto_approve_max_vlm_disagreement:
            rules.append("VLM_DISAGREEMENT_ABOVE_MAX")
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="escalate_human",
            vlm_status=vlm_status,
            confidence=round(min(0.95, max(0.55, eff)), 3),
            effective_score=eff,
            rules_triggered=rules,
            rationale="Suspicious cross-modal or uncertainty signal routed to Review Gate.",
            metrics=base_metrics,
        )

    # 6. Clean low-risk frame: distinguish VLM-verified vs stage1-only (never conflate!)
    if vlm_status == "evaluated":
        return TriageItemVerdict(
            seq_id=seq_id,
            frame_id=frame_id,
            action="auto_approve",
            vlm_status=vlm_status,
            confidence=round(max(0.75, 1.0 - eff), 3),
            effective_score=eff,
            rules_triggered=["LOW_RISK_VLM_VERIFIED"],
            rationale="Zero QC errors and low uncertainty/LiDAR/VLM disagreement.",
            metrics=base_metrics,
        )

    return TriageItemVerdict(
        seq_id=seq_id,
        frame_id=frame_id,
        action="defer_stage1_only",
        vlm_status=vlm_status,
        confidence=round(max(0.60, 1.0 - eff), 3),
        effective_score=eff,
        rules_triggered=["STAGE1_ONLY_NOT_VLM_GATED"],
        rationale="Low Stage-1 risk, not VLM-gated; deferred without false VLM-verified stamp.",
        metrics=base_metrics,
    )


def _compute_untruncated_frame_qc_errors(
    ds_root: Path,
    seq_ids: set[str],
    cfg,
) -> tuple[
    dict[tuple[str, int], list[str]],
    dict[tuple[str, int], list[str]],
    dict[tuple[str, int], int],
]:
    """Compute untruncated per-frame classes, object counts, and hard QC error rules."""
    classes_map: dict[tuple[str, int], list[str]] = {}
    qc_err_map: dict[tuple[str, int], list[str]] = {}
    obj_count_map: dict[tuple[str, int], int] = {}
    ignore_set = set(cfg.dataset.ignore_classes)

    for seq_id in sorted(seq_ids):
        lbl_path = ds_root / "training" / "label_02" / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        frames, _ = parse_kitti_tracking_labels(lbl_path, cfg.dataset.class_map, ignore_set)
        for fid, objs in frames.items():
            classes_map[(seq_id, fid)] = sorted({o.canonical_class for o in objs})
            obj_count_map[(seq_id, fid)] = len(objs)

        calib_path = ds_root / "training" / "calib" / f"{seq_id}.txt"
        if not calib_path.is_file():
            for fid in frames:
                qc_err_map.setdefault((seq_id, fid), []).append("CALIB_MISSING")
            continue
        calib = parse_kitti_calib(calib_path)
        img_sz = resolve_sequence_image_size(ds_root, seq_id, cfg.dataset.image_size)
        flags = run_sequence_qc(
            seq_id=seq_id,
            frames_objects=frames,
            calib=calib,
            velodyne_loader=None,  # fast metadata+projection error check (untruncated)
            dataset_cfg=cfg.dataset,
            image_size=img_sz,
        )
        for fl in flags:
            if fl.severity == "error":
                qc_err_map.setdefault((seq_id, fl.frame_id), []).append(fl.rule_id)
    return classes_map, qc_err_map, obj_count_map


def triage_review_queue(
    project_root: Path,
    config_dir: Path | None = None,
    round_id: str = "round_current",
    apply: bool = False,
) -> dict[str, Any]:
    """Evaluate pending train_pool review queue candidates against DecisionPolicyConfig."""
    cfg_dir = config_dir or (project_root / "configs")
    cfg, sha_map = load_project_config(cfg_dir)
    policy_sha = sha_map.get("decision_policy", sha_map["bundle_sha256"])
    allowed_pool = set(cfg.dataset.sequence_split.train_pool)
    ds_root = project_root / cfg.dataset.root_dir

    reviews_dir = project_root / "logs" / "reviews"
    existing = load_review_decisions(reviews_dir, round_id)

    mq = _safe_json(project_root / "logs" / "runs" / "mining_queue.json")
    candidates: list[dict[str, Any]] = []
    source = "empty"
    if mq and mq.get("queue"):
        source = "mining_queue"
        for q in mq["queue"]:
            seq_id = str(q["seq_id"])
            if seq_id not in allowed_pool:
                continue
            candidates.append(dict(q))
    else:
        eda = _safe_json(project_root / "logs" / "runs" / "eda_summary.json")
        if eda:
            source = "eda_qc_fallback"
            seen: set[tuple[str, int]] = set()
            for flag in eda.get("qc_flags_sample", []):
                seq_id = str(flag["seq_id"])
                fid = int(flag["frame_id"])
                if seq_id not in allowed_pool or (seq_id, fid) in seen:
                    continue
                seen.add((seq_id, fid))
                candidates.append(
                    {
                        "seq_id": seq_id,
                        "frame_id": fid,
                        "composite_score": 0.9 if flag.get("severity") == "error" else 0.55,
                        "uncertainty_score": 0.5,
                        "lidar_anomaly_score": 0.5,
                        "vlm_disagreement_score": None,
                        "vlm_status": "not_gated",
                        "rationale": f"{flag.get('rule_id')}: {flag.get('message', '')}",
                    }
                )
                if len(candidates) >= 40:
                    break

    # Deterministic order prior to applying cap
    candidates.sort(key=lambda x: (str(x["seq_id"]), int(x["frame_id"])))
    queued_seqs = {str(c["seq_id"]) for c in candidates}
    classes_map, qc_err_map, obj_count_map = _compute_untruncated_frame_qc_errors(
        ds_root, queued_seqs, cfg
    )

    verdicts: list[TriageItemVerdict] = []
    counts = {
        "auto_approve": 0,
        "defer_stage1_only": 0,
        "auto_reject": 0,
        "escalate_human": 0,
        "skipped_human_reviewed": 0,
        "skipped_policy_reviewed": 0,
    }
    applied_count = 0
    cap = cfg.decision_policy.triage.max_auto_apply_per_run

    for item in candidates:
        seq_id = str(item["seq_id"])
        fid = int(item["frame_id"])
        prev = existing.get((seq_id, fid))
        if prev is not None:
            if prev.actor == "human":
                counts["skipped_human_reviewed"] += 1
            else:
                counts["skipped_policy_reviewed"] += 1
            continue

        verdict = triage_frame_candidate(
            seq_id=seq_id,
            frame_id=fid,
            signals=item,
            classes_present=classes_map.get((seq_id, fid), []),
            qc_error_rules=qc_err_map.get((seq_id, fid), []),
            allowed_train_pool=allowed_pool,
            policy=cfg.decision_policy,
            object_count=obj_count_map.get((seq_id, fid), 1),
        )
        verdicts.append(verdict)
        counts[verdict.action] += 1

        if apply and applied_count < cap and verdict.action in ("auto_approve", "auto_reject"):
            mapped = "approve" if verdict.action == "auto_approve" else "reject"
            append_review_decision(
                reviews_dir,
                ReviewDecision(
                    round_id=round_id,
                    seq_id=seq_id,
                    frame_id=fid,
                    decision=mapped,
                    actor="auto_policy",
                    policy_sha256=policy_sha,
                    notes=f"[decision_agent] {verdict.rationale}",
                ),
            )
            applied_count += 1

    evaluated_n = len(verdicts)
    auto_handled = counts["auto_approve"] + counts["auto_reject"]
    reduction_pct = round(auto_handled / evaluated_n * 100.0, 2) if evaluated_n > 0 else 0.0

    result: dict[str, Any] = {
        "round_id": round_id,
        "source": source,
        "dry_run": not apply,
        "policy_sha256": policy_sha,
        "max_auto_apply_per_run": cap,
        "applied_count": applied_count,
        "total_candidates": len(candidates),
        "evaluated_count": evaluated_n,
        "counts": counts,
        "human_workload_reduction_pct": reduction_pct,
        "verdicts": [v.model_dump() for v in verdicts],
    }

    if apply:
        append_decision_record(
            project_root / "logs" / "decisions",
            DecisionRecord(
                decision_id=f"triage-{uuid.uuid4().hex[:12]}",
                kind="triage",
                actor="auto_policy",
                verdict=f"APPLIED_{applied_count}",
                summary=(
                    f"round={round_id} applied={applied_count}/{evaluated_n} "
                    f"(approve={counts['auto_approve']}, reject={counts['auto_reject']}, "
                    f"escalate={counts['escalate_human']}, defer={counts['defer_stage1_only']})"
                ),
                policy_sha256=policy_sha,
                dry_run=False,
                details={"counts": counts, "source": source},
            ),
        )
    return result


def decide_next_pipeline_action(
    dashboard_state: dict[str, Any],
    policy: DecisionPolicyConfig,
    al_cfg: ActiveLearningConfig | None = None,
) -> PipelineActionDecision:
    """Determine the single highest-priority next action from real pipeline state."""
    layout = dashboard_state.get("dataset_layout") or {}
    eda = dashboard_state.get("eda_summary")
    yolo = dashboard_state.get("yolo_manifest")
    mq = dashboard_state.get("mining_queue")
    rev = dashboard_state.get("review_summary") or {}
    ev = dashboard_state.get("eval_report")

    if not layout.get("ready"):
        return PipelineActionDecision(
            action_id="DOWNLOAD_DATASET",
            title="Download & extract KITTI Tracking",
            risk="low",
            confidence=1.0,
            rationale="Dataset layout is incomplete on disk (requires 21/21 across 5 components).",
            blockers=["kitti_tracking_incomplete"],
            recommended_command="uv run autoloop download-kitti --execute --extract",
            evidence={"layout_ready": bool(layout.get("ready"))},
        )

    if not eda:
        return PipelineActionDecision(
            action_id="RUN_EDA",
            title="Run full KITTI EDA & Auto-QC",
            risk="low",
            confidence=1.0,
            rationale="Dataset is ready but logs/runs/eda_summary.json has not been generated.",
            blockers=["eda_summary_missing"],
            recommended_command="uv run autoloop eda",
            evidence={"dataset_ready": True},
        )

    # Strictly inspect train_pool ONLY (never val/golden_test!) to prevent calibration leakage
    train_split = (eda.get("by_split") or {}).get("train_pool") or {}
    train_objects = int(train_split.get("total_objects") or 0)
    train_qc_rules = train_split.get("qc_by_rule") or {}
    train_noisy = int(train_qc_rules.get("QC_DEPTH_NOISY", 0))
    noisy_ratio = (train_noisy / train_objects) if train_objects > 0 else 0.0
    if noisy_ratio > policy.orchestrator.max_qc_noisy_ratio_warning:
        return PipelineActionDecision(
            action_id="CALIBRATE_QC",
            title="Calibrate QC_DEPTH_NOISY threshold on train_pool",
            risk="medium",
            confidence=0.92,
            rationale=(
                f"train_pool QC_DEPTH_NOISY ratio is {noisy_ratio:.1%} "
                f"({train_noisy}/{train_objects}), exceeding "
                f"{policy.orchestrator.max_qc_noisy_ratio_warning:.0%} ceiling."
            ),
            blockers=["qc_noisy_uncalibrated"],
            recommended_command="uv run autoloop eda",
            evidence={"train_pool_noisy_ratio": round(noisy_ratio, 4)},
        )

    train_images = int(((yolo or {}).get("splits") or {}).get("train", {}).get("images_copied", 0))
    if not yolo or train_images == 0:
        return PipelineActionDecision(
            action_id="EXPORT_SEED_YOLO",
            title="Export YOLO Seed 10% dataset with images",
            risk="low",
            confidence=0.98,
            rationale="YOLO seed manifest or copied PNG images are missing.",
            blockers=["yolo_seed_missing"],
            recommended_command=(
                "uv run autoloop export-yolo --pool-fraction 0.10 --with-images "
                "--output-dir data/processed/yolo_seed10"
            ),
            evidence={"images_copied": train_images},
        )

    mq_count = int((mq or {}).get("selected_count") or 0)
    mq_source = str((mq or {}).get("source") or "")
    is_real_mq = mq_count > 0 and (
        mq_source == "real" if mq_source else mq_count > 4
    )
    total_reviewed = int(rev.get("total_reviewed") or 0)
    min_rev = policy.orchestrator.min_human_reviewed_before_next_round
    rounds = al_cfg.rounds if al_cfg else [0.10, 0.20, 0.30]
    ev_round = (ev or {}).get("round_id")
    mq_round = (mq or {}).get("round_id")
    round_ready = (not ev) or (mq_round is not None and ev_round != mq_round)

    if not ev and not is_real_mq:
        return PipelineActionDecision(
            action_id="TRAIN_SEED_COLAB",
            title="Train Seed YOLO11s on Colab T4",
            risk="medium",
            confidence=0.95,
            rationale=(
                f"Local KITTI data ({train_images} seed train PNGs), QC calibration "
                f"(train_pool noisy={noisy_ratio:.1%}), and 4D checks are complete; "
                "next bottleneck is first real student checkpoint & VLM mining run."
            ),
            blockers=["seed_model_untrained"],
            recommended_command="python training/colab/01_train_yolo11_seed.py",
            evidence={
                "seed_train_images": train_images,
                "train_pool_noisy_ratio": round(noisy_ratio, 4),
                "target_rounds": rounds,
            },
        )

    if is_real_mq and total_reviewed < min_rev:
        return PipelineActionDecision(
            action_id="REVIEW_ESCALATED_FRAMES",
            title="Triage & review escalated mining queue",
            risk="low",
            confidence=0.90,
            rationale=(
                f"Mining queue has {mq_count} frames; reviewed={total_reviewed} < "
                f"minimum {min_rev} before building the next Active Learning round."
            ),
            blockers=["human_review_pending"],
            recommended_command="uv run autoloop decide --mode triage --dry-run",
            evidence={"mining_queue_count": mq_count, "total_reviewed": total_reviewed},
        )

    if is_real_mq and total_reviewed >= min_rev and round_ready:
        next_frac = rounds[1] if len(rounds) > 1 else 0.20
        return PipelineActionDecision(
            action_id="BUILD_NEXT_AL_ROUND",
            title=f"Build next Active Learning round ({int(next_frac * 100)}%)",
            risk="medium",
            confidence=0.88,
            rationale=(
                f"Review threshold met ({total_reviewed} >= {min_rev}); ready to merge "
                "Gold GT replay with mined frames."
            ),
            blockers=[],
            recommended_command=(
                f"uv run autoloop build-round --round-id round_r2_al "
                f"--target-fraction {next_frac:.2f} --strategy al --with-images"
            ),
            evidence={"total_reviewed": total_reviewed, "next_fraction": next_frac},
        )

    return PipelineActionDecision(
        action_id="EVALUATE_RELEASE_GATE",
        title="Run release gate & ONNX deployment check",
        risk="medium",
        confidence=0.90,
        rationale="Evaluation report detected; validate slice non-regression and ONNX budget.",
        blockers=[],
        recommended_command="uv run autoloop decide --mode release",
        evidence={"eval_split": (ev or {}).get("split")},
    )


def _extract_onnx_p95_ms(
    onnx_bench: dict[str, Any] | None,
    onnx_profile: str = "default",
) -> tuple[float | None, str | None]:
    """Extract p95_ms strictly without cherry-picking min() across variants (R2-06)."""
    if not onnx_bench:
        return None, None
    provider = str(onnx_bench.get("provider") or "").lower()
    if provider:
        if onnx_profile.startswith("gpu_") and not any(
            k in provider for k in ("cuda", "tensorrt", "gpu", "dml")
        ):
            return None, f"ONNX provider '{provider}' mismatches profile '{onnx_profile}'"
        if onnx_profile.startswith("cpu_") and "cpu" not in provider:
            return None, f"ONNX provider '{provider}' mismatches profile '{onnx_profile}'"

    if "p95_ms" in onnx_bench:
        try:
            val = float(onnx_bench["p95_ms"])
            return (val, None) if math.isfinite(val) else (None, "Non-finite ONNX p95_ms")
        except (TypeError, ValueError):
            return None, "Invalid ONNX p95_ms"

    variants = onnx_bench.get("variants")
    if isinstance(variants, list):
        if len(variants) == 1 and isinstance(variants[0], dict) and "p95_ms" in variants[0]:
            try:
                val = float(variants[0]["p95_ms"])
                return (val, None) if math.isfinite(val) else (None, "Non-finite variant p95_ms")
            except (TypeError, ValueError):
                return None, "Invalid variant p95_ms"
        if len(variants) > 1:
            return None, "Ambiguous multi-variant ONNX benchmark; select one variant explicitly"
    return None, None


def decide_model_release(
    baseline_report: dict[str, Any] | None,
    candidate_report: dict[str, Any] | None,
    onnx_bench: dict[str, Any] | None,
    policy: DecisionPolicyConfig,
    al_cfg: ActiveLearningConfig,
    onnx_profile: str = "default",
) -> ReleaseDecision:
    """Apply fail-closed model release gate using single-source ActiveLearningConfig thresholds."""
    if baseline_report is None or candidate_report is None:
        return ReleaseDecision(
            verdict="PENDING",
            risk="low",
            rationale="Waiting for baseline and candidate evaluation reports.",
            rules_triggered=["REPORTS_MISSING"],
            onnx_profile=onnx_profile,
        )

    rg = policy.release_gate
    max_easy_drop = al_cfg.regression_gate.max_easy_map_drop
    gate = check_regression_gate(
        baseline_report, candidate_report, max_easy_map_drop=max_easy_drop
    )
    deltas = dict(gate.get("deltas") or {})
    triggered: list[str] = []

    if not gate.get("passed"):
        triggered.append("REGRESSION_GATE_FAILED")
        return ReleaseDecision(
            verdict="ROLLBACK",
            risk="high",
            rationale=str(gate.get("reason", "Regression gate failed")),
            rules_triggered=triggered,
            deltas=deltas,
            onnx_profile=onnx_profile,
            gate_details=gate,
        )

    # Per-class regression floor prevents car gains from masking cyclist/pedestrian collapse
    base_pc = (baseline_report.get("overall") or {}).get("per_class") or {}
    cand_pc = (candidate_report.get("overall") or {}).get("per_class") or {}
    for cls_name, b_metrics in base_pc.items():
        if int(b_metrics.get("gt_count", 0)) == 0:
            continue
        if cls_name not in cand_pc:
            triggered.append(f"CLASS_MISSING_{cls_name.upper()}")
            return ReleaseDecision(
                verdict="ROLLBACK",
                risk="high",
                rationale=f"Baseline class '{cls_name}' missing from candidate per_class.",
                rules_triggered=triggered,
                deltas=deltas,
                onnx_profile=onnx_profile,
                gate_details=gate,
            )
        b_ap = float(b_metrics.get("ap50", 0.0))
        c_ap = float(cand_pc[cls_name].get("ap50", 0.0))
        cls_delta = round(c_ap - b_ap, 4)
        deltas[f"class_{cls_name}"] = cls_delta
        if cls_delta < -rg.max_per_class_map_drop:
            triggered.append(f"CLASS_COLLAPSE_{cls_name.upper()}")
            return ReleaseDecision(
                verdict="ROLLBACK",
                risk="high",
                rationale=(
                    f"Per-class collapse on '{cls_name}': ΔAP50={cls_delta:+.4f} "
                    f"< -{rg.max_per_class_map_drop:.4f}"
                ),
                rules_triggered=triggered,
                deltas=deltas,
                onnx_profile=onnx_profile,
                gate_details=gate,
            )

    p95_ms, onnx_err = _extract_onnx_p95_ms(onnx_bench, onnx_profile=onnx_profile)
    if onnx_err is not None:
        triggered.append("ONNX_BENCH_INVALID_OR_AMBIGUOUS")
        return ReleaseDecision(
            verdict="HOLD_FOR_REVIEW",
            risk="medium",
            rationale=onnx_err,
            rules_triggered=triggered,
            deltas=deltas,
            onnx_profile=onnx_profile,
            gate_details=gate,
        )
    budget_ms = float(
        rg.onnx_p95_budgets_ms.get(onnx_profile, rg.onnx_p95_budgets_ms.get("default", 25.0))
    )
    if p95_ms is not None and p95_ms > budget_ms:
        triggered.append("ONNX_P95_BUDGET_EXCEEDED")
        return ReleaseDecision(
            verdict="ROLLBACK",
            risk="high",
            rationale=(
                f"ONNX p95 latency {p95_ms:.2f}ms exceeds '{onnx_profile}' "
                f"budget ({budget_ms:.2f}ms)."
            ),
            rules_triggered=triggered,
            deltas=deltas,
            onnx_p95_ms=p95_ms,
            onnx_profile=onnx_profile,
            gate_details=gate,
        )

    if p95_ms is None and rg.require_onnx_benchmark:
        triggered.append("ONNX_BENCHMARK_MISSING")
        return ReleaseDecision(
            verdict="HOLD_FOR_REVIEW",
            risk="medium",
            rationale="ONNX latency benchmark is required by policy before promotion.",
            rules_triggered=triggered,
            deltas=deltas,
            onnx_profile=onnx_profile,
            gate_details=gate,
        )

    gain_metric = rg.min_gain_metric
    observed_gain = float(deltas.get(gain_metric, deltas.get("overall", 0.0)))
    if observed_gain < rg.min_hard_or_overall_gain:
        triggered.append("INSUFFICIENT_GAIN")
        return ReleaseDecision(
            verdict="HOLD_FOR_REVIEW",
            risk="medium",
            rationale=(
                f"'{gain_metric}' ΔmAP50={observed_gain:+.4f} is below minimum promotion "
                f"gain ({rg.min_hard_or_overall_gain:+.4f})."
            ),
            rules_triggered=triggered,
            deltas=deltas,
            onnx_p95_ms=p95_ms,
            onnx_profile=onnx_profile,
            gate_details=gate,
        )

    triggered.append("ALL_GATES_PASSED")
    return ReleaseDecision(
        verdict="PROMOTE",
        risk="low",
        rationale=(
            f"Passed easy non-regression, per-class floor, '{gain_metric}' gain "
            f"({observed_gain:+.4f}), and latency checks."
        ),
        rules_triggered=triggered,
        deltas=deltas,
        onnx_p95_ms=p95_ms,
        onnx_profile=onnx_profile,
        gate_details=gate,
    )


def build_decision_agent_state(
    project_root: Path,
    config_dir: Path | None = None,
    round_id: str = "round_current",
) -> dict[str, Any]:
    """Assemble live Decision Agent payload for CLI and Control Tower View 08."""
    cfg_dir = config_dir or (project_root / "configs")
    cfg, sha_map = load_project_config(cfg_dir)
    policy_sha = sha_map.get("decision_policy", sha_map["bundle_sha256"])
    ds_root = project_root / cfg.dataset.root_dir

    layout = verify_kitti_tracking_layout(ds_root)
    eda = _safe_json(project_root / "logs" / "runs" / "eda_summary.json")
    yolo = _safe_json(project_root / "data" / "processed" / "yolo_seed10" / "export_manifest.json")
    mq = _safe_json(project_root / "logs" / "runs" / "mining_queue.json")
    ev = _safe_json(project_root / "logs" / "runs" / "eval_report.json")
    ob = _safe_json(project_root / "logs" / "runs" / "onnx_bench.json")
    base_ev = _safe_json(project_root / "logs" / "runs" / "eval_baseline.json")
    try:
        rev_sum = summarize_review_ledger(project_root / "logs" / "reviews", round_id)
    except Exception:
        rev_sum = {
            "round_id": round_id,
            "total_reviewed": 0,
            "counts": {"approve": 0, "reject": 0, "flag": 0},
        }

    state_view = {
        "dataset_layout": layout,
        "eda_summary": eda,
        "yolo_manifest": yolo,
        "mining_queue": mq,
        "review_summary": rev_sum,
        "eval_report": ev,
    }
    next_action = decide_next_pipeline_action(
        state_view, cfg.decision_policy, al_cfg=cfg.active_learning
    )
    triage = triage_review_queue(
        project_root=project_root, config_dir=cfg_dir, round_id=round_id, apply=False
    )
    release = decide_model_release(
        baseline_report=base_ev,
        candidate_report=ev,
        onnx_bench=ob,
        policy=cfg.decision_policy,
        al_cfg=cfg.active_learning,
    )
    ledger_records = load_decision_records(project_root / "logs" / "decisions", limit=25)

    return {
        "policy_version": cfg.decision_policy.policy_version,
        "policy_sha256": policy_sha,
        "max_easy_map_drop": cfg.active_learning.regression_gate.max_easy_map_drop,
        "vlm_gate_top_fraction": cfg.active_learning.vlm_gate_top_fraction,
        "policy": cfg.decision_policy.model_dump(),
        "next_action": next_action.model_dump(),
        "triage": triage,
        "release": release.model_dump(),
        "ledger": [r.model_dump() for r in ledger_records],
    }
