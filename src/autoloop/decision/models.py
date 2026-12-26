"""Pydantic v2 schemas for AutoLoop Decision Engine verdicts and audit records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

TriageAction = Literal[
    "auto_approve",
    "defer_stage1_only",
    "auto_reject",
    "escalate_human",
]
VlmStatus = Literal["evaluated", "not_gated", "error"]
ReleaseVerdict = Literal["PROMOTE", "HOLD_FOR_REVIEW", "ROLLBACK", "PENDING"]
RiskLevel = Literal["low", "medium", "high"]


class TriageItemVerdict(BaseModel):
    """Explainable decision verdict for a single train_pool review candidate."""

    seq_id: str = Field(pattern=r"^\d{4}\z")
    frame_id: int = Field(ge=0)
    action: TriageAction
    vlm_status: VlmStatus = "not_gated"
    confidence: float = Field(ge=0.0, le=1.0)
    effective_score: float = Field(ge=0.0, le=1.0)
    rules_triggered: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=512)
    metrics: dict[str, Any] = Field(default_factory=dict)


class PipelineActionDecision(BaseModel):
    """Next recommended action emitted by the closed-loop pipeline orchestrator."""

    action_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=128)
    risk: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=1024)
    blockers: list[str] = Field(default_factory=list)
    recommended_command: str = Field(default="", max_length=512)
    evidence: dict[str, Any] = Field(default_factory=dict)


class ReleaseDecision(BaseModel):
    """Fail-closed model release gate decision."""

    verdict: ReleaseVerdict
    risk: RiskLevel
    rationale: str = Field(min_length=1, max_length=1024)
    rules_triggered: list[str] = Field(default_factory=list)
    deltas: dict[str, float] = Field(default_factory=dict)
    onnx_p95_ms: float | None = None
    onnx_profile: str = "default"
    gate_details: dict[str, Any] = Field(default_factory=dict)


class DecisionRecord(BaseModel):
    """Immutable audit record appended to logs/decisions/decision_ledger.jsonl."""

    decision_id: str = Field(min_length=1, max_length=96)
    kind: Literal["next_action", "triage", "release"]
    actor: Literal["auto_policy", "human"] = "auto_policy"
    verdict: str = Field(min_length=1, max_length=64)
    summary: str = Field(min_length=1, max_length=512)
    policy_sha256: str = Field(default="", max_length=64)
    dry_run: bool = True
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
