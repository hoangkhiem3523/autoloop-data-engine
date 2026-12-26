"""Configuration loading, Pydantic validation, and SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SequenceSplitConfig(BaseModel):
    """Strictly disjoint sequence-level dataset split."""

    train_pool: list[str] = Field(min_length=1)
    val: list[str] = Field(min_length=1)
    golden_test: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_non_empty_strings(self) -> SequenceSplitConfig:
        for name in ("train_pool", "val", "golden_test"):
            values = getattr(self, name)
            if any(not s.strip() for s in values):
                raise ValueError(f"sequence_split.{name} contains empty sequence id")
        return self


class KittiDifficultyRule(BaseModel):
    min_height_px: float = Field(gt=0)
    max_occlusion: int = Field(ge=0, le=3)
    max_truncation: float = Field(ge=0.0, le=1.0)


class SliceConfig(BaseModel):
    far_distance_m: float = Field(gt=0)
    small_box_height_px: float = Field(gt=0)
    kitti_easy: KittiDifficultyRule
    kitti_moderate: KittiDifficultyRule
    kitti_hard: KittiDifficultyRule


class GeometryConfig(BaseModel):
    z_cut_max_m: float = Field(ge=0.0)
    z_cut_height_ratio: float = Field(ge=0.0, le=1.0)
    min_depth_m: float = Field(gt=0.0)
    max_depth_m: float = Field(gt=0.0)
    min_lidar_pts_in_2d_box: int = Field(ge=1)
    max_depth_iqr_m: float = Field(gt=0.0)
    depth_core_crop_ratio: float = Field(default=1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_depth_range(self) -> GeometryConfig:
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("geometry.min_depth_m must be < geometry.max_depth_m")
        return self


class QCConfig(BaseModel):
    min_box_width_px: float = Field(gt=0.0)
    min_box_height_px: float = Field(gt=0.0)
    min_proj_2d_iou: float = Field(ge=0.0, le=1.0)
    max_frame_jump_m: float = Field(gt=0.0)
    max_size_jump_ratio: float = Field(gt=0.0)


class DatasetConfig(BaseModel):
    dataset_name: str
    root_dir: str
    image_size: tuple[int, int]
    canonical_classes: list[str] = Field(min_length=1)
    class_map: dict[str, str]
    ignore_classes: list[str] = Field(default_factory=list)
    ignore_eval_map: dict[str, str] = Field(default_factory=dict)
    sequence_split: SequenceSplitConfig
    slices: SliceConfig
    geometry: GeometryConfig
    qc: QCConfig

    @model_validator(mode="after")
    def _validate_class_map_targets(self) -> DatasetConfig:
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError(f"dataset.image_size must be positive, got {self.image_size}")
        allowed = set(self.canonical_classes)
        unknown = {v for v in self.class_map.values() if v not in allowed}
        if unknown:
            raise ValueError(f"class_map targets not in canonical_classes: {sorted(unknown)}")
        invalid_ig = {v for v in self.ignore_eval_map.values() if v not in (allowed | {"*"})}
        if invalid_ig:
            raise ValueError(
                f"ignore_eval_map targets must be '*' or canonical class: {sorted(invalid_ig)}"
            )
        return self


class ScoringWeights(BaseModel):
    uncertainty: float = Field(ge=0.0, le=1.0)
    lidar_depth_anomaly: float = Field(ge=0.0, le=1.0)
    vlm_disagreement: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> ScoringWeights:
        total = self.uncertainty + self.lidar_depth_anomaly + self.vlm_disagreement
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"scoring_weights must sum to 1.0, got {total:.6f}")
        return self


class RegressionGateConfig(BaseModel):
    max_easy_map_drop: float = Field(ge=0.0, le=1.0)


class ActiveLearningConfig(BaseModel):
    seed: int
    rounds: list[float] = Field(min_length=1)
    temporal_min_stride_frames: int = Field(ge=1)
    vlm_gate_top_fraction: float = Field(gt=0.0, le=1.0)
    scoring_weights: ScoringWeights
    human_review_top_fraction: float = Field(gt=0.0, le=1.0)
    replay_mix_ratio: float = Field(ge=0.0, le=1.0)
    regression_gate: RegressionGateConfig

    @model_validator(mode="after")
    def _validate_rounds(self) -> ActiveLearningConfig:
        if any(r <= 0.0 or r > 1.0 for r in self.rounds):
            raise ValueError("active_learning.rounds values must be in (0, 1]")
        if self.rounds != sorted(self.rounds):
            raise ValueError("active_learning.rounds must be sorted ascending")
        return self


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs/runs"
    manifest_dir: str = "logs/manifests"
    console_rich: bool = True
    jsonl_enabled: bool = True


class TriagePolicyConfig(BaseModel):
    auto_approve_max_composite: float = Field(default=0.25, ge=0.0, le=1.0)
    auto_approve_max_vlm_disagreement: float = Field(default=0.15, ge=0.0, le=1.0)
    auto_approve_max_lidar_anomaly: float = Field(default=0.15, ge=0.0, le=1.0)
    auto_approve_require_zero_qc_errors: bool = True
    auto_reject_on_degenerate_2d: bool = True
    always_escalate_classes: list[str] = Field(default_factory=lambda: ["cyclist"])
    conditional_escalate_classes: list[str] = Field(default_factory=lambda: ["pedestrian"])
    conditional_escalate_min_uncertainty: float = Field(default=0.35, ge=0.0, le=1.0)
    rare_class_boost: float = Field(default=0.15, ge=0.0, le=1.0)
    max_auto_apply_per_run: int = Field(default=100, ge=1, le=10000)


class ReleaseGatePolicyConfig(BaseModel):
    min_gain_metric: Literal["overall", "hard", "far", "occluded"] = "hard"
    min_hard_or_overall_gain: float = Field(default=0.005, ge=0.0, le=1.0)
    max_per_class_map_drop: float = Field(default=0.030, ge=0.0, le=1.0)
    onnx_p95_budgets_ms: dict[str, float] = Field(
        default_factory=lambda: {"default": 25.0, "gpu_640": 15.0, "cpu_640": 120.0}
    )
    require_onnx_benchmark: bool = False

    @model_validator(mode="after")
    def _validate_budgets(self) -> ReleaseGatePolicyConfig:
        for prof, val in self.onnx_p95_budgets_ms.items():
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"onnx_p95_budgets_ms[{prof!r}] must be finite and > 0, got {val}")
        return self


class OrchestratorPolicyConfig(BaseModel):
    max_qc_noisy_ratio_warning: float = Field(default=0.25, gt=0.0, le=1.0)
    min_human_reviewed_before_next_round: int = Field(default=1, ge=0)


class DecisionPolicyConfig(BaseModel):
    policy_version: str = Field(default="1.1.0", min_length=1, max_length=32)
    triage: TriagePolicyConfig = Field(default_factory=TriagePolicyConfig)
    release_gate: ReleaseGatePolicyConfig = Field(default_factory=ReleaseGatePolicyConfig)
    orchestrator: OrchestratorPolicyConfig = Field(default_factory=OrchestratorPolicyConfig)


class ProjectConfig(BaseModel):
    dataset: DatasetConfig
    active_learning: ActiveLearningConfig
    logging: LoggingConfig
    decision_policy: DecisionPolicyConfig = Field(default_factory=DecisionPolicyConfig)


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dict_sha256(data: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable dict."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def load_project_config(config_dir: Path = Path("configs")) -> tuple[ProjectConfig, dict[str, str]]:
    """Load and validate all YAML configs along with per-file and bundle SHA-256 digests."""
    files = {
        "dataset": config_dir / "dataset.yaml",
        "active_learning": config_dir / "active_learning.yaml",
        "logging": config_dir / "logging.yaml",
    }
    raw_map: dict[str, dict[str, Any]] = {}
    sha_map: dict[str, str] = {}
    for key, path in files.items():
        raw_map[key] = _load_yaml(path)
        sha_map[key] = compute_file_sha256(path)

    policy_path = config_dir / "decision_policy.yaml"
    if policy_path.is_file():
        policy_raw = _load_yaml(policy_path)
        policy_cfg = DecisionPolicyConfig.model_validate(policy_raw)
        sha_map["decision_policy"] = compute_file_sha256(policy_path)
    else:
        policy_cfg = DecisionPolicyConfig()

    cfg = ProjectConfig(
        dataset=DatasetConfig.model_validate(raw_map["dataset"]),
        active_learning=ActiveLearningConfig.model_validate(raw_map["active_learning"]),
        logging=LoggingConfig.model_validate(raw_map["logging"]),
        decision_policy=policy_cfg,
    )
    sha_map["bundle_sha256"] = compute_dict_sha256(
        {k: sha_map[k] for k in sorted(sha_map)}
    )
    return cfg, sha_map
