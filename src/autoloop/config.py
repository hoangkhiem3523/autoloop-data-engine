"""Configuration loading, Pydantic validation, and SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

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
    max_easy_map_drop: float = Field(default=0.005, ge=0.0, le=1.0)
    max_per_class_map_drop: float = Field(default=0.030, ge=0.0, le=1.0)


class ActiveLearningConfig(BaseModel):
    seed: int
    temporal_min_stride_frames: int = Field(ge=1)
    vlm_gate_top_fraction: float = Field(gt=0.0, le=1.0)
    operating_conf_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    candidate_conf_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    vru_class_weight: float = Field(default=1.5, ge=1.0, le=5.0)
    uncertainty_decay_scale: float = Field(default=0.25, gt=0.0)
    lidar_corridor_half_width_m: float = Field(default=4.5, gt=0.0)
    lidar_corridor_z_min_m: float = Field(default=3.0, gt=0.0)
    lidar_corridor_z_max_m: float = Field(default=35.0, gt=0.0)
    lidar_corridor_y_min_m: float = Field(default=-1.0)
    lidar_corridor_y_max_m: float = Field(default=1.35)
    lidar_corridor_cell_size_m: float = Field(default=0.5, gt=0.0)
    lidar_corridor_min_pts_per_cell: int = Field(default=5, ge=1)
    scoring_weights: ScoringWeights
    regression_gate: RegressionGateConfig

    @model_validator(mode="after")
    def _validate_corridor_bounds(self) -> ActiveLearningConfig:
        if self.lidar_corridor_z_min_m >= self.lidar_corridor_z_max_m:
            raise ValueError("lidar_corridor_z_min_m must be < lidar_corridor_z_max_m")
        if self.lidar_corridor_y_min_m >= self.lidar_corridor_y_max_m:
            raise ValueError("lidar_corridor_y_min_m must be < lidar_corridor_y_max_m")
        return self


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs/runs"
    manifest_dir: str = "logs/manifests"
    console_rich: bool = True
    jsonl_enabled: bool = True


class ProjectConfig(BaseModel):
    dataset: DatasetConfig
    active_learning: ActiveLearningConfig
    logging: LoggingConfig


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

    cfg = ProjectConfig(
        dataset=DatasetConfig.model_validate(raw_map["dataset"]),
        active_learning=ActiveLearningConfig.model_validate(raw_map["active_learning"]),
        logging=LoggingConfig.model_validate(raw_map["logging"]),
    )
    sha_map["bundle_sha256"] = compute_dict_sha256(
        {k: sha_map[k] for k in sorted(sha_map)}
    )
    return cfg, sha_map
