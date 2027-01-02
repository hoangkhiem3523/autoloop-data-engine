"""Configuration loading, Pydantic validation, and SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import json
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


class Refiner4DConfig(BaseModel):
    """Parameters for 4D offboard prelabel cleanup prior to CVAT import."""

    dt_sec: float = Field(default=0.1, gt=0.0)
    rts_process_noise: float = Field(default=1.5, gt=0.0)
    rts_meas_noise: float = Field(default=0.25, gt=0.0)
    yaw_smooth_window: int = Field(default=5, ge=1)
    heading_min_speed_mps: float = Field(default=1.2, gt=0.0)
    size_lock_top_density_frac: float = Field(default=0.45, gt=0.0, le=1.0)
    max_stitch_gap_frames: int = Field(default=10, ge=1)
    stitch_max_dist_m: float = Field(default=2.8, gt=0.0)
    stitch_max_size_diff_ratio: float = Field(default=0.35, gt=0.0)
    gap_fill_max_bev_iou: float = Field(default=0.25, ge=0.0, le=1.0)
    min_track_pts_to_keep: float = Field(default=2.0, ge=0.0)
    ghost_max_range_m: float = Field(default=42.0, gt=0.0)
    multisweep_window_radius: int = Field(default=5, ge=1)


class TrackTriageConfig(BaseModel):
    """Parameters for track-level Auto-QC triage (AUTO_OK vs REVIEW_TRACK)."""

    max_bev_overlap_iou: float = Field(default=0.25, ge=0.0, le=1.0)
    near_range_m: float = Field(default=35.0, gt=0.0)
    min_box_lidar_pts_near: int = Field(default=5, ge=1)
    max_roof_gap_m: float = Field(default=0.38, gt=0.0)
    max_halo_spill_ratio: float = Field(default=0.45, gt=0.0, le=1.0)
    halo_margin_m: float = Field(default=0.75, gt=0.0)
    max_frame_jump_m: float = Field(default=4.5, gt=0.0)
    max_yaw_jump_rad: float = Field(default=0.85, gt=0.0)
    auto_ok_risk_threshold: float = Field(default=0.22, ge=0.0, le=1.0)


class MissingIdConfig(BaseModel):
    """Parameters for 4D multi-frame unboxed point-cluster Missing-ID mining."""

    roi_x_velo_m: tuple[float, float] = (3.0, 42.0)
    roi_y_velo_m: tuple[float, float] = (-9.0, 9.0)
    roi_z_velo_m: tuple[float, float] = (-2.5, 4.5)
    ground_grid_m: float = Field(default=2.0, gt=0.0)
    ground_height_margin_m: float = Field(default=0.28, gt=0.0)
    overhead_min_height_m: float = Field(default=2.65, gt=1.5)
    overhead_max_pts: int = Field(default=5, ge=1)
    box_exclusion_margin_m: float = Field(default=0.40, ge=0.0)
    cluster_cell_size_m: float = Field(default=0.50, gt=0.0)
    min_cluster_pts: int = Field(default=15, ge=3)
    min_static_car_pts: int = Field(default=35, ge=5)
    min_moving_disp_m: float = Field(default=1.0, gt=0.0)
    min_cluster_extent_m: tuple[float, float, float] = (0.45, 0.40, 0.70)
    max_cluster_extent_m: tuple[float, float, float] = (6.5, 3.0, 2.6)
    min_persistence_frames: int = Field(default=5, ge=1)
    max_assoc_gap_frames: int = Field(default=2, ge=1)
    assoc_max_dist_m: float = Field(default=2.2, gt=0.0)

    @model_validator(mode="after")
    def _validate_roi_bounds(self) -> MissingIdConfig:
        if self.roi_x_velo_m[0] >= self.roi_x_velo_m[1]:
            raise ValueError("missing_id.roi_x_velo_m min must be < max")
        if self.roi_y_velo_m[0] >= self.roi_y_velo_m[1]:
            raise ValueError("missing_id.roi_y_velo_m min must be < max")
        if self.roi_z_velo_m[0] >= self.roi_z_velo_m[1]:
            raise ValueError("missing_id.roi_z_velo_m min must be < max")
        return self


class RegressionGateConfig(BaseModel):
    max_easy_map_drop: float = Field(default=0.005, ge=0.0, le=1.0)
    max_per_class_map_drop: float = Field(default=0.030, ge=0.0, le=1.0)


class RaySym4DConfig(BaseModel):
    """Parameters for RaySym-4D offboard occlusion recovery on frozen 3D detectors."""

    tau_low: float = Field(default=0.06, ge=0.0, le=1.0)
    tau_high: float = Field(default=0.40, ge=0.0, le=1.0)
    tau_free_space: float = Field(default=0.45, ge=0.0, le=1.0)
    tau_shadow: float = Field(default=0.18, ge=0.0, le=1.0)
    tau_requery: float = Field(default=0.50, ge=0.0, le=1.0)
    min_score_gain: float = Field(default=0.12, ge=0.0, le=1.0)
    ray_az_res_deg: float = Field(default=0.25, gt=0.0)
    ray_el_res_deg: float = Field(default=0.45, gt=0.0)
    ray_margin_m: float = Field(default=0.40, gt=0.0)
    sweep_window_radius: int = Field(default=8, ge=1)
    max_added_pts_per_obj: int = Field(default=96, ge=8)
    voxel_dedup_m: float = Field(default=0.08, gt=0.0)
    min_type_b_frames: int = Field(default=3, ge=2)
    assoc_max_dist_m: float = Field(default=2.6, gt=0.0)
    max_gap_frames: int = Field(default=10, ge=1)
    requery_match_bev_iou: float = Field(default=0.35, ge=0.0, le=1.0)
    enable_symmetry: bool = True
    research_val_seqs: list[str] = Field(default_factory=lambda: ["0004", "0017"])
    research_test_seqs: list[str] = Field(
        default_factory=lambda: ["0002", "0007", "0009", "0015"]
    )


class Prelabel3DConfig(BaseModel):
    seed: int = 42
    refiner: Refiner4DConfig = Field(default_factory=Refiner4DConfig)
    triage: TrackTriageConfig = Field(default_factory=TrackTriageConfig)
    missing_id: MissingIdConfig = Field(default_factory=MissingIdConfig)
    raysym_4d: RaySym4DConfig = Field(default_factory=RaySym4DConfig)
    regression_gate: RegressionGateConfig = Field(default_factory=RegressionGateConfig)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs/runs"
    manifest_dir: str = "logs/manifests"
    console_rich: bool = True
    jsonl_enabled: bool = True


class ProjectConfig(BaseModel):
    dataset: DatasetConfig
    prelabel_3d: Prelabel3DConfig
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
        "prelabel_3d": config_dir / "prelabel_3d.yaml",
        "logging": config_dir / "logging.yaml",
    }
    raw_map: dict[str, dict[str, Any]] = {}
    sha_map: dict[str, str] = {}
    for key, path in files.items():
        raw_map[key] = _load_yaml(path)
        sha_map[key] = compute_file_sha256(path)

    cfg = ProjectConfig(
        dataset=DatasetConfig.model_validate(raw_map["dataset"]),
        prelabel_3d=Prelabel3DConfig.model_validate(raw_map["prelabel_3d"]),
        logging=LoggingConfig.model_validate(raw_map["logging"]),
    )
    sha_map["bundle_sha256"] = compute_dict_sha256(
        {k: sha_map[k] for k in sorted(sha_map)}
    )
    return cfg, sha_map
