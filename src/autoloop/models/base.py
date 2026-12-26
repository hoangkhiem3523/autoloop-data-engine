"""Abstract adapter interfaces keeping training/inference engines swappable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autoloop.core.schemas import Box2D, Box3D


@dataclass(frozen=True)
class Detection2D:
    canonical_class: str
    score: float
    box2d: Box2D
    class_probs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Detection3D:
    canonical_class: str
    score: float
    box3d: Box3D


@dataclass(frozen=True)
class CriticFeedback:
    """Structured output returned by a VLM Critic (e.g., Qwen2.5-VL) on gated frames."""

    frame_id: int
    proposed_boxes: list[Detection2D]
    disagreement_score: float
    rationale: str
    raw_response: dict[str, Any] = field(default_factory=dict)


class BaseDetector2D(ABC):
    """Adapter contract for 2D detectors (e.g., YOLO11s, RT-DETR)."""

    @abstractmethod
    def predict(self, image_path: Path, conf_threshold: float = 0.25) -> list[Detection2D]:
        raise NotImplementedError

    @abstractmethod
    def train(self, data_yaml: Path, epochs: int, output_dir: Path) -> Path:
        raise NotImplementedError


class BaseDetector3D(ABC):
    """Adapter contract for 3D detectors (e.g., PointPillars via OpenPCDet or MMDet3D)."""

    @abstractmethod
    def predict(
        self, velodyne_path: Path, calib_path: Path, score_threshold: float = 0.3
    ) -> list[Detection3D]:
        raise NotImplementedError

    @abstractmethod
    def train(self, config_path: Path, epochs: int, output_dir: Path) -> Path:
        raise NotImplementedError


class BaseVLMCritic(ABC):
    """Adapter contract for VLM semantic critics (e.g., Qwen2.5-VL-3B / 7B-4bit)."""

    @abstractmethod
    def critique(
        self, image_path: Path, frame_id: int, student_preds: list[Detection2D]
    ) -> CriticFeedback:
        raise NotImplementedError
