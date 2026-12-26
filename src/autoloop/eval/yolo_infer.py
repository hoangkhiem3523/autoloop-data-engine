"""Batched Ultralytics YOLO/ONNX inference producing schema-verified AutoLoop predictions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from autoloop.config import DatasetConfig


def format_ultralytics_boxes(
    xyxy: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    canonical_classes: list[str],
) -> list[dict[str, Any]]:
    """Convert raw detection arrays into canonical AutoLoop detection dicts."""
    dets: list[dict[str, Any]] = []
    if xyxy.size == 0:
        return dets
    for row, conf, cid in zip(xyxy, confs, cls_ids, strict=False):
        idx = int(cid)
        if not (0 <= idx < len(canonical_classes)):
            continue
        x1, y1, x2, y2 = (float(v) for v in row[:4])
        c_val = float(conf)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, c_val)):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        dets.append(
            {
                "canonical_class": canonical_classes[idx],
                "score": round(min(1.0, max(0.0, c_val)), 5),
                "box2d": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
    return dets


def _split_sequences(dataset_cfg: DatasetConfig, split: str) -> list[str]:
    if split == "train_pool":
        return list(dataset_cfg.sequence_split.train_pool)
    if split == "val":
        return list(dataset_cfg.sequence_split.val)
    if split == "golden_test":
        return list(dataset_cfg.sequence_split.golden_test)
    raise ValueError(f"Unsupported split: {split!r}")


def validate_model_class_names(model: Any, canonical_classes: list[str]) -> None:
    """Reject mismatched checkpoints (e.g. raw COCO yolo11s.pt) before inference (R3-01)."""
    names = getattr(model, "names", None)
    if not isinstance(names, dict) or not names:
        return
    # Raw ONNX models without metadata sometimes expose placeholder class0/class1 names
    vals = [str(names[i]).strip().lower() for i in sorted(names.keys()) if isinstance(i, int)]
    if vals and all(v.startswith("class") and v[5:].isdigit() for v in vals):
        return
    if len(vals) != len(canonical_classes):
        raise ValueError(
            f"Model class count ({len(vals)}: {vals[:5]}...) does not match "
            f"canonical_classes ({len(canonical_classes)}: {canonical_classes})"
        )
    expected = [c.strip().lower() for c in canonical_classes]
    if vals != expected:
        raise ValueError(f"Model class names {vals} do not match expected {expected}")


def run_yolo_inference_on_split(
    weights_path: Path,
    root_dir: Path,
    dataset_cfg: DatasetConfig,
    split: Literal["train_pool", "val", "golden_test"],
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.60,
    device: str = "0",
    batch: int = 8,
    output_format: Literal["eval", "mine"] = "eval",
) -> list[dict[str, Any]]:
    """Run batched YOLO/ONNX inference over all PNG frames in a KITTI Tracking split."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    if output_format not in ("eval", "mine"):
        raise ValueError(f"output_format must be 'eval' or 'mine', got {output_format!r}")

    from ultralytics import YOLO

    seqs = sorted(_split_sequences(dataset_cfg, split))
    items: list[tuple[str, int, Path]] = []
    for seq_id in seqs:
        img_dir = root_dir / "training" / "image_02" / seq_id
        if not img_dir.is_dir():
            continue
        for png in sorted(img_dir.glob("*.png")):
            if png.stem.isascii() and png.stem.isdigit():
                items.append((seq_id, int(png.stem), png))

    if not items:
        raise FileNotFoundError(f"No PNG images found for split '{split}' under {root_dir}")

    model = YOLO(str(weights_path), task="detect")
    validate_model_class_names(model, dataset_cfg.canonical_classes)
    records: list[dict[str, Any]] = []
    key_name = "detections" if output_format == "eval" else "student_dets"
    step = max(1, batch)

    # For ONNX models on CPU/ORT, pass batch=1 cleanly while preserving exact results
    if weights_path.suffix.lower() == ".onnx":
        step = 1
        predict_device: str | None = None
    else:
        predict_device = device

    for start in range(0, len(items), step):
        chunk = items[start : start + step]
        paths = [str(it[2]) for it in chunk]
        kwargs: dict[str, Any] = {
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "verbose": False,
        }
        if predict_device is not None:
            kwargs["device"] = predict_device
        results = model.predict(paths, **kwargs)
        for (seq_id, fid, _), res in zip(chunk, results, strict=True):
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                dets: list[dict[str, Any]] = []
            else:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy()
                dets = format_ultralytics_boxes(
                    xyxy, confs, cls_ids, dataset_cfg.canonical_classes
                )
            records.append({"seq_id": seq_id, "frame_id": fid, key_name: dets})
    return records
