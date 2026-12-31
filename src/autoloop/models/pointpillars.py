"""Swappable PointPillars 3D detector adapters (OpenPCDet primary, MMDet3D Plan B)."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

from autoloop.models.base import BaseDetector3D, Detection3D

_OPENPCDET_CLASS_MAP: dict[str, str] = {
    "Car": "car",
    "Pedestrian": "pedestrian",
    "Cyclist": "cyclist",
}


def convert_openpcdet_annos_to_autoloop(
    annos: list[dict[str, Any]],
    sample_map: dict[str, dict[str, Any]],
    split_filter: str | set[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Convert OpenPCDet KITTI ``result.pkl`` annotation dicts to canonical AutoLoop records."""
    allowed_splits: set[str] | None
    if split_filter is None:
        allowed_splits = None
    elif isinstance(split_filter, str):
        allowed_splits = {split_filter}
    else:
        allowed_splits = set(split_filter)

    records: list[dict[str, Any]] = []
    for anno in annos:
        sid = str(anno.get("frame_id", "")).zfill(6)
        meta = sample_map.get(sid)
        if not meta:
            continue
        if allowed_splits is not None and meta.get("split") not in allowed_splits:
            continue

        names = anno.get("name", [])
        scores = anno.get("score", [])
        dims = anno.get("dimensions", [])  # OpenPCDet KITTI format: [l, h, w]
        locs = anno.get("location", [])  # camera bottom-center [x, y, z]
        rots = anno.get("rotation_y", [])
        dets: list[dict[str, Any]] = []
        for name, sc, d, loc, ry in zip(names, scores, dims, locs, rots, strict=False):
            canon = _OPENPCDET_CLASS_MAP.get(str(name))
            score_f = float(sc)
            if canon is None or not math.isfinite(score_f):
                continue
            dets.append(
                {
                    "canonical_class": canon,
                    "score": round(score_f, 6),
                    "box3d": {
                        "l": round(float(d[0]), 4),
                        "h": round(float(d[1]), 4),
                        "w": round(float(d[2]), 4),
                        "x": round(float(loc[0]), 4),
                        "y": round(float(loc[1]), 4),
                        "z": round(float(loc[2]), 4),
                        "rotation_y": round(float(ry), 6),
                    },
                }
            )
        records.append(
            {
                "seq_id": str(meta["seq_id"]),
                "frame_id": int(meta["frame_id"]),
                "detections": dets,
            }
        )
    return records


def convert_openpcdet_pkl_to_autoloop_json(
    pkl_path: Path,
    sample_map_path: Path,
    output_path: Path,
    split_filter: str | set[str] | tuple[str, ...] | None = None,
) -> int:
    """Load an OpenPCDet ``result.pkl`` and write canonical AutoLoop 3D predictions JSON."""
    sample_map = json.loads(sample_map_path.read_text(encoding="utf-8"))
    with pkl_path.open("rb") as fh:
        annos = pickle.load(fh)
    records = convert_openpcdet_annos_to_autoloop(annos, sample_map, split_filter=split_filter)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return len(records)


def serialize_predictions_3d(
    predictions_by_key: dict[tuple[str, int], list[Detection3D]],
    output_path: Path,
) -> Path:
    """Write 3D detections in the canonical AutoLoop JSON format for evaluate-3d / mine-3d."""
    payload: list[dict[str, Any]] = []
    for (seq_id, frame_id), dets in sorted(predictions_by_key.items()):
        payload.append(
            {
                "seq_id": str(seq_id),
                "frame_id": int(frame_id),
                "detections": [
                    {
                        "canonical_class": d.canonical_class,
                        "score": round(float(d.score), 6),
                        "box3d": {
                            "h": round(float(d.box3d.h), 4),
                            "w": round(float(d.box3d.w), 4),
                            "l": round(float(d.box3d.l), 4),
                            "x": round(float(d.box3d.x), 4),
                            "y": round(float(d.box3d.y), 4),
                            "z": round(float(d.box3d.z), 4),
                            "rotation_y": round(float(d.box3d.rotation_y), 6),
                        },
                    }
                    for d in dets
                ],
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


class OpenPCDetPointPillarsAdapter(BaseDetector3D):
    """Lazy-imported adapter for OpenPCDet PointPillars on Linux/Colab CUDA."""

    def __init__(self, cfg_file: Path | None = None, ckpt_path: Path | None = None) -> None:
        self.cfg_file = cfg_file
        self.ckpt_path = ckpt_path
        self._model: Any = None

    def _require_backend(self) -> Any:
        try:
            import pcdet  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "OpenPCDet ('pcdet') is not installed in this environment. "
                "Run training/colab/04_smoke_test_pointpillars.py on Colab L4 or switch "
                "to MMDet3DPointPillarsAdapter."
            ) from exc
        return pcdet

    def predict(
        self, velodyne_path: Path, calib_path: Path, score_threshold: float = 0.3
    ) -> list[Detection3D]:
        self._require_backend()
        raise NotImplementedError(
            "Execute OpenPCDet inference on Colab L4 via training/colab/05_train_pointpillars.py."
        )

    def train(self, config_path: Path, epochs: int, output_dir: Path) -> Path:
        self._require_backend()
        raise NotImplementedError(
            "Execute OpenPCDet training on Colab L4 via training/colab/05_train_pointpillars.py."
        )


class MMDet3DPointPillarsAdapter(BaseDetector3D):
    """Lazy-imported Plan B adapter for MMDetection3D PointPillars."""

    def __init__(self, cfg_file: Path | None = None, ckpt_path: Path | None = None) -> None:
        self.cfg_file = cfg_file
        self.ckpt_path = ckpt_path

    def _require_backend(self) -> Any:
        try:
            import mmdet3d  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "MMDetection3D ('mmdet3d') is not installed in this environment. "
                "Run training/colab/04_smoke_test_pointpillars.py on Colab L4."
            ) from exc
        return mmdet3d

    def predict(
        self, velodyne_path: Path, calib_path: Path, score_threshold: float = 0.3
    ) -> list[Detection3D]:
        self._require_backend()
        raise NotImplementedError(
            "Execute MMDet3D inference on Colab L4 via training/colab/05_train_pointpillars.py."
        )

    def train(self, config_path: Path, epochs: int, output_dir: Path) -> Path:
        self._require_backend()
        raise NotImplementedError(
            "Execute MMDet3D training on Colab L4 via training/colab/05_train_pointpillars.py."
        )
