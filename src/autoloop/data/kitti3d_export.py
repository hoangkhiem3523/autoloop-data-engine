"""Sequence-isolated KITTI Tracking -> KITTI Object 3D exporter for PointPillars."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from autoloop.config import DatasetConfig, compute_dict_sha256
from autoloop.core.splits import select_diverse_frames, validate_sequence_split
from autoloop.data.eda import count_sequence_frames
from autoloop.data.kitti_tracking import parse_kitti_tracking_labels
from autoloop.data.yolo_export import _allocate_counts_proportionally


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


_CALIB_KEY_ORDER: tuple[str, ...] = (
    "P0",
    "P1",
    "P2",
    "P3",
    "R0_rect",
    "Tr_velo_to_cam",
    "Tr_imu_to_velo",
)
_CALIB_KEY_MAP: dict[str, str] = {
    "P0": "P0",
    "P1": "P1",
    "P2": "P2",
    "P3": "P3",
    "R_rect": "R0_rect",
    "R0_rect": "R0_rect",
    "Tr_velo_cam": "Tr_velo_to_cam",
    "Tr_velo_to_cam": "Tr_velo_to_cam",
    "Tr_imu_velo": "Tr_imu_to_velo",
    "Tr_imu_to_velo": "Tr_imu_to_velo",
}


def _format_tracking_calib_as_object(calib_path: Path) -> str:
    """Convert KITTI Tracking calib file into canonical KITTI Object format with colons.

    Emits lines in exact standard order (P0:, P1:, P2:, P3:, R0_rect:, Tr_velo_to_cam:,
    Tr_imu_to_velo:) so both key-based parsers (MMDet3D/AutoLoop) and positional parsers
    (OpenPCDet calibration_kitti.py) succeed.
    """
    entries: dict[str, str] = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        raw_key = parts[0].rstrip(":")
        canon_key = _CALIB_KEY_MAP.get(raw_key)
        if canon_key is None or len(parts) < 2:
            continue
        entries[canon_key] = " ".join(parts[1:])

    out_lines: list[str] = []
    for key in _CALIB_KEY_ORDER:
        if key in entries:
            out_lines.append(f"{key}: {entries[key]}")
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def _write_calib_object(calib_text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(calib_text, encoding="utf-8")


def _format_tracking_labels_as_object15(
    label_path: Path,
    allowed_raw_types: set[str],
) -> dict[int, list[str]]:
    """Convert KITTI Tracking 17-column labels into KITTI Object 15-column per-frame lines."""
    by_frame: dict[int, list[str]] = {}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 17:
            continue
        frame_id = int(parts[0])
        raw_type = parts[2]
        if raw_type not in allowed_raw_types:
            continue
        # Drop frame_id (0) and track_id (1) -> exact 15-column KITTI Object format
        obj_cols = parts[2:17]
        by_frame.setdefault(frame_id, []).append(" ".join(obj_cols))
    return by_frame


def export_kitti3d_dataset(
    root_dir: Path,
    output_dir: Path,
    dataset_cfg: DatasetConfig,
    pool_fraction: float = 0.10,
    min_stride: int = 5,
    seed: int = 42,
    labels_only: bool = True,
    export_full_pool: bool = False,
) -> dict[str, Any]:
    """Export sequence-isolated KITTI Tracking frames into KITTI Object 3D layout.

    Writes:
        - ``ImageSets/{train,val,test}.txt`` (plus ``train_pool.txt`` if ``export_full_pool=True``)
        - ``training/label_2/<sample_id>.txt`` (15-column KITTI Object format)
        - optional ``training/{calib,velodyne,image_2}/<sample_id>.*`` when ``labels_only=False``
          (calib converted to KITTI Object colon-delimited format, never hardlinked raw)
        - optional ``testing/{calib,velodyne,image_2}/<sample_id>.*`` for ``test`` split samples
          so OpenPCDet ``create_kitti_infos`` and ``tools/test.py`` work out of the box
        - ``sample_map.json`` linking 6-digit sample IDs to ``(seq_id, frame_id, split)``
        - ``export_manifest_3d.json`` with ``selection_sha256``
    """
    if not (0.0 < pool_fraction <= 1.0):
        raise ValueError(f"pool_fraction must be in (0, 1], got {pool_fraction}")
    validate_sequence_split(dataset_cfg.sequence_split)

    label_dir = root_dir / "training" / "label_02"
    ignore_set = set(dataset_cfg.ignore_classes)
    allowed_raw = set(dataset_cfg.class_map.keys()) | {"DontCare"}

    split_specs = [
        ("train", dataset_cfg.sequence_split.train_pool),
        ("val", dataset_cfg.sequence_split.val),
        ("test", dataset_cfg.sequence_split.golden_test),
    ]

    loaded_frames: dict[str, dict[int, list]] = {}
    seq_total_frames: dict[str, int] = {}
    raw_obj15: dict[str, dict[int, list[str]]] = {}

    for _, seqs in split_specs:
        for seq_id in seqs:
            lbl_path = label_dir / f"{seq_id}.txt"
            if not lbl_path.is_file():
                continue
            frames, _ = parse_kitti_tracking_labels(lbl_path, dataset_cfg.class_map, ignore_set)
            loaded_frames[seq_id] = frames
            seq_total_frames[seq_id] = count_sequence_frames(root_dir, seq_id, frames)
            raw_obj15[seq_id] = _format_tracking_labels_as_object15(lbl_path, allowed_raw)

    train_avail = {
        s: seq_total_frames[s]
        for s in dataset_cfg.sequence_split.train_pool
        if s in seq_total_frames
    }
    if not train_avail:
        raise FileNotFoundError(f"No train_pool sequences found under {label_dir}")

    target_train = max(1, round(sum(train_avail.values()) * pool_fraction))
    train_alloc = _allocate_counts_proportionally(train_avail, target_train)

    imagesets_dir = output_dir / "ImageSets"
    out_lbl_dir = output_dir / "training" / "label_2"
    imagesets_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    sample_map: dict[str, dict[str, Any]] = {}
    split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_counts: dict[str, dict[str, int]] = {}
    selected_records: dict[str, dict[str, list[int]]] = {"train": {}, "val": {}, "test": {}}
    calib_text_cache: dict[str, str] = {}

    def _get_calib_text(seq_id: str) -> str | None:
        if seq_id not in calib_text_cache:
            calib_src = root_dir / "training" / "calib" / f"{seq_id}.txt"
            if calib_src.is_file():
                calib_text_cache[seq_id] = _format_tracking_calib_as_object(calib_src)
            else:
                return None
        return calib_text_cache[seq_id]

    for split_name, seqs in split_specs:
        obj_counter: Counter[str] = Counter()
        for seq_id in sorted(seqs):
            if seq_id not in seq_total_frames:
                continue
            all_fids = list(range(seq_total_frames[seq_id]))
            if split_name == "train":
                chosen = select_diverse_frames(
                    all_fids,
                    scores=None,
                    k=train_alloc[seq_id],
                    min_stride=min_stride,
                    seed=seed + int(seq_id),
                )
            else:
                chosen = all_fids
            selected_records[split_name][seq_id] = chosen

            for fid in chosen:
                sid = f"{sample_idx:06d}"
                sample_idx += 1
                split_ids[split_name].append(sid)
                sample_map[sid] = {"seq_id": seq_id, "frame_id": fid, "split": split_name}

                lines = raw_obj15[seq_id].get(fid, [])
                (out_lbl_dir / f"{sid}.txt").write_text("\n".join(lines), encoding="utf-8")
                for ln in lines:
                    obj_counter[ln.split()[0]] += 1

                if not labels_only:
                    calib_text = _get_calib_text(seq_id)
                    velo_src = root_dir / "training" / "velodyne" / seq_id / f"{fid:06d}.bin"
                    img_src = root_dir / "training" / "image_02" / seq_id / f"{fid:06d}.png"
                    target_roots = ["training", "testing"] if split_name == "test" else ["training"]
                    for target_root in target_roots:
                        if calib_text is not None:
                            _write_calib_object(
                                calib_text, output_dir / target_root / "calib" / f"{sid}.txt"
                            )
                        if velo_src.is_file():
                            _link_or_copy(
                                velo_src, output_dir / target_root / "velodyne" / f"{sid}.bin"
                            )
                        if img_src.is_file():
                            _link_or_copy(
                                img_src, output_dir / target_root / "image_2" / f"{sid}.png"
                            )

        split_counts[split_name] = {
            "frames": len(split_ids[split_name]),
            "objects": sum(v for k, v in obj_counter.items() if k != "DontCare"),
            "dontcare": obj_counter.get("DontCare", 0),
        }
        (imagesets_dir / f"{split_name}.txt").write_text(
            "\n".join(split_ids[split_name]) + ("\n" if split_ids[split_name] else ""),
            encoding="utf-8",
        )

    if export_full_pool:
        train_pool_ids: list[str] = list(split_ids["train"])
        pool_objects = split_counts["train"]["objects"]
        pool_dontcare = split_counts["train"]["dontcare"]
        for seq_id in sorted(dataset_cfg.sequence_split.train_pool):
            if seq_id not in seq_total_frames:
                continue
            already_chosen = set(selected_records["train"].get(seq_id, []))
            for fid in range(seq_total_frames[seq_id]):
                if fid in already_chosen:
                    continue
                sid = f"{sample_idx:06d}"
                sample_idx += 1
                train_pool_ids.append(sid)
                sample_map[sid] = {"seq_id": seq_id, "frame_id": fid, "split": "train_pool"}

                lines = raw_obj15[seq_id].get(fid, [])
                (out_lbl_dir / f"{sid}.txt").write_text("\n".join(lines), encoding="utf-8")
                for ln in lines:
                    if ln.split()[0] == "DontCare":
                        pool_dontcare += 1
                    else:
                        pool_objects += 1

                if not labels_only:
                    calib_text = _get_calib_text(seq_id)
                    velo_src = root_dir / "training" / "velodyne" / seq_id / f"{fid:06d}.bin"
                    img_src = root_dir / "training" / "image_02" / seq_id / f"{fid:06d}.png"
                    if calib_text is not None:
                        _write_calib_object(
                            calib_text, output_dir / "training" / "calib" / f"{sid}.txt"
                        )
                    if velo_src.is_file():
                        _link_or_copy(
                            velo_src, output_dir / "training" / "velodyne" / f"{sid}.bin"
                        )
                    if img_src.is_file():
                        _link_or_copy(
                            img_src, output_dir / "training" / "image_2" / f"{sid}.png"
                        )

        split_counts["train_pool"] = {
            "frames": len(train_pool_ids),
            "objects": pool_objects,
            "dontcare": pool_dontcare,
        }
        (imagesets_dir / "train_pool.txt").write_text(
            "\n".join(train_pool_ids) + ("\n" if train_pool_ids else ""),
            encoding="utf-8",
        )

    (output_dir / "sample_map.json").write_text(
        json.dumps(sample_map, indent=2), encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        "format": "kitti_object_3d",
        "pool_fraction": pool_fraction,
        "min_stride": min_stride,
        "seed": seed,
        "labels_only": labels_only,
        "export_full_pool": export_full_pool,
        "splits": split_counts,
        "selection_sha256": compute_dict_sha256(selected_records),
    }
    (output_dir / "export_manifest_3d.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
