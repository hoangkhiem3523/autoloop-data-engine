"""Night/Rain photometric domain adaptation and SEA visaitech YOLO dataset builder."""

from __future__ import annotations

import json
import math
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from autoloop.config import DatasetConfig, compute_dict_sha256
from autoloop.core.splits import validate_sequence_split

_SEQ_PREFIX_RE = re.compile(r"^(\d{4})_")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg")

_DEFAULT_VISAITECH_CLASSES: dict[int, str] = {
    0: "2-wheeler",
    1: "3-wheeler",
    2: "4-wheeler",
    3: "pedestrian",
}
_VISAITECH_TO_KITTI_ID: dict[str, int] = {
    "4-wheeler": 0,   # car
    "pedestrian": 1,  # pedestrian
    "2-wheeler": 2,   # cyclist (two-wheeler proxy)
}


def augment_night_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply deterministic physics-inspired low-light night augmentation (pure numpy + PIL)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    gamma = float(rng.uniform(1.9, 2.5))
    exposure = float(rng.uniform(0.38, 0.55))
    dark = np.power(np.clip(rgb, 0.0, 1.0), gamma) * exposure

    # Subtle cool night sky / warm sodium-amber road tint
    tint = np.array([0.92, 0.96, 1.12], dtype=np.float32)
    amber = np.array([1.10, 0.98, 0.80], dtype=np.float32)
    vy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    night = dark * (tint * (1.0 - 0.5 * vy) + amber * (0.5 * vy))

    # Subtle headlight / streetlight glow around bright pixels (box downsample -> bilinear bloom)
    lum = rgb.mean(axis=2)
    highlights = np.clip((lum - 0.82) / 0.18, 0.0, 1.0)
    if np.any(highlights > 0.05):
        sw = max(16, w // 16)
        sh = max(16, h // 16)
        bloom_img = Image.fromarray((highlights * 255.0).astype(np.uint8), mode="L")
        bloom = (
            np.asarray(bloom_img.resize((sw, sh), Image.BILINEAR).resize((w, h), Image.BILINEAR))
            .astype(np.float32)
            / 255.0
        )
        night = night + bloom[:, :, None] * np.array([0.38, 0.34, 0.24], dtype=np.float32)

    # ISO shot + read noise
    sigma = float(rng.uniform(0.015, 0.032))
    noise = rng.normal(0.0, sigma, size=night.shape).astype(np.float32)
    out = np.clip((night + noise) * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def augment_rain_image(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply deterministic overcast haze + angled rain streaks augmentation (numpy + PIL)."""
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = base.shape

    # Mild darkening + atmospheric haze / contrast compression
    exposure = float(rng.uniform(0.68, 0.84))
    haze_strength = float(rng.uniform(0.14, 0.28))
    haze_color = np.array([0.62, 0.66, 0.70], dtype=np.float32)
    rainy = base * exposure * (1.0 - haze_strength) + haze_color * haze_strength

    # Slight lower-frame wet-road darkening/cool reflection tint
    vy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    wet_mask = np.clip((vy - 0.55) / 0.45, 0.0, 1.0)
    rainy = rainy * (1.0 - 0.14 * wet_mask)

    canvas = Image.fromarray(np.clip(rainy * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    n_streaks = int(rng.integers(max(80, (w * h) // 4500), max(160, (w * h) // 2200)))
    dx = float(rng.uniform(-5.0, 5.0))
    for _ in range(n_streaks):
        x0 = float(rng.uniform(0.0, w))
        y0 = float(rng.uniform(0.0, h))
        length = float(rng.uniform(12.0, 32.0))
        alpha = int(rng.integers(45, 115))
        draw.line([(x0, y0), (x0 + dx, y0 + length)], fill=(215, 224, 232, alpha), width=1)

    composited = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    return composited


def _list_images(img_dir: Path) -> list[Path]:
    if not img_dir.is_dir():
        return []
    return sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def _copy_split_dir(src_img: Path, src_lbl: Path, dst_img: Path, dst_lbl: Path) -> int:
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_path in _list_images(src_img):
        shutil.copy2(img_path, dst_img / img_path.name)
        lbl_path = src_lbl / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            shutil.copy2(lbl_path, dst_lbl / lbl_path.name)
        count += 1
    return count


def build_night_rain_dataset(
    source_yolo_dir: Path,
    output_dir: Path,
    dataset_cfg: DatasetConfig,
    night_fraction: float = 0.35,
    rain_fraction: float = 0.25,
    seed: int = 42,
    max_train_images: int | None = None,
) -> dict[str, Any]:
    """Create a Night/Rain domain-adapted YOLO training set without touching val/golden_test."""
    if not (0.0 <= night_fraction <= 1.0) or not (0.0 <= rain_fraction <= 1.0):
        raise ValueError("night_fraction and rain_fraction must be in [0.0, 1.0]")

    validate_sequence_split(dataset_cfg.sequence_split)
    allowed_pool = set(dataset_cfg.sequence_split.train_pool)
    forbidden = set(dataset_cfg.sequence_split.val) | set(dataset_cfg.sequence_split.golden_test)

    src_train_img = source_yolo_dir / "images" / "train"
    src_train_lbl = source_yolo_dir / "labels" / "train"
    train_imgs = _list_images(src_train_img)
    if not train_imgs:
        raise FileNotFoundError(f"No training images found under {src_train_img}")

    # Strict train_pool allowlist enforcement (zero val/golden_test leakage)
    for p in train_imgs:
        m = _SEQ_PREFIX_RE.match(p.name)
        if m is None:
            raise ValueError(
                f"Cannot verify sequence split for train image '{p.name}' "
                "(expected '<4-digit-seq>_<frame>.<ext>')."
            )
        seq_id = m.group(1)
        if seq_id in forbidden or seq_id not in allowed_pool:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED: train image '{p.name}' (seq '{seq_id}') "
                "is outside train_pool."
            )

    if max_train_images is not None:
        if max_train_images <= 0:
            raise ValueError("max_train_images must be > 0")
        train_imgs = train_imgs[:max_train_images]

    dst_train_img = output_dir / "images" / "train"
    dst_train_lbl = output_dir / "labels" / "train"
    dst_train_img.mkdir(parents=True, exist_ok=True)
    dst_train_lbl.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Copy base images and labels
    for img_path in train_imgs:
        shutil.copy2(img_path, dst_train_img / img_path.name)
        lbl_path = src_train_lbl / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            shutil.copy2(lbl_path, dst_train_lbl / lbl_path.name)

    indices = list(range(len(train_imgs)))
    n_night = round(len(train_imgs) * night_fraction)
    n_rain = round(len(train_imgs) * rain_fraction)
    night_idxs = sorted(py_rng.sample(indices, n_night)) if n_night > 0 else []
    rain_idxs = sorted(py_rng.sample(indices, n_rain)) if n_rain > 0 else []

    for idx in night_idxs:
        img_path = train_imgs[idx]
        lbl_path = src_train_lbl / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            aug = augment_night_image(im, np_rng)
        out_name = f"{img_path.stem}_night.jpg"
        aug.save(dst_train_img / out_name, format="JPEG", quality=92)
        if lbl_path.is_file():
            shutil.copy2(lbl_path, dst_train_lbl / f"{img_path.stem}_night.txt")

    for idx in rain_idxs:
        img_path = train_imgs[idx]
        lbl_path = src_train_lbl / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            aug = augment_rain_image(im, np_rng)
        out_name = f"{img_path.stem}_rain.jpg"
        aug.save(dst_train_img / out_name, format="JPEG", quality=92)
        if lbl_path.is_file():
            shutil.copy2(lbl_path, dst_train_lbl / f"{img_path.stem}_rain.txt")

    # Copy val and test/golden_test strictly untouched (never augmented)
    test_split_name = (
        "golden_test" if (source_yolo_dir / "images" / "golden_test").is_dir() else "test"
    )
    val_count = _copy_split_dir(
        source_yolo_dir / "images" / "val",
        source_yolo_dir / "labels" / "val",
        output_dir / "images" / "val",
        output_dir / "labels" / "val",
    )
    test_count = _copy_split_dir(
        source_yolo_dir / "images" / test_split_name,
        source_yolo_dir / "labels" / test_split_name,
        output_dir / "images" / test_split_name,
        output_dir / "labels" / test_split_name,
    )

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": f"images/{test_split_name}",
        "nc": len(dataset_cfg.canonical_classes),
        "names": {i: name for i, name in enumerate(dataset_cfg.canonical_classes)},
    }
    (output_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )

    selection_payload = {
        "base": [p.name for p in train_imgs],
        "night": [train_imgs[i].name for i in night_idxs],
        "rain": [train_imgs[i].name for i in rain_idxs],
        "seed": seed,
    }
    manifest: dict[str, Any] = {
        "source_yolo_dir": str(source_yolo_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "night_fraction": night_fraction,
        "rain_fraction": rain_fraction,
        "test_split_name": test_split_name,
        "counts": {
            "train_base": len(train_imgs),
            "train_night": len(night_idxs),
            "train_rain": len(rain_idxs),
            "train_total": len(train_imgs) + len(night_idxs) + len(rain_idxs),
            "val_untouched": val_count,
            "test_untouched": test_count,
        },
        "selection_sha256": compute_dict_sha256(selection_payload),
    }
    (output_dir / "domain_adapt_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def build_sea_visaitech_yolo_subset(
    sea_dir: Path,
    output_dir: Path,
    val_fraction: float = 0.20,
    seed: int = 42,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Remap SEA visaitech YOLO labels into KITTI 3-class IDs (car=0, ped=1, cyclist=2).

    Drops ``3-wheeler`` and validates normalized bounding boxes in ``[0, 1]``. Works safely
    on labels-only directories as well as paired images+labels directories.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be strictly in (0, 1)")
    names = class_names or _DEFAULT_VISAITECH_CLASSES
    sea_root = sea_dir.resolve()
    if not sea_root.is_dir():
        raise FileNotFoundError(f"SEA dataset directory not found: {sea_dir}")

    label_files = [
        p
        for p in sorted(sea_root.rglob("*.txt"))
        if "labels" in p.relative_to(sea_root).parts and p.name.lower() != "classes.txt"
    ]
    if not label_files:
        raise FileNotFoundError(f"No YOLO label .txt files found under {sea_dir}")

    out_root = output_dir.resolve()
    rng = random.Random(seed)
    shuffled = list(label_files)
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_fraction)) if len(shuffled) > 1 else 0
    val_set = {p.resolve() for p in shuffled[:n_val]}

    mapped_counts: Counter[str] = Counter()
    dropped_counts: Counter[str] = Counter()
    malformed_rows = 0
    images_copied = 0
    split_files: dict[str, int] = {"train": 0, "val": 0}

    for lbl_path in label_files:
        resolved_lbl = lbl_path.resolve()
        if sea_root not in resolved_lbl.parents:
            raise ValueError(f"Path traversal blocked for label file: {lbl_path}")
        split = "val" if resolved_lbl in val_set else "train"
        dst_lbl_dir = out_root / "labels" / split
        dst_img_dir = out_root / "images" / split
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        dst_img_dir.mkdir(parents=True, exist_ok=True)

        out_lines: list[str] = []
        for raw in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                malformed_rows += 1
                continue
            try:
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
            except ValueError:
                malformed_rows += 1
                continue
            if (
                any(not math.isfinite(v) or not (0.0 <= v <= 1.0) for v in (cx, cy, bw, bh))
                or bw <= 0.0
                or bh <= 0.0
            ):
                malformed_rows += 1
                continue
            raw_cls = names.get(cid, f"class_{cid}")
            target_id = _VISAITECH_TO_KITTI_ID.get(raw_cls)
            if target_id is None:
                dropped_counts[raw_cls] += 1
                continue
            out_lines.append(f"{target_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            mapped_counts[raw_cls] += 1

        (dst_lbl_dir / lbl_path.name).write_text("\n".join(out_lines), encoding="utf-8")
        split_files[split] += 1

        # Copy matching image if present beside labels/ mirror path
        rel_parts = list(lbl_path.relative_to(sea_root).parts)
        img_parts = ["images" if part == "labels" else part for part in rel_parts]
        base_img_path = sea_root.joinpath(*img_parts)
        for ext in _IMAGE_EXTS:
            cand = base_img_path.with_suffix(ext)
            if cand.is_file():
                shutil.copy2(cand, dst_img_dir / cand.name)
                images_copied += 1
                break

    manifest: dict[str, Any] = {
        "source_dir": str(sea_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "val_fraction": val_fraction,
        "class_map_to_kitti": _VISAITECH_TO_KITTI_ID,
        "split_label_files": split_files,
        "images_copied": images_copied,
        "mapped_raw_counts": dict(sorted(mapped_counts.items())),
        "dropped_raw_counts": dict(sorted(dropped_counts.items())),
        "malformed_rows": malformed_rows,
        "manifest_sha256": compute_dict_sha256(
            {
                "split_label_files": split_files,
                "mapped": dict(sorted(mapped_counts.items())),
                "seed": seed,
            }
        ),
    }
    (out_root / "sea_subset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
