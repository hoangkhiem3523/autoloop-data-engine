"""SEA / Dense Motorbike dataset catalog, taxonomy unifier, and zero-auth HuggingFace prober."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

_SAFE_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
_SAFE_HF_FILENAME_RE = re.compile(r"^[A-Za-z0-9_./-]+\Z")

# Unified SEA autonomous-driving taxonomy addressing KITTI's western two-wheeler gap.
SEA_TAXONOMY_MAP: dict[str, str] = {
    "car": "car",
    "van": "car",
    "suv": "car",
    "taxi": "car",
    "truck": "truck_bus",
    "bus": "truck_bus",
    "auto_rickshaw": "truck_bus",
    "autorickshaw": "truck_bus",
    "rickshaw": "truck_bus",
    "3-wheeler": "truck_bus",
    "3_wheeler": "truck_bus",
    "4-wheeler": "car",
    "4_wheeler": "car",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "person_sitting": "pedestrian",
    "motorcycle": "two_wheeler",
    "motorbike": "two_wheeler",
    "scooter": "two_wheeler",
    "moped": "two_wheeler",
    "two-wheels": "two_wheeler",
    "two_wheeler": "two_wheeler",
    "2-wheeler": "two_wheeler",
    "2_wheeler": "two_wheeler",
    "bicycle": "two_wheeler",
    "bike": "two_wheeler",
    "cyclist": "two_wheeler",
    "rider": "two_wheeler",
}

SEA_DATASET_CATALOG: list[dict[str, str]] = [
    {
        "id": "thirdeyelabs/indian-road-dataset",
        "source": "HuggingFace (public, no login)",
        "domain": "Unstructured dense Indian urban traffic (motorbikes, rickshaws, pedestrians)",
        "format": "WebDataset tar shards + annotations/detection.json",
        "access_cmd": (
            "huggingface-cli download thirdeyelabs/indian-road-dataset "
            "--repo-type dataset --include 'annotations/*' 'data/train-00000-of-00646.tar' "
            "--local-dir data/sea_motorbike/indian_road"
        ),
    },
    {
        "id": "da-nang-urban-traffic",
        "source": "Academic / TechScience",
        "domain": "Vietnamese urban CCTV (23k images, 1.1M dense motorbike boxes)",
        "format": "2D detection annotations",
        "access_cmd": (
            "# Request/download from Da Nang Urban Traffic release into data/sea_motorbike/"
        ),
    },
    {
        "id": "hcmc-traffic-yolov8",
        "source": "Kaggle (requires ~/.kaggle/kaggle.json)",
        "domain": "Ho Chi Minh City dense motorbike/scooter traffic",
        "format": "YOLO format",
        "access_cmd": (
            "kaggle datasets search 'Ho Chi Minh traffic YOLO' && "
            "# then: kaggle datasets download -d <owner/slug> -p data/sea_motorbike/hcmc --unzip"
        ),
    },
    {
        "id": "huawei-once",
        "source": "OpenDataLab / official ONCE portal",
        "domain": "Chinese urban 3D LiDAR + multi-camera (e-bikes, scooters, cars, night/rain)",
        "format": "3D LiDAR .bin + camera .jpg + JSON boxes",
        "access_cmd": "# Download selective splits from https://once-for-auto-driving.github.io/",
    },
]


def unify_sea_class(raw_label: str) -> str | None:
    """Map regional traffic class labels into unified SEA taxonomy (returns None if unknown)."""
    key = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    return SEA_TAXONOMY_MAP.get(key)


def probe_hf_dataset_files(repo_id: str, timeout: int = 10) -> dict[str, Any]:
    """Fetch public file listing metadata from HuggingFace Hub API without authentication."""
    if not _SAFE_HF_REPO_RE.match(repo_id) or ".." in repo_id:
        raise ValueError(f"Invalid HuggingFace repo_id: {repo_id!r}")
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "autoloop-data-engine/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"repo_id": repo_id, "ok": False, "error": str(exc), "files": []}

    siblings = [s.get("rfilename", "") for s in data.get("siblings", []) if s.get("rfilename")]
    return {
        "repo_id": repo_id,
        "ok": True,
        "total_files": len(siblings),
        "sample_files": siblings[:15],
    }


def audit_sea_yolo_dir(dataset_dir: Path, class_names: dict[int, str]) -> dict[str, Any]:
    """Audit a local external YOLO motorbike dataset directory for class mix & malformed rows."""
    label_files = [
        p
        for p in sorted(dataset_dir.rglob("*.txt"))
        if "labels" in p.relative_to(dataset_dir).parts and p.name.lower() != "classes.txt"
    ]
    raw_counts: Counter[str] = Counter()
    unified_counts: Counter[str] = Counter()
    malformed = 0

    for lbl_path in label_files:
        try:
            text = lbl_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            malformed += 1
            continue
        for line in text.splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                malformed += 1
                continue
            try:
                cid = int(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                malformed += 1
                continue
            if (
                cid < 0
                or any(not math.isfinite(v) or not (0.0 <= v <= 1.0) for v in coords)
                or coords[2] <= 0.0
                or coords[3] <= 0.0
            ):
                malformed += 1
                continue
            raw_name = class_names.get(cid, f"class_{cid}")
            raw_counts[raw_name] += 1
            mapped = unify_sea_class(raw_name)
            if mapped is not None:
                unified_counts[mapped] += 1

    total_unified = sum(unified_counts.values())
    two_wheeler_pct = (
        round(unified_counts["two_wheeler"] / total_unified * 100.0, 2) if total_unified else 0.0
    )
    return {
        "dataset_dir": str(dataset_dir),
        "label_files": len(label_files),
        "malformed_rows": malformed,
        "raw_class_counts": dict(sorted(raw_counts.items())),
        "unified_class_counts": dict(sorted(unified_counts.items())),
        "two_wheeler_share_pct": two_wheeler_pct,
    }


def audit_coco_sea_annotations(payload: dict[str, Any] | list[Any]) -> dict[str, Any]:
    """Audit COCO-style or list-style detection annotations against unified SEA taxonomy."""
    raw_counts: Counter[str] = Counter()
    unified_counts: Counter[str] = Counter()
    unmapped_counts: Counter[str] = Counter()
    num_images = 0
    num_anns = 0

    if isinstance(payload, dict) and isinstance(payload.get("annotations"), list):
        cat_by_id = {
            c["id"]: str(c.get("name", ""))
            for c in payload.get("categories", [])
            if isinstance(c, dict) and "id" in c
        }
        num_images = len(payload.get("images", []))
        anns = payload["annotations"]
        num_anns = len(anns)
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            raw_name = str(
                ann.get("category_name")
                or ann.get("label")
                or cat_by_id.get(ann.get("category_id"), "")
            ).strip()
            if not raw_name:
                continue
            raw_counts[raw_name] += 1
            mapped = unify_sea_class(raw_name)
            if mapped is not None:
                unified_counts[mapped] += 1
            else:
                unmapped_counts[raw_name] += 1
    elif isinstance(payload, list):
        # Support both list-of-frame-dicts and flat list-of-box-dicts (R3-14)
        flat_box_mode = any(
            isinstance(it, dict)
            and any(k in it for k in ("label", "category", "class"))
            and not any(k in it for k in ("annotations", "objects", "boxes"))
            for it in payload[:20]
        )
        if flat_box_mode:
            num_images = 0
            for obj in payload:
                if not isinstance(obj, dict):
                    continue
                raw_name = str(obj.get("category") or obj.get("label") or obj.get("class") or "")
                raw_name = raw_name.strip()
                if not raw_name:
                    continue
                num_anns += 1
                raw_counts[raw_name] += 1
                mapped = unify_sea_class(raw_name)
                if mapped is not None:
                    unified_counts[mapped] += 1
                else:
                    unmapped_counts[raw_name] += 1
        else:
            num_images = len(payload)
            for item in payload:
                if not isinstance(item, dict):
                    continue
                labels = item.get("annotations") or item.get("objects") or item.get("boxes") or []
                if not isinstance(labels, list):
                    continue
                for obj in labels:
                    if not isinstance(obj, dict):
                        continue
                    raw_name = str(
                        obj.get("category") or obj.get("label") or obj.get("class") or ""
                    )
                    raw_name = raw_name.strip()
                    if not raw_name:
                        continue
                    num_anns += 1
                    raw_counts[raw_name] += 1
                    mapped = unify_sea_class(raw_name)
                    if mapped is not None:
                        unified_counts[mapped] += 1
                    else:
                        unmapped_counts[raw_name] += 1
    elif isinstance(payload, dict):
        # Fallback for frame-keyed dicts: {"img_001.jpg": [{"label": ...}, ...]}
        num_images = len(payload)
        for val in payload.values():
            entries = val if isinstance(val, list) else (
                val.get("objects", val.get("annotations", [])) if isinstance(val, dict) else []
            )
            for obj in entries:
                if not isinstance(obj, dict):
                    continue
                raw_name = str(obj.get("category") or obj.get("label") or obj.get("class") or "")
                raw_name = raw_name.strip()
                if not raw_name:
                    continue
                num_anns += 1
                raw_counts[raw_name] += 1
                mapped = unify_sea_class(raw_name)
                if mapped is not None:
                    unified_counts[mapped] += 1
                else:
                    unmapped_counts[raw_name] += 1

    total_unified = sum(unified_counts.values())
    two_wheeler_pct = (
        round(unified_counts["two_wheeler"] / total_unified * 100.0, 2) if total_unified else 0.0
    )
    return {
        "images": num_images,
        "annotations": num_anns,
        "raw_class_counts": dict(sorted(raw_counts.items())),
        "unified_class_counts": dict(sorted(unified_counts.items())),
        "unmapped_class_counts": dict(sorted(unmapped_counts.items())),
        "two_wheeler_share_pct": two_wheeler_pct,
    }


def download_and_audit_hf_annotations(
    repo_id: str = "thirdeyelabs/indian-road-dataset",
    filename: str = "annotations/detection.json",
    dest_dir: Path = Path("data/sea_motorbike/indian_road"),
    max_bytes: int = 200 * 1024 * 1024,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download public HuggingFace annotations JSON safely and audit two-wheeler class share."""
    if not _SAFE_HF_REPO_RE.match(repo_id) or ".." in repo_id:
        raise ValueError(f"Invalid HuggingFace repo_id: {repo_id!r}")
    if (
        not _SAFE_HF_FILENAME_RE.match(filename)
        or filename.startswith("/")
        or ".." in Path(filename).parts
    ):
        raise ValueError(f"Unsafe annotation filename: {filename!r}")

    base = dest_dir.resolve()
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Path traversal attempt blocked")
    target.parent.mkdir(parents=True, exist_ok=True)

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    if not target.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": "autoloop-data-engine/0.1"})
        part = target.with_name(target.name + ".part")
        downloaded = 0
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if not resp.geturl().startswith("https://"):
                    raise ValueError(f"Refusing non-HTTPS redirect: {resp.geturl()}")
                cl_raw = resp.headers.get("Content-Length")
                if cl_raw and cl_raw.isascii() and cl_raw.isdigit() and int(cl_raw) > max_bytes:
                    raise ValueError(f"Annotation exceeds {max_bytes} byte safety cap")
                with part.open("wb") as fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            raise ValueError(f"Annotation exceeds {max_bytes} byte safety cap")
                        fh.write(chunk)
            part.replace(target)
        except Exception:
            part.unlink(missing_ok=True)
            raise

    payload = json.loads(target.read_text(encoding="utf-8"))
    audit = audit_coco_sea_annotations(payload)
    return {
        "repo_id": repo_id,
        "filename": filename,
        "local_path": str(target),
        "file_size_mb": round(target.stat().st_size / (1024 * 1024), 2),
        **audit,
    }
