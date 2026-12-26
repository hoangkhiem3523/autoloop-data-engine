"""Resumable stdlib downloader and layout verifier for official KITTI Tracking archives."""

from __future__ import annotations

import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from rich.progress import BarColumn, DownloadColumn, Progress, TransferSpeedColumn

KITTI_TRACKING_URLS: dict[str, str] = {
    "calib": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_calib.zip",
    "label_2": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_label_2.zip",
    "oxts": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_oxts.zip",
    "image_2": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip",
    "velodyne": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_velodyne.zip",
}

ESTIMATED_SIZE_MB: dict[str, str] = {
    "calib": "0.09 MB",
    "label_2": "2.15 MB",
    "oxts": "7.97 MB",
    "image_2": "14.7 GB",
    "velodyne": "34.3 GB",
}

EXPECTED_TRAIN_SEQUENCES: tuple[str, ...] = tuple(f"{i:04d}" for i in range(21))


def probe_remote_size_bytes(url: str, timeout: int = 8) -> int | None:
    """Perform a lightweight HEAD request to read Content-Length if network allows."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def download_file_resumable(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with HTTP Range resume support using only Python stdlib."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    existing = part_path.stat().st_size if part_path.is_file() else 0

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        content_len = resp.headers.get("Content-Length")
        total = existing + int(content_len) if content_len is not None else None

        with (
            Progress(
                "[progress.description]{task.description}",
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
            ) as progress,
            part_path.open(mode) as fh,
        ):
            task = progress.add_task(dest.name, total=total, completed=existing)
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                progress.update(task, advance=len(chunk))

    part_path.replace(dest)
    return dest


def download_kitti_tracking(
    root_dir: Path,
    components: list[str] | None = None,
    extract: bool = False,
    dry_run: bool = True,
    probe_remote: bool = False,
) -> list[dict[str, Any]]:
    """Plan or execute downloading official KITTI Tracking ZIP archives."""
    selected = components or list(KITTI_TRACKING_URLS.keys())
    unknown = [c for c in selected if c not in KITTI_TRACKING_URLS]
    if unknown:
        raise ValueError(
            f"Unknown KITTI components {unknown}. Allowed: {list(KITTI_TRACKING_URLS.keys())}"
        )

    results: list[dict[str, Any]] = []
    archive_dir = root_dir / "_archives"
    for comp in selected:
        url = KITTI_TRACKING_URLS[comp]
        dest = archive_dir / Path(url).name
        remote_bytes = probe_remote_size_bytes(url) if (dry_run and probe_remote) else None
        entry: dict[str, Any] = {
            "component": comp,
            "url": url,
            "dest": str(dest),
            "estimated_size": ESTIMATED_SIZE_MB[comp],
            "remote_bytes": remote_bytes,
            "status": "planned" if dry_run else "pending",
        }
        if not dry_run:
            download_file_resumable(url, dest)
            entry["status"] = "downloaded"
            if extract:
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(root_dir)
                entry["status"] = "extracted"
        results.append(entry)
    return results


def verify_kitti_tracking_layout(root_dir: Path) -> dict[str, Any]:
    """Check presence of all expected KITTI Tracking training folders and sequences 0000-0020."""
    train_root = root_dir / "training"
    calib_missing = [
        s for s in EXPECTED_TRAIN_SEQUENCES if not (train_root / "calib" / f"{s}.txt").is_file()
    ]
    label_missing = [
        s for s in EXPECTED_TRAIN_SEQUENCES if not (train_root / "label_02" / f"{s}.txt").is_file()
    ]
    oxts_missing = [
        s for s in EXPECTED_TRAIN_SEQUENCES if not (train_root / "oxts" / f"{s}.txt").is_file()
    ]
    image_missing = [
        s for s in EXPECTED_TRAIN_SEQUENCES if not (train_root / "image_02" / s).is_dir()
    ]
    velo_missing = [
        s for s in EXPECTED_TRAIN_SEQUENCES if not (train_root / "velodyne" / s).is_dir()
    ]

    all_ok = not any([calib_missing, label_missing, oxts_missing, image_missing, velo_missing])
    metadata_ready = not any([calib_missing, label_missing, oxts_missing])
    total = len(EXPECTED_TRAIN_SEQUENCES)
    return {
        "root_dir": str(root_dir),
        "ready": all_ok,
        "metadata_ready": metadata_ready,
        "counts": {
            "calib": f"{total - len(calib_missing)}/{total}",
            "label_02": f"{total - len(label_missing)}/{total}",
            "oxts": f"{total - len(oxts_missing)}/{total}",
            "image_02": f"{total - len(image_missing)}/{total}",
            "velodyne": f"{total - len(velo_missing)}/{total}",
        },
        "missing": {
            "calib": calib_missing,
            "label_02": label_missing,
            "oxts": oxts_missing,
            "image_02": image_missing,
            "velodyne": velo_missing,
        },
    }
