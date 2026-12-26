"""Resumable multi-threaded downloader, ABDM CLI integration, and layout verifier for KITTI."""

from __future__ import annotations

import shutil
import subprocess
import threading
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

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
_DEFAULT_ABDM_CLI = Path(r"D:\Apps\Tools\ABDownloadManager\ABDownloadManagerCli.exe")


def probe_remote_headers(url: str, timeout: int = 10) -> tuple[int | None, bool]:
    """Send a HEAD request returning (content_length, supports_byte_ranges)."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
            size = int(length) if length is not None else None
            return size, "bytes" in accept_ranges
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None, False


def probe_remote_size_bytes(url: str, timeout: int = 8) -> int | None:
    """Perform a lightweight HEAD request to read Content-Length if network allows."""
    size, _ = probe_remote_headers(url, timeout=timeout)
    return size


def download_file_resumable(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file sequentially with HTTP Range resume support using only Python stdlib."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    existing = part_path.stat().st_size if part_path.is_file() else 0

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        resp_cm = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            # Handle already-finished .part file safely (RT-18)
            cr = exc.headers.get("Content-Range", "")
            if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                remote_total = int(cr.rsplit("/", 1)[-1])
                if existing == remote_total:
                    part_path.replace(dest)
                    return dest
            part_path.unlink(missing_ok=True)
            return download_file_resumable(url, dest, chunk_size=chunk_size)
        raise
    with resp_cm as resp:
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


def _download_segment(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    chunk_size: int,
    on_bytes: Any,
) -> int:
    """Download inclusive byte range [start, end] into its own segment file with resume."""
    expected_len = end - start + 1
    existing = part_path.stat().st_size if part_path.is_file() else 0
    if existing == expected_len:
        return existing
    if existing > expected_len:
        part_path.unlink(missing_ok=True)
        existing = 0

    req_start = start + existing
    req = urllib.request.Request(url, headers={"Range": f"bytes={req_start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if status != 206:
            raise RuntimeError(f"Expected HTTP 206 for Range request, got HTTP {status}")
        mode = "ab" if existing > 0 else "wb"
        written = existing
        with part_path.open(mode) as fh:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                fh.write(buf)
                written += len(buf)
                on_bytes(len(buf))

    if written != expected_len:
        raise RuntimeError(
            f"Segment {part_path.name} incomplete: got {written} / {expected_len} bytes"
        )
    return written


def _parallel_part_paths(dest: Path, n_segs: int, total_size: int) -> list[Path]:
    """Scope parallel segment filenames by (n_segs, total_size) to prevent resume collision."""
    return [dest.with_name(f"{dest.name}.{n_segs}x.{total_size}.part.{i}") for i in range(n_segs)]


def download_file_parallel(
    url: str,
    dest: Path,
    connections: int = 8,
    chunk_size: int = 1024 * 1024,
    min_parallel_bytes: int = 8 * 1024 * 1024,
) -> Path:
    """Download a file using concurrent HTTP Range segments (IDM-style) with safe fallback."""
    if connections < 1:
        raise ValueError(f"connections must be >= 1, got {connections}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_size, supports_ranges = probe_remote_headers(url)
    if dest.is_file() and total_size is not None and dest.stat().st_size == total_size:
        return dest

    if (
        connections == 1
        or not supports_ranges
        or total_size is None
        or total_size < min_parallel_bytes
    ):
        return download_file_resumable(url, dest, chunk_size=chunk_size)

    n_segs = min(connections, max(1, total_size // max(1, chunk_size)))
    base = total_size // n_segs
    part_paths = _parallel_part_paths(dest, n_segs, total_size)
    ranges: list[tuple[int, int, int, Path]] = []
    for idx, part_path in enumerate(part_paths):
        start = idx * base
        end = (total_size - 1) if idx == n_segs - 1 else (start + base - 1)
        ranges.append((idx, start, end, part_path))

    already = sum(
        min(p.stat().st_size, (end - start + 1)) if p.is_file() else 0
        for _, start, end, p in ranges
    )
    lock = threading.Lock()

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
    ) as progress:
        task_id = progress.add_task(f"{dest.name} ({n_segs}x)", total=total_size, completed=already)

        def _on_bytes(n: int) -> None:
            with lock:
                progress.update(task_id, advance=n)

        with ThreadPoolExecutor(max_workers=n_segs) as pool:
            futures = [
                pool.submit(_download_segment, url, p, start, end, chunk_size, _on_bytes)
                for _, start, end, p in ranges
            ]
            for fut in as_completed(futures):
                fut.result()

    # Merge segments sequentially in main thread (safe on Windows)
    tmp_path = dest.with_name(f"{dest.name}.tmp")
    try:
        with tmp_path.open("wb") as out_fh:
            for _, _, _, part_path in ranges:
                with part_path.open("rb") as in_fh:
                    shutil.copyfileobj(in_fh, out_fh, length=4 * 1024 * 1024)
        final_size = tmp_path.stat().st_size
        if final_size != total_size:
            raise RuntimeError(
                f"Merged file size mismatch for {dest.name}: {final_size} != {total_size}"
            )
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    for _, _, _, part_path in ranges:
        part_path.unlink(missing_ok=True)
    return dest


def find_abdm_cli(explicit_path: Path | None = None) -> Path | None:
    """Locate ABDownloadManagerCli executable on the machine."""
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    found = shutil.which("ABDownloadManagerCli")
    if found:
        return Path(found)
    if _DEFAULT_ABDM_CLI.is_file():
        return _DEFAULT_ABDM_CLI
    return None


def build_abdm_add_cmd(
    cli_path: Path,
    url: str,
    folder: Path,
    filename: str,
    start: bool = True,
) -> list[str]:
    """Build verified ABDownloadManagerCli command to queue and optionally start an HTTP file."""
    cmd = [
        str(cli_path),
        "download",
        "add",
        "http",
        f"--link={url}",
        f"--folder={folder.resolve()}",
        f"--name={filename}",
    ]
    if start:
        cmd.append("--start")
    return cmd


def enqueue_abdm_download(
    cli_path: Path,
    url: str,
    folder: Path,
    filename: str,
    start: bool = True,
    timeout: int = 30,
) -> str:
    """Queue an HTTP download inside AB Download Manager via its CLI."""
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_abdm_add_cmd(cli_path, url=url, folder=folder, filename=filename, start=start)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"ABDownloadManagerCli failed (exit {proc.returncode}) for {filename}: {detail}"
        )
    return (proc.stdout or "").strip()


def extract_kitti_archives(root_dir: Path, components: list[str]) -> list[dict[str, Any]]:
    """Extract already-downloaded KITTI Tracking ZIP archives from _archives/ into root_dir."""
    archive_dir = root_dir / "_archives"
    results: list[dict[str, Any]] = []
    for comp in components:
        if comp not in KITTI_TRACKING_URLS:
            raise ValueError(
                f"Unknown KITTI component '{comp}'. Allowed: {list(KITTI_TRACKING_URLS.keys())}"
            )
        url = KITTI_TRACKING_URLS[comp]
        dest = archive_dir / Path(url).name
        if not dest.is_file():
            results.append(
                {
                    "component": comp,
                    "url": url,
                    "dest": str(dest),
                    "estimated_size": ESTIMATED_SIZE_MB[comp],
                    "status": "missing_archive",
                }
            )
            continue
        with zipfile.ZipFile(dest, "r") as zf:
            infos = zf.infolist()
            if len(infos) > 100_000:
                raise ValueError(f"Archive {dest.name} exceeds safe member limit ({len(infos)})")
            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > 120 * 1024**3:
                raise ValueError(
                    f"Archive {dest.name} exceeds safe uncompressed limit ({total_uncompressed} B)"
                )
            zf.extractall(root_dir)
        results.append(
            {
                "component": comp,
                "url": url,
                "dest": str(dest),
                "estimated_size": ESTIMATED_SIZE_MB[comp],
                "status": "extracted",
            }
        )
    return results


def download_kitti_tracking(
    root_dir: Path,
    components: list[str] | None = None,
    extract: bool = False,
    dry_run: bool = True,
    probe_remote: bool = False,
    backend: Literal["python", "abdm"] = "python",
    connections: int = 8,
    abdm_cli: Path | None = None,
    extract_only: bool = False,
) -> list[dict[str, Any]]:
    """Plan, download (parallel Python Range or ABDM), or extract KITTI Tracking archives."""
    selected = components or list(KITTI_TRACKING_URLS.keys())
    unknown = [c for c in selected if c not in KITTI_TRACKING_URLS]
    if unknown:
        raise ValueError(
            f"Unknown KITTI components {unknown}. Allowed: {list(KITTI_TRACKING_URLS.keys())}"
        )

    if extract_only:
        return extract_kitti_archives(root_dir, selected)

    cli_path: Path | None = None
    if backend == "abdm" and not dry_run:
        cli_path = find_abdm_cli(abdm_cli)
        if cli_path is None:
            raise FileNotFoundError(
                "ABDownloadManagerCli not found. Pass --abdm-cli or use --backend python."
            )

    results: list[dict[str, Any]] = []
    archive_dir = root_dir / "_archives"
    for comp in selected:
        url = KITTI_TRACKING_URLS[comp]
        filename = Path(url).name
        dest = archive_dir / filename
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
            if backend == "abdm":
                assert cli_path is not None
                enqueue_abdm_download(cli_path, url=url, folder=archive_dir, filename=filename)
                entry["status"] = "queued_in_abdm"
            else:
                download_file_parallel(url, dest, connections=connections)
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
