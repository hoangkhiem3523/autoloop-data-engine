"""Zero-dependency local HTTP Control Tower for AutoLoop Data Engine."""

from __future__ import annotations

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from autoloop import __version__
from autoloop.config import load_project_config
from autoloop.data.download_kitti import verify_kitti_tracking_layout
from autoloop.logging_utils import get_git_status

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DASHBOARD_TEMPLATE_PATH = Path(__file__).with_name("dashboard.html")


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def read_run_log_lines(
    project_root: Path, run_id: str, limit: int = 200
) -> list[dict[str, Any]]:
    """Safely read parsed JSONL entries for a run_id, blocking path traversal."""
    if not _SAFE_RUN_ID_RE.match(run_id):
        raise ValueError(f"Invalid run_id: {run_id!r}")
    runs_dir = (project_root / "logs" / "runs").resolve()
    target = (runs_dir / f"{run_id}.jsonl").resolve()
    if target.parent != runs_dir:
        raise ValueError("Path traversal attempt blocked")
    if not target.is_file():
        raise FileNotFoundError(f"Log file not found for run_id={run_id}")

    lines: list[dict[str, Any]] = []
    for raw in target.read_text(encoding="utf-8").splitlines()[-limit:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            lines.append(json.loads(raw))
        except json.JSONDecodeError:
            lines.append({"message": raw, "level": "RAW"})
    return lines


def build_dashboard_payload(
    project_root: Path = Path("."),
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Aggregate live repo, dataset, EDA, Auto-QC, and RunManifest state."""
    cfg_dir = config_dir or (project_root / "configs")
    git_sha, git_dirty = get_git_status()

    cfg_sha: dict[str, str] = {}
    dataset_root = project_root / "data" / "kitti_tracking"
    if cfg_dir.is_dir():
        try:
            cfg, cfg_sha = load_project_config(cfg_dir)
            dataset_root = project_root / cfg.dataset.root_dir
        except Exception:
            cfg_sha = {}

    dataset_layout = verify_kitti_tracking_layout(dataset_root)
    eda_summary = _safe_read_json(project_root / "logs" / "runs" / "eda_summary.json")
    split_manifest = _safe_read_json(project_root / "logs" / "manifests" / "split_manifest.json")
    qc_report = _safe_read_json(project_root / "logs" / "runs" / "qc_flags.json")
    if qc_report is None:
        qc_report = _safe_read_json(
            project_root / "data" / "synthetic" / "kitti_demo" / "qc_report.json"
        )

    yolo_manifest = _safe_read_json(
        project_root / "data" / "processed" / "yolo_seed10" / "export_manifest.json"
    )
    mining_queue = _safe_read_json(project_root / "logs" / "runs" / "mining_queue.json")

    manifest_dir = project_root / "logs" / "manifests"
    recent_runs: list[dict[str, Any]] = []
    if manifest_dir.is_dir():
        files = sorted(
            (p for p in manifest_dir.glob("*.json") if p.name != "split_manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:25]
        for p in files:
            item = _safe_read_json(p)
            if item and "run_id" in item:
                recent_runs.append(item)

    return {
        "name": "autoloop-data-engine",
        "version": __version__,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_sha256": cfg_sha,
        "dataset_layout": dataset_layout,
        "eda_summary": eda_summary,
        "split_manifest": split_manifest,
        "qc_report": qc_report,
        "yolo_manifest": yolo_manifest,
        "mining_queue": mining_queue,
        "recent_runs": recent_runs,
    }


def _make_handler(project_root: Path, config_dir: Path | None) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = _DASHBOARD_TEMPLATE_PATH.read_text(encoding="utf-8")
                self._send_html(html)
                return

            if path == "/api/state":
                self._send_json(build_dashboard_payload(project_root, config_dir))
                return

            if path.startswith("/api/runs/") and path.endswith("/log"):
                run_id = path[len("/api/runs/") : -len("/log")].strip("/")
                try:
                    lines = read_run_log_lines(project_root, run_id)
                except ValueError:
                    self._send_json({"error": "Invalid run_id"}, HTTPStatus.BAD_REQUEST)
                    return
                except FileNotFoundError:
                    self._send_json({"error": "Log not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"run_id": run_id, "lines": lines})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return DashboardHandler


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: Path = Path("."),
    config_dir: Path | None = None,
) -> None:
    """Start the local AutoLoop Control Tower HTTP server."""
    server = ThreadingHTTPServer((host, port), _make_handler(project_root.resolve(), config_dir))
    print(f"AutoLoop Control Tower running at http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
