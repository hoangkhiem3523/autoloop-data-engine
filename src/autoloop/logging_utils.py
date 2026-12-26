"""Structured JSONL logging and reproducible RunManifest tracking."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from rich.logging import RichHandler

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonlFormatter(logging.Formatter):
    """Formats log records as single-line UTF-8 JSON objects."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def format(self, record: logging.LogRecord) -> str:
        extra: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
                extra[key] = value
        if record.exc_info:
            extra["traceback"] = self.formatException(record.exc_info)
        payload = {
            "timestamp_utc": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "run_id": self.run_id,
            "logger": record.name,
            "message": record.getMessage(),
            "extra": extra,
        }
        return json.dumps(payload, ensure_ascii=False, default=str)


class RunManifest(BaseModel):
    """Immutable audit manifest emitted for every CLI / pipeline execution."""

    run_id: str
    command: str
    status: Literal["running", "success", "failed"] = "running"
    started_at_utc: str
    finished_at_utc: str | None = None
    duration_sec: float | None = None
    git_sha: str
    git_dirty: bool | None
    config_sha256: dict[str, str] = Field(default_factory=dict)
    python_version: str
    platform: str
    log_file: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def get_git_status() -> tuple[str, bool | None]:
    """Return current (git_sha, is_dirty), degrading gracefully outside git repos."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown", None

    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return sha, bool(status_out)
    except Exception:
        return sha, None


_get_git_status = get_git_status


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _sanitize_command_name(command: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in command).strip("_")
    return cleaned or "run"


class RunContext:
    """Context manager attaching console + JSONL logging and emitting a RunManifest on exit."""

    def __init__(
        self,
        command: str,
        config_sha256: dict[str, str] | None = None,
        log_dir: Path | str = "logs/runs",
        manifest_dir: Path | str = "logs/manifests",
        level: str = "INFO",
        console_rich: bool = True,
        jsonl_enabled: bool = True,
        inputs: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        safe_cmd = _sanitize_command_name(command)
        self.run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{safe_cmd}_{uuid.uuid4().hex[:6]}"
        self.command = command
        self.log_dir = Path(log_dir)
        self.manifest_dir = Path(manifest_dir)
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.console_rich = console_rich
        self.jsonl_enabled = jsonl_enabled

        git_sha, git_dirty = _get_git_status()
        self.log_path: Path | None = (
            self.log_dir / f"{self.run_id}.jsonl" if self.jsonl_enabled else None
        )
        self.manifest_path: Path = self.manifest_dir / f"{self.run_id}.json"

        self.manifest = RunManifest(
            run_id=self.run_id,
            command=command,
            status="running",
            started_at_utc=now.isoformat(),
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_sha256=dict(config_sha256 or {}),
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            log_file=str(self.log_path) if self.log_path else None,
            inputs=dict(inputs or {}),
        )
        self.logger = logging.getLogger(f"autoloop.run.{self.run_id}")
        self._handlers: list[logging.Handler] = []
        self._t0: float = 0.0

    def __enter__(self) -> RunContext:
        self._t0 = time.perf_counter()
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.logger.setLevel(self.level)
        self.logger.propagate = False

        if self.console_rich:
            console_handler = RichHandler(
                rich_tracebacks=True,
                show_time=False,
                show_path=False,
                markup=False,
            )
            console_handler.setLevel(self.level)
            self.logger.addHandler(console_handler)
            self._handlers.append(console_handler)

        if self.jsonl_enabled and self.log_path is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(self.log_path, encoding="utf-8")
            file_handler.setLevel(self.level)
            file_handler.setFormatter(JsonlFormatter(run_id=self.run_id))
            self.logger.addHandler(file_handler)
            self._handlers.append(file_handler)

        self.log_event("run_started", command=self.command, git_sha=self.manifest.git_sha)
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        duration = round(time.perf_counter() - self._t0, 4)
        self.manifest.finished_at_utc = _utc_now().isoformat()
        self.manifest.duration_sec = duration

        if exc is None:
            self.manifest.status = "success"
            self.log_event("run_finished", status="success", duration_sec=duration)
        else:
            self.manifest.status = "failed"
            self.manifest.error = "".join(traceback.format_exception(exc_type, exc, tb))
            self.logger.error(
                "run_failed",
                extra={"event": "run_failed", "error_type": exc_type.__name__, "error": str(exc)},
                exc_info=(exc_type, exc, tb),
            )

        self.manifest_path.write_text(
            self.manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )

        # Always detach and close handlers so Windows releases file locks immediately.
        for handler in self._handlers:
            self.logger.removeHandler(handler)
            try:
                handler.flush()
            finally:
                handler.close()
        self._handlers.clear()
        return False

    def log_event(self, event: str, level: int = logging.INFO, **fields: Any) -> None:
        self.logger.log(level, event, extra={"event": event, **fields})

    def record_input(self, key: str, value: Any) -> None:
        self.manifest.inputs[key] = value

    def record_output(self, key: str, value: Any) -> None:
        self.manifest.outputs[key] = value

    def record_metric(self, key: str, value: Any) -> None:
        self.manifest.metrics[key] = value
