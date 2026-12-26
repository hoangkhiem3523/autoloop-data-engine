"""Thread-safe, append-only JSONL decision audit ledger."""

from __future__ import annotations

import re
import threading
from collections import deque
from pathlib import Path

from autoloop.decision.models import DecisionRecord

_SAFE_LEDGER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_LEDGER_LOCKS: dict[Path, threading.Lock] = {}
_LEDGER_LOCKS_GUARD = threading.Lock()


def _get_lock(path: Path) -> threading.Lock:
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _LEDGER_LOCKS[path] = lock
        return lock


def _safe_ledger_path(decisions_dir: Path, name: str = "decision_ledger") -> Path:
    if not _SAFE_LEDGER_NAME_RE.match(name):
        raise ValueError(f"Invalid ledger name: {name!r}")
    base = decisions_dir.resolve()
    target = (base / f"{name}.jsonl").resolve()
    if target.parent != base:
        raise ValueError("Path traversal attempt blocked")
    return target


def append_decision_record(
    decisions_dir: Path,
    record: DecisionRecord,
    name: str = "decision_ledger",
) -> Path:
    """Append a validated DecisionRecord as one UTF-8 JSONL line."""
    path = _safe_ledger_path(decisions_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _get_lock(path):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
    return path


def load_decision_records(
    decisions_dir: Path,
    limit: int = 50,
    name: str = "decision_ledger",
) -> list[DecisionRecord]:
    """Read up to the latest ``limit`` valid records (newest first) safely."""
    if limit <= 0:
        return []
    path = _safe_ledger_path(decisions_dir, name)
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8") as fh:
            tail = deque(fh, maxlen=limit)
    except OSError:
        return []

    records: list[DecisionRecord] = []
    for raw in reversed(tail):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(DecisionRecord.model_validate_json(stripped))
        except Exception:
            import logging

            logging.getLogger(__name__).warning("Skipping corrupt decision ledger line in %s", path)
            continue
    return records
