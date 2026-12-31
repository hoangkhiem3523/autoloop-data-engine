"""Zero-dependency local HTTP Control Tower for AutoLoop Data Engine."""

from __future__ import annotations

import hmac
import json
import re
import secrets
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from autoloop import __version__
from autoloop.config import DatasetConfig, load_project_config
from autoloop.data.download_kitti import verify_kitti_tracking_layout
from autoloop.decision.engine import (
    build_decision_agent_state,
    decide_next_pipeline_action,
    triage_review_queue,
)
from autoloop.decision.ledger import load_decision_records
from autoloop.logging_utils import get_git_status
from autoloop.review.store import (
    ReviewDecision,
    append_review_decision,
    build_frame_review_bundle,
    load_review_decisions,
    summarize_review_ledger,
)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}\Z")
_SAFE_SEQ_ID_RE = re.compile(r"^\d{4}\Z")
_MAX_POST_BYTES = 1_048_576  # 1 MiB strict ceiling (RT-04)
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
    with target.open("r", encoding="utf-8") as fh:
        tail = deque(fh, maxlen=limit)
    for raw in tail:
        raw = raw.strip()
        if not raw:
            continue
        try:
            lines.append(json.loads(raw))
        except json.JSONDecodeError:
            lines.append({"message": raw, "level": "RAW"})
    return lines


_CANONICAL_STAGE1_RUNS: tuple[tuple[str, str, str, int], ...] = (
    ("seed10", "Seed YOLO11s", "seed", 10),
    ("r2_rand", "Random R2", "random", 20),
    ("r2_al", "AutoLoop AL R2", "al", 20),
    ("r3_rand", "Random R3", "random", 30),
    ("r3_al", "AutoLoop AL R3", "al", 30),
)
_OOD_MODEL_IDS: tuple[str, ...] = ("seed10", "r2_al", "r3_al")


def _nested_get(data: dict[str, Any] | None, *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _load_stage1_summary(runs_dir: Path) -> dict[str, Any]:
    """Aggregate Stage 1 AL, nuScenes OOD, 4D offboard, and SEA audit artifacts."""
    al_runs: list[dict[str, Any]] = []
    for run_id, label, method, pool_pct in _CANONICAL_STAGE1_RUNS:
        val = _safe_read_json(runs_dir / f"eval_{run_id}_val.json")
        test = _safe_read_json(runs_dir / f"eval_{run_id}_test.json")
        if val is None and test is None:
            continue
        dec_rel = _safe_read_json(runs_dir / f"decision_release_{run_id}.json")
        gate = _nested_get(test, "regression_gate")
        gate_passed = gate.get("passed") if isinstance(gate, dict) else None
        easy_delta = _nested_get(gate, "deltas", "easy") if isinstance(gate, dict) else None
        al_runs.append(
            {
                "run_id": run_id,
                "label": label,
                "method": method,
                "pool_pct": pool_pct,
                "val_mAP50": _nested_get(val, "overall", "mAP50"),
                "test_mAP50": _nested_get(test, "overall", "mAP50"),
                "test_easy": _nested_get(test, "slices", "easy", "mAP50"),
                "test_hard": _nested_get(test, "slices", "hard", "mAP50"),
                "test_occluded": _nested_get(test, "slices", "occluded", "mAP50"),
                "test_far": _nested_get(test, "slices", "far", "mAP50"),
                "test_small": _nested_get(test, "slices", "small", "mAP50"),
                "test_cyclist": _nested_get(test, "overall", "per_class", "cyclist", "ap50"),
                "gate_passed": gate_passed,
                "easy_delta": easy_delta,
                "release_verdict": _nested_get(dec_rel, "release", "verdict"),
            }
        )

    nuscenes_ood: list[dict[str, Any]] = []
    for model_id in _OOD_MODEL_IDS:
        ood = _safe_read_json(runs_dir / f"nuscenes_ood_{model_id}.json")
        if ood is None:
            continue
        nuscenes_ood.append(
            {
                "model_id": model_id,
                "overall_mAP50": _nested_get(ood, "overall", "mAP50"),
                "overall_gt": _nested_get(ood, "overall", "gt_count"),
                "overall_frames": _nested_get(ood, "overall", "frames"),
                "day_mAP50": _nested_get(ood, "by_condition", "day", "mAP50"),
                "day_frames": _nested_get(ood, "by_condition", "day", "frames"),
                "night_mAP50": _nested_get(ood, "by_condition", "night", "mAP50"),
                "night_frames": _nested_get(ood, "by_condition", "night", "frames"),
                "night_after_rain_mAP50": _nested_get(
                    ood, "by_condition", "night_after_rain", "mAP50"
                ),
                "night_after_rain_frames": _nested_get(
                    ood, "by_condition", "night_after_rain", "frames"
                ),
                "night_vs_day_delta": _nested_get(
                    ood, "domain_shift", "night_vs_day", "macro_delta_mAP50"
                ),
                "rain_vs_day_delta": _nested_get(
                    ood, "domain_shift", "night_after_rain_vs_day", "macro_delta_mAP50"
                ),
            }
        )

    nusc_eda_raw = _safe_read_json(runs_dir / "nuscenes_eda_summary.json")
    nuscenes_eda = (
        {
            "totals": nusc_eda_raw.get("totals") or {},
            "scenes_by_condition": nusc_eda_raw.get("scenes_by_condition") or {},
            "class_counts": nusc_eda_raw.get("class_counts") or {},
        }
        if nusc_eda_raw is not None
        else None
    )

    off4d_raw = _safe_read_json(runs_dir / "offboard_4d_full21.json")
    if off4d_raw is None:
        off4d_raw = _safe_read_json(runs_dir / "offboard_4d_summary.json")
    offboard_4d: dict[str, Any] | None = None
    if (
        off4d_raw is not None
        and isinstance(off4d_raw.get("reports"), list)
        and off4d_raw["reports"]
    ):
        reports = [r for r in off4d_raw["reports"] if isinstance(r, dict)]
        if reports:
            total_tracks = 0
            static_tracks = 0
            dynamic_tracks = 0
            sparse_tracks = 0
            rescued_tracks = 0
            jitter_before_w = 0.0
            jitter_before_n = 0
            jitter_after_w = 0.0
            jitter_after_n = 0
            jitter_before_u: list[float] = []
            jitter_after_u: list[float] = []
            density_vals: list[float] = []
            seq_rows: list[dict[str, Any]] = []

            for rep in reports:
                tr = int(rep.get("tracks_processed") or 0)
                st = int(rep.get("static_tracks") or 0)
                dy = int(rep.get("dynamic_tracks") or 0)
                sm = rep.get("smoothing_summary") or {}
                ms = rep.get("multisweep_rescue") or {}
                sp = int(ms.get("sparse_tracks_lt15pts") or 0)
                rs = int(ms.get("rescued_to_ge15pts") or 0)
                rr = ms.get("rescue_rate_pct")
                jb = sm.get("mean_pos_jitter_before_m")
                ja = sm.get("mean_pos_jitter_after_m")
                dg = ms.get("mean_density_gain_ratio")

                total_tracks += tr
                static_tracks += st
                dynamic_tracks += dy
                sparse_tracks += sp
                rescued_tracks += rs
                if isinstance(jb, (int, float)):
                    jitter_before_u.append(float(jb))
                    if tr > 0:
                        jitter_before_w += float(jb) * tr
                        jitter_before_n += tr
                if isinstance(ja, (int, float)):
                    jitter_after_u.append(float(ja))
                    if tr > 0:
                        jitter_after_w += float(ja) * tr
                        jitter_after_n += tr
                if isinstance(dg, (int, float)):
                    density_vals.append(float(dg))

                seq_rows.append(
                    {
                        "seq_id": str(rep.get("seq_id", "")),
                        "tracks_processed": tr,
                        "static_tracks": st,
                        "dynamic_tracks": dy,
                        "pos_jitter_before_m": jb,
                        "pos_jitter_after_m": ja,
                        "sparse_tracks": sp,
                        "rescued_tracks": rs,
                        "rescue_rate_pct": rr,
                        "mean_density_gain_ratio": dg,
                    }
                )

            offboard_4d = {
                "sequences_count": len(seq_rows),
                "window_radius": int(off4d_raw.get("window_radius", 2)),
                "total_tracks": total_tracks,
                "static_tracks": static_tracks,
                "dynamic_tracks": dynamic_tracks,
                "sparse_tracks": sparse_tracks,
                "rescued_tracks": rescued_tracks,
                "rescue_rate_pct": (
                    round(rescued_tracks / sparse_tracks * 100.0, 2) if sparse_tracks > 0 else 0.0
                ),
                "mean_pos_jitter_before_m": (
                    round(jitter_before_w / jitter_before_n, 4) if jitter_before_n > 0 else None
                ),
                "mean_pos_jitter_after_m": (
                    round(jitter_after_w / jitter_after_n, 4) if jitter_after_n > 0 else None
                ),
                "unweighted_pos_jitter_before_m": (
                    round(sum(jitter_before_u) / len(jitter_before_u), 4)
                    if jitter_before_u
                    else None
                ),
                "unweighted_pos_jitter_after_m": (
                    round(sum(jitter_after_u) / len(jitter_after_u), 4)
                    if jitter_after_u
                    else None
                ),
                "mean_density_gain_ratio": (
                    round(sum(density_vals) / len(density_vals), 2) if density_vals else None
                ),
                "sequences": seq_rows,
            }

    sea_raw = _safe_read_json(runs_dir / "sea_visaitech_audit.json")
    sea_audit = (
        {
            "repo_id": sea_raw.get("repo_id"),
            "label_files": sea_raw.get("label_files"),
            "malformed_rows": sea_raw.get("malformed_rows"),
            "unified_class_counts": sea_raw.get("unified_class_counts") or {},
            "two_wheeler_share_pct": sea_raw.get("two_wheeler_share_pct"),
            "note": sea_raw.get("note"),
        }
        if sea_raw is not None
        else None
    )

    s11_dir = runs_dir / "stage1_1"
    stage1_1_runs: list[dict[str, Any]] = []
    stage1_1_specs = (
        ("seed10_11l", "Stage 1.1 Seed YOLO11l 1280px", "seed", 10, "eval_seed10_11l_test.json"),
        (
            "r2_vlm_nr_11l",
            "Stage 1.1 AL-VLM + Night/Rain YOLO11l",
            "al",
            20,
            "eval_r2_vlm_nr_test.json",
        ),
    )
    for run_id, label, method, pool_pct, test_name in stage1_1_specs:
        test = _safe_read_json(s11_dir / test_name)
        if test is None:
            continue
        gate = _nested_get(test, "regression_gate")
        gate_passed = gate.get("passed") if isinstance(gate, dict) else None
        easy_delta = _nested_get(gate, "deltas", "easy") if isinstance(gate, dict) else None
        metrics_raw = _safe_read_json(s11_dir / f"{run_id}_1280_metrics.json")
        stage1_1_runs.append(
            {
                "run_id": run_id,
                "label": label,
                "method": method,
                "pool_pct": pool_pct,
                "val_mAP50": _nested_get(metrics_raw, "val", "mAP50"),
                "test_mAP50": _nested_get(test, "overall", "mAP50"),
                "test_easy": _nested_get(test, "slices", "easy", "mAP50"),
                "test_hard": _nested_get(test, "slices", "hard", "mAP50"),
                "test_occluded": _nested_get(test, "slices", "occluded", "mAP50"),
                "test_far": _nested_get(test, "slices", "far", "mAP50"),
                "test_small": _nested_get(test, "slices", "small", "mAP50"),
                "test_cyclist": _nested_get(test, "overall", "per_class", "cyclist", "ap50"),
                "gate_passed": gate_passed,
                "easy_delta": easy_delta,
                "release_verdict": None,
            }
        )

    stage1_1_ood: list[dict[str, Any]] = []
    s11_ood = _safe_read_json(s11_dir / "nuscenes_ood_r2_vlm_nr_11l.json")
    if s11_ood is not None:
        stage1_1_ood.append(
            {
                "model_id": "r2_vlm_nr_11l",
                "overall_mAP50": _nested_get(s11_ood, "overall", "mAP50"),
                "overall_gt": _nested_get(s11_ood, "overall", "gt_count"),
                "overall_frames": _nested_get(s11_ood, "overall", "frames"),
                "day_mAP50": _nested_get(s11_ood, "by_condition", "day", "mAP50"),
                "day_frames": _nested_get(s11_ood, "by_condition", "day", "frames"),
                "night_mAP50": _nested_get(s11_ood, "by_condition", "night", "mAP50"),
                "night_frames": _nested_get(s11_ood, "by_condition", "night", "frames"),
                "night_after_rain_mAP50": _nested_get(
                    s11_ood, "by_condition", "night_after_rain", "mAP50"
                ),
                "night_after_rain_frames": _nested_get(
                    s11_ood, "by_condition", "night_after_rain", "frames"
                ),
                "night_vs_day_delta": _nested_get(
                    s11_ood, "domain_shift", "night_vs_day", "macro_delta_mAP50"
                ),
                "rain_vs_day_delta": _nested_get(
                    s11_ood, "domain_shift", "night_after_rain_vs_day", "macro_delta_mAP50"
                ),
            }
        )

    return {
        "al_runs": al_runs,
        "stage1_1_runs": stage1_1_runs,
        "nuscenes_ood": nuscenes_ood,
        "stage1_1_ood": stage1_1_ood,
        "nuscenes_eda": nuscenes_eda,
        "offboard_4d": offboard_4d,
        "sea_audit": sea_audit,
    }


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
    eval_report = _safe_read_json(project_root / "logs" / "runs" / "eval_report.json")
    onnx_bench = _safe_read_json(project_root / "logs" / "runs" / "onnx_bench.json")
    try:
        review_summary = summarize_review_ledger(project_root / "logs" / "reviews")
    except Exception:
        review_summary = {
            "round_id": "round_current",
            "total_reviewed": 0,
            "counts": {"approve": 0, "reject": 0, "flag": 0},
        }
    try:
        cfg, _ = load_project_config(cfg_dir)
        next_act = decide_next_pipeline_action(
            {
                "dataset_layout": dataset_layout,
                "eda_summary": eda_summary,
                "yolo_manifest": yolo_manifest,
                "mining_queue": mining_queue,
                "review_summary": review_summary,
                "eval_report": eval_report,
            },
            cfg.decision_policy,
            al_cfg=cfg.active_learning,
        )
        decision_summary = {
            "action_id": next_act.action_id,
            "risk": next_act.risk,
            "ledger_count": len(load_decision_records(project_root / "logs" / "decisions", 50)),
        }
    except Exception:
        decision_summary = {
            "action_id": "UNKNOWN",
            "risk": "low",
            "ledger_count": 0,
        }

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
        "eval_report": eval_report,
        "onnx_bench": onnx_bench,
        "review_summary": review_summary,
        "decision_summary": decision_summary,
        "stage1_summary": _load_stage1_summary(project_root / "logs" / "runs"),
        "recent_runs": recent_runs,
    }


def _load_dataset_cfg(project_root: Path, config_dir: Path | None) -> tuple[DatasetConfig, Path]:
    cfg_dir = config_dir or (project_root / "configs")
    cfg, _ = load_project_config(cfg_dir)
    return cfg.dataset, project_root / cfg.dataset.root_dir


def _build_review_queue_payload(
    project_root: Path,
    config_dir: Path | None,
    round_id: str = "round_current",
) -> dict[str, Any]:
    decisions = load_review_decisions(project_root / "logs" / "reviews", round_id)
    ds_cfg, _ = _load_dataset_cfg(project_root, config_dir)
    allowed_pool = set(ds_cfg.sequence_split.train_pool)
    if not allowed_pool:
        raise RuntimeError("train_pool allowlist is empty; failing closed.")

    mq = _safe_read_json(project_root / "logs" / "runs" / "mining_queue.json")
    items: list[dict[str, Any]] = []
    source = "empty"

    if mq and mq.get("queue"):
        source = "mining_queue"
        for q in mq["queue"]:
            seq_id = str(q["seq_id"])
            if seq_id not in allowed_pool:
                continue  # strict train_pool allowlist (RT-06 / R2-02)
            fid = int(q["frame_id"])
            dec = decisions.get((seq_id, fid))
            items.append(
                {
                    "seq_id": seq_id,
                    "frame_id": fid,
                    "score": q.get("composite_score", 0.0),
                    "rationale": q.get("rationale", "mining queue"),
                    "decision": dec.decision if dec else None,
                    "notes": dec.notes if dec else "",
                }
            )
    else:
        eda = _safe_read_json(project_root / "logs" / "runs" / "eda_summary.json")
        if eda:
            source = "eda_qc_fallback"
            seen: set[tuple[str, int]] = set()
            for flag in eda.get("qc_flags_sample", []):
                seq_id = str(flag["seq_id"])
                if seq_id not in allowed_pool:
                    continue  # NEVER leak val/golden_test into Review Gate (RT-06 / R2-02)
                fid = int(flag["frame_id"])
                if (seq_id, fid) in seen:
                    continue
                seen.add((seq_id, fid))
                dec = decisions.get((seq_id, fid))
                items.append(
                    {
                        "seq_id": seq_id,
                        "frame_id": fid,
                        "score": 1.0 if flag.get("severity") == "error" else 0.7,
                        "rationale": f"{flag.get('rule_id')}: {flag.get('message', '')}",
                        "decision": dec.decision if dec else None,
                        "notes": dec.notes if dec else "",
                    }
                )
                if len(items) >= 40:
                    break
            if len(items) < 10:
                for seq in eda.get("sequences", []):
                    if seq.get("split") != "train_pool":
                        continue
                    key = (str(seq["seq_id"]), 0)
                    if key in seen:
                        continue
                    seen.add(key)
                    dec = decisions.get(key)
                    items.append(
                        {
                            "seq_id": key[0],
                            "frame_id": 0,
                            "score": 0.5,
                            "rationale": "train_pool sample frame",
                            "decision": dec.decision if dec else None,
                            "notes": dec.notes if dec else "",
                        }
                    )
                    if len(items) >= 20:
                        break

    return {
        "round_id": round_id,
        "source": source,
        "summary": summarize_review_ledger(project_root / "logs" / "reviews", round_id),
        "items": items,
    }


def _is_ascii_digits(val: str) -> bool:
    return bool(val) and val.isascii() and val.isdigit()


def _make_handler(
    project_root: Path,
    config_dir: Path | None,
    port: int = 8765,
    csrf_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    token = csrf_token or secrets.token_hex(24)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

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

        def _host_allowed(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            return bool(host) and (host in allowed_hosts)

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._send_json({"error": "Forbidden Host"}, HTTPStatus.FORBIDDEN)
                return
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = _DASHBOARD_TEMPLATE_PATH.read_text(encoding="utf-8")
                meta = f'<meta name="autoloop-csrf" content="{token}" />\n</head>'
                self._send_html(html.replace("</head>", meta, 1))
                return

            if path == "/api/state":
                self._send_json(build_dashboard_payload(project_root, config_dir))
                return

            if path == "/api/decision/state":
                qs = parse_qs(parsed.query)
                round_id = (qs.get("round_id") or ["round_current"])[0]
                if not re.match(r"^[A-Za-z0-9_-]{1,64}\Z", round_id):
                    self._send_json({"error": "Invalid round_id"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    payload = build_decision_agent_state(project_root, config_dir, round_id)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return

            if path == "/api/review/queue":
                qs = parse_qs(parsed.query)
                round_id = (qs.get("round_id") or ["round_current"])[0]
                try:
                    payload = _build_review_queue_payload(project_root, config_dir, round_id)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return

            if path == "/api/review/frame":
                qs = parse_qs(parsed.query)
                seq_id = (qs.get("seq") or [""])[0]
                frame_raw = (qs.get("frame") or [""])[0]
                if not _SAFE_SEQ_ID_RE.match(seq_id) or not _is_ascii_digits(frame_raw):
                    self._send_json({"error": "Invalid seq or frame"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    ds_cfg, ds_root = _load_dataset_cfg(project_root, config_dir)
                    if seq_id not in set(ds_cfg.sequence_split.train_pool):
                        self._send_json(
                            {"error": "Sequence is outside train_pool (locked split)"},
                            HTTPStatus.FORBIDDEN,
                        )
                        return
                    bundle = build_frame_review_bundle(ds_root, seq_id, int(frame_raw), ds_cfg)
                except (ValueError, OSError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(bundle)
                return

            if path.startswith("/api/kitti/image/"):
                parts = path[len("/api/kitti/image/") :].strip("/").split("/")
                if (
                    len(parts) != 2
                    or not _SAFE_SEQ_ID_RE.match(parts[0])
                    or not _is_ascii_digits(parts[1])
                ):
                    self._send_json({"error": "Invalid image path"}, HTTPStatus.BAD_REQUEST)
                    return
                seq_id, fid = parts[0], int(parts[1])
                try:
                    ds_cfg, ds_root = _load_dataset_cfg(project_root, config_dir)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                if seq_id not in set(ds_cfg.sequence_split.train_pool):
                    self._send_json(
                        {"error": "Sequence image is outside train_pool (locked split)"},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
                img_path = ds_root / "training" / "image_02" / seq_id / f"{fid:06d}.png"
                if not img_path.is_file():
                    self._send_json({"error": "Image not extracted yet"}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    raw = img_path.read_bytes()
                except OSError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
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

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_allowed():
                self._send_json({"error": "Forbidden Host"}, HTTPStatus.FORBIDDEN)
                return
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in allowed_origins:
                self._send_json({"error": "Forbidden Origin"}, HTTPStatus.FORBIDDEN)
                return
            provided_csrf = self.headers.get("X-AutoLoop-Token") or ""
            if not hmac.compare_digest(provided_csrf, token):
                self._send_json({"error": "Invalid CSRF token"}, HTTPStatus.FORBIDDEN)
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"error": "Content-Type must be application/json"},
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return

            parsed = urlparse(self.path)
            if parsed.path not in ("/api/review/decision", "/api/decision/triage"):
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            raw_len = self.headers.get("Content-Length", "")
            if not _is_ascii_digits(raw_len):
                self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
                return
            length = int(raw_len)
            if length <= 0 or length > _MAX_POST_BYTES:
                self._send_json(
                    {"error": f"Payload size must be 1..{_MAX_POST_BYTES} bytes"},
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE if length > _MAX_POST_BYTES
                    else HTTPStatus.BAD_REQUEST,
                )
                return

            if parsed.path == "/api/decision/triage":
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                    round_id = str(body.get("round_id", "round_current"))
                    if not re.match(r"^[A-Za-z0-9_-]{1,64}\Z", round_id):
                        raise ValueError(f"Invalid round_id: {round_id!r}")
                    apply_flag = body.get("apply", False)
                    if not isinstance(apply_flag, bool):
                        raise ValueError("'apply' must be a boolean")
                    triage_res = triage_review_queue(
                        project_root=project_root,
                        config_dir=config_dir,
                        round_id=round_id,
                        apply=apply_flag,
                    )
                    state_out = build_decision_agent_state(project_root, config_dir, round_id)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, "triage": triage_res, "state": state_out})
                return

            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                # Prevent client spoofing of auto_policy actor / policy_sha256 (R2-03)
                body["actor"] = "human"
                body["policy_sha256"] = None
                decision = ReviewDecision.model_validate(body)
                ds_cfg, _ = _load_dataset_cfg(project_root, config_dir)
                if decision.seq_id not in set(ds_cfg.sequence_split.train_pool):
                    self._send_json(
                        {"error": "Cannot review locked val/golden_test sequence"},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
                append_review_decision(project_root / "logs" / "reviews", decision)
                summary = summarize_review_ledger(
                    project_root / "logs" / "reviews", decision.round_id
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "decision": decision.model_dump(), "summary": summary})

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
    server = ThreadingHTTPServer(
        (host, port), _make_handler(project_root.resolve(), config_dir, port=port)
    )
    print(f"AutoLoop Control Tower running at http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
