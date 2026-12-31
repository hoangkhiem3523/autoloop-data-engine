"""Unit and HTTP tests for Stage 1 Control Tower views and design hygiene."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from autoloop.ui.server import _make_handler, build_dashboard_payload


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _seed_stage1_runs(runs_dir: Path) -> None:
    _write_json(
        runs_dir / "eval_seed10_test.json",
        {
            "overall": {
                "mAP50": 0.6303,
                "per_class": {"cyclist": {"ap50": 0.4887}},
            },
            "slices": {
                "easy": {"mAP50": 0.7587},
                "hard": {"mAP50": 0.3200},
                "occluded": {"mAP50": 0.4279},
                "far": {"mAP50": 0.1951},
                "small": {"mAP50": 0.2153},
            },
        },
    )
    _write_json(
        runs_dir / "eval_r2_al_val.json",
        {"overall": {"mAP50": 0.5257}},
    )
    _write_json(
        runs_dir / "eval_r2_al_test.json",
        {
            "overall": {
                "mAP50": 0.6479,
                "per_class": {"cyclist": {"ap50": 0.5015}},
            },
            "slices": {
                "easy": {"mAP50": 0.7816},
                "hard": {"mAP50": 0.3138},
                "occluded": {"mAP50": 0.4570},
                "far": {"mAP50": 0.2217},
                "small": {"mAP50": 0.2555},
            },
            "regression_gate": {"passed": True, "deltas": {"easy": 0.0229}},
        },
    )
    _write_json(
        runs_dir / "decision_release_r2_al.json",
        {
            "mode": "release",
            "release": {"verdict": "HOLD_FOR_REVIEW", "risk": "medium"},
        },
    )
    _write_json(
        runs_dir / "nuscenes_ood_r2_al.json",
        {
            "overall": {"frames": 404, "gt_count": 2523, "mAP50": 0.2414},
            "by_condition": {
                "day": {"frames": 283, "mAP50": 0.3517},
                "night": {"frames": 81, "mAP50": 0.0040},
                "night_after_rain": {"frames": 40, "mAP50": 0.0203},
            },
            "domain_shift": {
                "night_vs_day": {"macro_delta_mAP50": -0.3476},
                "night_after_rain_vs_day": {"macro_delta_mAP50": -0.3314},
            },
        },
    )
    _write_json(
        runs_dir / "nuscenes_eda_summary.json",
        {
            "totals": {"scenes": 10, "mapped_objects": 14688, "two_wheeler_share_pct": 4.86},
            "scenes_by_condition": {"day": 7, "night": 2, "night_after_rain": 1},
            "class_counts": {"car": 7619, "pedestrian": 5040, "two_wheeler": 714},
        },
    )
    _write_json(
        runs_dir / "offboard_4d_full21.json",
        {
            "window_radius": 2,
            "reports": [
                {
                    "seq_id": "0000",
                    "tracks_processed": 10,
                    "static_tracks": 6,
                    "dynamic_tracks": 4,
                    "smoothing_summary": {
                        "mean_pos_jitter_before_m": 0.0800,
                        "mean_pos_jitter_after_m": 0.0080,
                    },
                    "multisweep_rescue": {
                        "sparse_tracks_lt15pts": 4,
                        "rescued_to_ge15pts": 3,
                        "rescue_rate_pct": 75.0,
                        "mean_density_gain_ratio": 4.0,
                    },
                    "sample_tracks": [{"track_id": 0, "huge": "should_be_stripped"}],
                },
                {
                    "seq_id": "0001",
                    "tracks_processed": 10,
                    "static_tracks": 4,
                    "dynamic_tracks": 6,
                    "smoothing_summary": {
                        "mean_pos_jitter_before_m": 0.1000,
                        "mean_pos_jitter_after_m": 0.0100,
                    },
                    "multisweep_rescue": {
                        "sparse_tracks_lt15pts": 6,
                        "rescued_to_ge15pts": 3,
                        "rescue_rate_pct": 50.0,
                        "mean_density_gain_ratio": 3.0,
                    },
                    "sample_tracks": [{"track_id": 1, "huge": "should_be_stripped"}],
                },
            ],
        },
    )
    _write_json(
        runs_dir / "sea_visaitech_audit.json",
        {
            "repo_id": "visaitech/vehicle-mixed-traffic-detection",
            "label_files": 293,
            "malformed_rows": 0,
            "unified_class_counts": {"car": 391, "pedestrian": 39, "two_wheeler": 859},
            "two_wheeler_share_pct": 57.04,
            "note": "Public ungated mixed-traffic YOLO labels",
        },
    )
    _write_json(
        runs_dir / "onnx_bench.json",
        {
            "variants": [
                {
                    "precision": "FP32 (CPU)",
                    "provider": "CPUExecutionProvider",
                    "golden_test_mAP50": 0.6432,
                    "delta_mAP50_vs_fp32": 0.0,
                    "size_mb": 36.09,
                    "mean_ms": 50.77,
                    "p50_ms": 50.40,
                    "p95_ms": 52.93,
                    "fps": 19.7,
                }
            ]
        },
    )


def test_stage1_summary_empty_dir(tmp_path: Path) -> None:
    payload = build_dashboard_payload(project_root=tmp_path, config_dir=Path("configs"))
    s1 = payload["stage1_summary"]
    assert s1["al_runs"] == []
    assert s1["nuscenes_ood"] == []
    assert s1["nuscenes_eda"] is None
    assert s1["offboard_4d"] is None
    assert s1["sea_audit"] is None


def test_stage1_summary_populated(tmp_path: Path) -> None:
    _seed_stage1_runs(tmp_path / "logs" / "runs")
    payload = build_dashboard_payload(project_root=tmp_path, config_dir=Path("configs"))
    s1 = payload["stage1_summary"]

    assert [r["run_id"] for r in s1["al_runs"]] == ["seed10", "r2_al"]
    r2 = s1["al_runs"][1]
    assert r2["val_mAP50"] == 0.5257
    assert r2["test_mAP50"] == 0.6479
    assert r2["test_cyclist"] == 0.5015
    assert r2["gate_passed"] is True
    assert r2["easy_delta"] == 0.0229
    assert r2["release_verdict"] == "HOLD_FOR_REVIEW"

    assert len(s1["nuscenes_ood"]) == 1
    assert s1["nuscenes_ood"][0]["night_vs_day_delta"] == -0.3476
    assert s1["nuscenes_eda"]["totals"]["mapped_objects"] == 14688

    off = s1["offboard_4d"]
    assert off["sequences_count"] == 2
    assert off["total_tracks"] == 20
    assert off["static_tracks"] == 10
    assert off["dynamic_tracks"] == 10
    assert off["sparse_tracks"] == 10
    assert off["rescued_tracks"] == 6
    assert off["rescue_rate_pct"] == 60.0
    assert off["mean_pos_jitter_before_m"] == 0.09
    assert off["mean_pos_jitter_after_m"] == 0.009
    assert off["mean_density_gain_ratio"] == 3.5
    assert "sample_tracks" not in off
    assert all("sample_tracks" not in row for row in off["sequences"])

    assert s1["sea_audit"]["two_wheeler_share_pct"] == 57.04
    assert payload["onnx_bench"]["variants"][0]["golden_test_mAP50"] == 0.6432


def test_http_endpoints_and_stage1_markup(tmp_path: Path) -> None:
    _seed_stage1_runs(tmp_path / "logs" / "runs")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(tmp_path.resolve(), Path("configs").resolve()))  # noqa: E501
    port = server.server_address[1]
    server.RequestHandlerClass = _make_handler(
        tmp_path.resolve(), Path("configs").resolve(), port=port
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req_html = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        with urllib.request.urlopen(req_html, timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
        assert 'id="view-domain"' in html
        assert "07.1 /" in html
        assert "07.4 /" in html
        assert "09.1 /" in html

        req_state = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/state",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        with urllib.request.urlopen(req_state, timeout=5) as resp:
            assert resp.status == 200
            state = json.loads(resp.read().decode("utf-8"))
        assert "stage1_summary" in state
        assert state["stage1_summary"]["offboard_4d"]["sequences_count"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dashboard_html_design_hygiene() -> None:
    html = Path("src/autoloop/ui/dashboard.html").read_text(encoding="utf-8")
    # Broken legacy CSS classes must remain removed
    assert "telemetry-strip" not in html
    assert "section-bar" not in html
    assert 'class="sheet"' not in html
    # DESIGN.md anti-slop ban list tokens
    assert "backdrop-filter" not in html.lower()
    assert "#0b1019" not in html.lower()
    # Playbook CLI flag correctness & ONNX FAILED badge
    assert "--stage1-inputs" in html
    assert "--predictions-json" not in html
    assert "--onnx-bench" in html
    assert "--onnx-report" not in html
    assert "--all-sequences" in html
    assert 'v.status === "failed"' in html
    assert ">FAILED<" in html


def test_stage1_1_summary_and_offboard_unweighted_jitter(tmp_path: Path) -> None:
    runs_dir = tmp_path / "logs" / "runs"
    _seed_stage1_runs(runs_dir)
    s11_dir = runs_dir / "stage1_1"
    _write_json(
        s11_dir / "eval_seed10_11l_test.json",
        {
            "overall": {"mAP50": 0.6273, "per_class": {"cyclist": {"ap50": 0.4030}}},
            "slices": {
                "easy": {"mAP50": 0.7401},
                "hard": {"mAP50": 0.3436},
                "occluded": {"mAP50": 0.4512},
                "far": {"mAP50": 0.2382},
                "small": {"mAP50": 0.2691},
            },
        },
    )
    _write_json(
        s11_dir / "seed10_11l_1280_metrics.json",
        {"val": {"mAP50": 0.5076}},
    )
    _write_json(
        s11_dir / "nuscenes_ood_r2_vlm_nr_11l.json",
        {
            "overall": {"frames": 404, "gt_count": 2523, "mAP50": 0.3100},
            "by_condition": {
                "day": {"frames": 283, "mAP50": 0.3800},
                "night": {"frames": 81, "mAP50": 0.1400},
                "night_after_rain": {"frames": 40, "mAP50": 0.1200},
            },
            "domain_shift": {
                "night_vs_day": {"macro_delta_mAP50": -0.2400},
                "night_after_rain_vs_day": {"macro_delta_mAP50": -0.2600},
            },
        },
    )

    payload = build_dashboard_payload(project_root=tmp_path, config_dir=Path("configs"))
    s1 = payload["stage1_summary"]
    assert len(s1["stage1_1_runs"]) == 1
    assert s1["stage1_1_runs"][0]["run_id"] == "seed10_11l"
    assert s1["stage1_1_runs"][0]["val_mAP50"] == 0.5076
    assert s1["stage1_1_runs"][0]["test_mAP50"] == 0.6273
    assert len(s1["stage1_1_ood"]) == 1
    assert s1["stage1_1_ood"][0]["model_id"] == "r2_vlm_nr_11l"
    assert s1["offboard_4d"]["unweighted_pos_jitter_before_m"] == 0.09
    assert s1["offboard_4d"]["unweighted_pos_jitter_after_m"] == 0.009


def test_cli_offboard_4d_help_shows_all_sequences() -> None:
    from typer.testing import CliRunner

    from autoloop.cli import app

    res = CliRunner().invoke(app, ["offboard-4d", "--help"])
    assert res.exit_code == 0
    assert "--all-sequences" in res.stdout
