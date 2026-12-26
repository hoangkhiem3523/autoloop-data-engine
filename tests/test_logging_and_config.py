"""Unit tests for config SHA-256 fingerprinting, RunContext JSONL/Manifest, and CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from autoloop.cli import app
from autoloop.config import load_project_config
from autoloop.logging_utils import RunContext, RunManifest


def test_config_sha256_deterministic_and_sensitive_to_mutation(tmp_path: Path) -> None:
    cfg1, sha1 = load_project_config(Path("configs"))
    cfg2, sha2 = load_project_config(Path("configs"))
    assert cfg1 == cfg2
    assert sha1 == sha2
    assert len(sha1["bundle_sha256"]) == 64

    # Copy configs and mutate one threshold -> bundle SHA must change
    mut_dir = tmp_path / "configs"
    shutil.copytree("configs", mut_dir)
    logging_yaml = mut_dir / "logging.yaml"
    logging_yaml.write_text(
        logging_yaml.read_text(encoding="utf-8").replace('level: "INFO"', 'level: "DEBUG"'),
        encoding="utf-8",
    )
    _, sha_mut = load_project_config(mut_dir)
    assert sha_mut["logging"] != sha1["logging"]
    assert sha_mut["bundle_sha256"] != sha1["bundle_sha256"]


def test_run_context_writes_valid_jsonl_and_manifest(tmp_path: Path) -> None:
    log_dir = tmp_path / "runs"
    manifest_dir = tmp_path / "manifests"
    with RunContext(
        command="unit_test",
        config_sha256={"bundle_sha256": "abc123"},
        log_dir=log_dir,
        manifest_dir=manifest_dir,
        console_rich=False,
        jsonl_enabled=True,
        inputs={"sample": 1},
    ) as run:
        run.log_event("custom_step", count=42)
        run.record_metric("accuracy", 0.91)
        run.record_output("artifact", "out.json")
        run_log = run.log_path
        run_manifest = run.manifest_path

    assert run_log is not None and run_log.is_file()
    lines = [json.loads(line) for line in run_log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert [entry["extra"]["event"] for entry in lines] == [
        "run_started",
        "custom_step",
        "run_finished",
    ]
    assert lines[1]["extra"]["count"] == 42

    manifest = RunManifest.model_validate_json(run_manifest.read_text(encoding="utf-8"))
    assert manifest.status == "success"
    assert manifest.metrics["accuracy"] == 0.91
    assert manifest.outputs["artifact"] == "out.json"
    assert manifest.config_sha256["bundle_sha256"] == "abc123"


def _copy_configs_with_tmp_logs(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "configs"
    shutil.copytree("configs", cfg_dir)
    log_cfg = cfg_dir / "logging.yaml"
    log_dir = (tmp_path / "logs" / "runs").as_posix()
    man_dir = (tmp_path / "logs" / "manifests").as_posix()
    log_cfg.write_text(
        f'level: "INFO"\nlog_dir: "{log_dir}"\nmanifest_dir: "{man_dir}"\n'
        "console_rich: false\njsonl_enabled: true\n",
        encoding="utf-8",
    )
    return cfg_dir


def test_cli_smoke_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    cfg_dir = _copy_configs_with_tmp_logs(tmp_path)

    res_doctor = runner.invoke(app, ["doctor", "--config-dir", str(cfg_dir)])
    assert res_doctor.exit_code == 0, res_doctor.output
    assert "AutoLoop Doctor" in res_doctor.output

    split_out = tmp_path / "split_manifest.json"
    res_split = runner.invoke(
        app, ["split", "--config-dir", str(cfg_dir), "--output", str(split_out)]
    )
    assert res_split.exit_code == 0, res_split.output
    assert split_out.is_file()

    demo_dir = tmp_path / "demo_kitti"
    res_demo = runner.invoke(
        app, ["demo-synthetic", "--config-dir", str(cfg_dir), "--output-dir", str(demo_dir)]
    )
    assert res_demo.exit_code == 0, res_demo.output
    assert (demo_dir / "qc_report.json").is_file()

    res_dl = runner.invoke(
        app,
        [
            "download-kitti",
            "--config-dir",
            str(cfg_dir),
            "--dry-run",
            "--components",
            "calib,label_2",
        ],
    )
    assert res_dl.exit_code == 0, res_dl.output
    assert "DRY RUN" in res_dl.output
