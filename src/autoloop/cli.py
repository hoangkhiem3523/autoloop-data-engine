"""Typer CLI entry point for AutoLoop with automatic JSONL logging and RunManifest."""

from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from autoloop import __version__
from autoloop.config import load_project_config
from autoloop.core.geometry import parse_kitti_calib
from autoloop.core.splits import build_split_manifest, save_split_manifest
from autoloop.data.download_kitti import download_kitti_tracking, verify_kitti_tracking_layout
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.logging_utils import RunContext, get_git_status
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags

app = typer.Typer(
    name="autoloop",
    help="AutoLoop: Closed-Loop Multimodal Data Engine (2D+VLM -> 3D LiDAR-Camera).",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"autoloop-data-engine v{__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = False,
) -> None:
    """Global options for AutoLoop CLI."""


@app.command()
def version(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON version metadata.")
    ] = False,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Print package version, git commit state, and config bundle SHA-256."""
    git_sha, git_dirty = get_git_status()
    bundle_sha: str | None = None
    if config_dir.is_dir():
        try:
            _, sha_map = load_project_config(config_dir)
            bundle_sha = sha_map["bundle_sha256"]
        except Exception:
            bundle_sha = None

    payload = {
        "name": "autoloop-data-engine",
        "version": __version__,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_bundle_sha256": bundle_sha,
    }
    if as_json:
        typer.echo(json.dumps(payload))
        return

    typer.echo(f"autoloop-data-engine v{__version__}")
    typer.echo(f"git_sha: {git_sha} (dirty={git_dirty})")
    typer.echo(f"config_bundle_sha256: {bundle_sha or 'unavailable'}")


def _probe_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "No GPU reported"
    except Exception:
        return "nvidia-smi unavailable"


def _probe_extras() -> dict[str, bool]:
    pkgs = ["torch", "ultralytics", "onnx", "onnxruntime", "fastapi", "uvicorn"]
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


@app.command()
def doctor(
    config_dir: Annotated[Path, typer.Option("--config-dir", help="Config YAML directory.")] = Path(
        "configs"
    ),
) -> None:
    """Validate local environment, configs, SHA-256 fingerprints, GPU, and dataset readiness."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="doctor",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"config_dir": str(config_dir)},
    ) as run:
        free_gb = round(shutil.disk_usage(Path.cwd()).free / (1024**3), 1)
        gpu_info = _probe_gpu()
        extras = _probe_extras()
        dataset_status = verify_kitti_tracking_layout(Path(cfg.dataset.root_dir))

        table = Table(title=f"AutoLoop Doctor v{__version__}")
        table.add_column("Check", style="cyan")
        table.add_column("Value")
        table.add_row("Python", sys.version.split()[0])
        table.add_row("Platform", platform.platform())
        table.add_row("Free Disk (CWD)", f"{free_gb} GB")
        table.add_row("GPU", gpu_info)
        table.add_row("Config Bundle SHA-256", sha_map["bundle_sha256"][:16] + "...")
        table.add_row(
            "Optional Extras",
            ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in extras.items()),
        )
        table.add_row(
            "KITTI Tracking",
            "READY" if dataset_status["ready"] else f"NOT FOUND ({cfg.dataset.root_dir})",
        )
        table.add_row("Run Log", str(run.log_path))
        table.add_row("Run Manifest", str(run.manifest_path))
        console.print(table)

        run.record_metric("free_disk_gb", free_gb)
        run.record_metric("gpu", gpu_info)
        run.record_metric("kitti_ready", dataset_status["ready"])
        run.record_metric("extras", extras)
        run.log_event("doctor_completed", kitti_ready=dataset_status["ready"], free_disk_gb=free_gb)


@app.command()
def split(
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/manifests/split_manifest.json"
    ),
) -> None:
    """Validate strictly disjoint sequence-level split and write split_manifest.json."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="split",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"config_dir": str(config_dir)},
    ) as run:
        manifest = build_split_manifest(cfg.dataset, sha_map["dataset"])
        saved = save_split_manifest(manifest, output_path)
        run.record_output("split_manifest", str(saved))
        run.record_metric("counts", manifest["counts"])
        run.record_metric("split_sha256", manifest["split_sha256"])
        run.log_event(
            "split_validated",
            counts=manifest["counts"],
            split_sha256=manifest["split_sha256"],
        )

        console.print(
            f"[green]Split OK[/green] — counts={manifest['counts']} "
            f"sha256={manifest['split_sha256'][:16]}... -> {saved}"
        )


def _run_qc_on_root(
    root_dir: Path,
    sequences: list[str],
    cfg,
) -> tuple[list, dict[str, int], Counter[str]]:
    all_flags = []
    slice_counts: Counter[str] = Counter()
    ignored_total: Counter[str] = Counter()
    ignore_set = set(cfg.dataset.ignore_classes)

    for seq_id in sequences:
        calib_path = root_dir / "training" / "calib" / f"{seq_id}.txt"
        label_path = root_dir / "training" / "label_02" / f"{seq_id}.txt"
        velo_dir = root_dir / "training" / "velodyne" / seq_id
        calib = parse_kitti_calib(calib_path)
        frames, ignored = parse_kitti_tracking_labels(label_path, cfg.dataset.class_map, ignore_set)
        ignored_total.update(ignored)

        for objs in frames.values():
            for obj in objs:
                tag = tag_object_slices(obj, cfg.dataset.slices)
                slice_counts[tag.difficulty] += 1
                if tag.is_far:
                    slice_counts["far_>=35m"] += 1
                if tag.is_occluded:
                    slice_counts["occluded"] += 1

        flags = run_sequence_qc(
            seq_id=seq_id,
            frames_objects=frames,
            calib=calib,
            velodyne_loader=lambda fid, vd=velo_dir: load_velodyne_bin(vd / f"{fid:06d}.bin"),
            dataset_cfg=cfg.dataset,
        )
        all_flags.extend(flags)

    return all_flags, dict(sorted(slice_counts.items())), ignored_total


@app.command("demo-synthetic")
def demo_synthetic(
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/synthetic/kitti_demo"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
    num_frames: Annotated[int, typer.Option("--num-frames", min=3, max=50)] = 6,
) -> None:
    """Generate a synthetic KITTI Tracking fixture and run geometry + slices + Auto-QC."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="demo-synthetic",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"output_dir": str(output_dir), "num_frames": num_frames},
    ) as run:
        root_dir = create_synthetic_kitti_tracking(
            output_dir, sequences=["0000"], num_frames=num_frames, seed=cfg.active_learning.seed
        )
        flags, slice_counts, ignored = _run_qc_on_root(root_dir, ["0000"], cfg)
        summary = summarize_qc_flags(flags)

        report_path = output_dir / "qc_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "slices": slice_counts,
                    "ignored_classes": dict(ignored),
                    "flags": [f.__dict__ for f in flags],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        table = Table(title="Synthetic KITTI Tracking — Auto-QC Summary")
        table.add_column("Rule ID", style="cyan")
        table.add_column("Count", justify="right")
        for rule_id, count in summary["by_rule"].items():
            table.add_row(rule_id, str(count))
        console.print(table)
        console.print(f"Slices: {slice_counts} | Ignored classes: {dict(ignored)}")
        console.print(
            f"Report: {report_path} | Log: {run.log_path} | Manifest: {run.manifest_path}"
        )

        run.record_output("qc_report", str(report_path))
        run.record_metric("qc_summary", summary)
        run.record_metric("slice_counts", slice_counts)
        run.record_metric("ignored_classes", dict(ignored))
        run.log_event(
            "demo_synthetic_completed", total_flags=len(flags), by_rule=summary["by_rule"]
        )


@app.command()
def qc(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    sequences: Annotated[
        str | None, typer.Option("--sequences", help="Comma-separated seq IDs, e.g. 0000,0001")
    ] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/qc_flags.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run Auto-QC rules across KITTI Tracking sequences and export flags JSON."""
    cfg, sha_map = load_project_config(config_dir)
    if sequences:
        seq_list = [s.strip() for s in sequences.split(",") if s.strip()]
    else:
        label_dir = root_dir / "training" / "label_02"
        if not label_dir.is_dir():
            raise typer.BadParameter(f"Label directory not found: {label_dir}")
        seq_list = sorted(p.stem for p in label_dir.glob("*.txt"))

    with RunContext(
        command="qc",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "sequences": seq_list},
    ) as run:
        flags, slice_counts, ignored = _run_qc_on_root(root_dir, seq_list, cfg)
        summary = summarize_qc_flags(flags)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "root_dir": str(root_dir),
                    "sequences": seq_list,
                    "summary": summary,
                    "slices": slice_counts,
                    "ignored_classes": dict(ignored),
                    "flags": [f.__dict__ for f in flags],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        run.record_output("qc_flags", str(output_path))
        run.record_metric("qc_summary", summary)
        run.record_metric("total_flags", len(flags))
        run.log_event("qc_completed", total_flags=len(flags), sequences=len(seq_list))
        console.print(f"[green]QC done[/green]: {len(flags)} flags -> {output_path}")


@app.command("download-kitti")
def download_kitti(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    components: Annotated[
        str, typer.Option("--components", help="Comma-separated components to download.")
    ] = "calib,label_2,oxts,image_2,velodyne",
    extract: Annotated[
        bool, typer.Option("--extract", help="Extract ZIP archives after download.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--execute", help="Plan only by default.")
    ] = True,
    probe_remote: Annotated[
        bool, typer.Option("--probe-remote", help="Send HEAD to read sizes.")
    ] = False,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Plan or download official KITTI Tracking dataset archives with resume support."""
    cfg, sha_map = load_project_config(config_dir)
    comp_list = [c.strip() for c in components.split(",") if c.strip()]
    with RunContext(
        command="download-kitti",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "components": comp_list, "dry_run": dry_run},
    ) as run:
        entries = download_kitti_tracking(
            root_dir=root_dir,
            components=comp_list,
            extract=extract,
            dry_run=dry_run,
            probe_remote=probe_remote,
        )
        table = Table(title=f"KITTI Tracking Download ({'DRY RUN' if dry_run else 'EXECUTE'})")
        table.add_column("Component", style="cyan")
        table.add_column("Est. Size")
        table.add_column("Status")
        table.add_column("URL")
        for e in entries:
            table.add_row(e["component"], e["estimated_size"], e["status"], e["url"])
        console.print(table)
        run.record_metric("components", comp_list)
        run.record_metric("dry_run", dry_run)
        run.log_event("download_kitti_completed", dry_run=dry_run, count=len(entries))


if __name__ == "__main__":
    app()
