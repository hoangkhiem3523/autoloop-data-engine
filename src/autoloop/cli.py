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
from autoloop.core.schemas import Box2D
from autoloop.core.splits import build_split_manifest, save_split_manifest
from autoloop.data.domain_adapt import build_night_rain_dataset
from autoloop.data.download_kitti import download_kitti_tracking, verify_kitti_tracking_layout
from autoloop.data.eda import resolve_sequence_image_size, run_kitti_eda
from autoloop.data.kitti3d_export import export_kitti3d_dataset
from autoloop.data.kitti_tracking import (
    create_synthetic_kitti_tracking,
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.data.nuscenes_adapter import download_nuscenes_mini, run_nuscenes_eda
from autoloop.data.round_builder import build_active_learning_round
from autoloop.data.sea_motorbike import SEA_DATASET_CATALOG, probe_hf_dataset_files
from autoloop.data.yolo_export import export_yolo_dataset
from autoloop.decision.engine import (
    build_decision_agent_state,
    decide_model_release,
    triage_review_queue,
)
from autoloop.decision.ledger import append_decision_record
from autoloop.decision.models import DecisionRecord
from autoloop.eval.eval_3d import evaluate_predictions_3d, load_predictions_3d_json
from autoloop.eval.nuscenes_ood import evaluate_nuscenes_ood
from autoloop.eval.onnx_bench import benchmark_onnx_model
from autoloop.eval.slice_eval import (
    check_regression_gate,
    evaluate_predictions_by_slice,
    load_predictions_json,
)
from autoloop.eval.yolo_infer import run_yolo_inference_on_split
from autoloop.logging_utils import RunContext, get_git_status
from autoloop.mining.acquisition import select_active_learning_batch
from autoloop.mining.critic_3d import (
    build_stage2_mining_queue,
    compute_3d_2d_cross_modal_critic,
)
from autoloop.mining.stage1_filter import (
    compute_frame_lidar_anomaly,
    compute_frame_uncertainty,
    run_stage1_gate,
)
from autoloop.mining.vlm_critic import compute_cross_modal_disagreement
from autoloop.models.base import CriticFeedback, Detection2D
from autoloop.offboard.track4d import run_offboard_4d_sequence
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags
from autoloop.ui.server import serve_dashboard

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
        kitti_label = (
            "FULL READY"
            if dataset_status["ready"]
            else (
                "METADATA READY (calib+label_2+oxts)"
                if dataset_status.get("metadata_ready")
                else f"NOT FOUND ({cfg.dataset.root_dir})"
            )
        )
        table.add_row("KITTI Tracking", kitti_label)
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
    backend: Annotated[
        str, typer.Option("--backend", help="Downloader backend: python | abdm")
    ] = "python",
    connections: Annotated[
        int, typer.Option("--connections", min=1, max=32, help="Parallel Range threads (python).")
    ] = 8,
    abdm_cli: Annotated[
        Path | None, typer.Option("--abdm-cli", help="Path to ABDownloadManagerCli.exe.")
    ] = None,
    extract: Annotated[
        bool, typer.Option("--extract", help="Extract ZIP archives after download.")
    ] = False,
    extract_only: Annotated[
        bool, typer.Option("--extract-only", help="Extract existing archives without downloading.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--execute", help="Plan only by default.")
    ] = True,
    probe_remote: Annotated[
        bool, typer.Option("--probe-remote", help="Send HEAD to read sizes.")
    ] = False,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Plan, download (parallel HTTP Range or ABDM), or extract KITTI Tracking archives."""
    if backend not in ("python", "abdm"):
        raise typer.BadParameter("backend must be 'python' or 'abdm'")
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
        inputs={
            "root_dir": str(root_dir),
            "components": comp_list,
            "backend": backend,
            "connections": connections,
            "extract_only": extract_only,
            "dry_run": dry_run,
        },
    ) as run:
        entries = download_kitti_tracking(
            root_dir=root_dir,
            components=comp_list,
            extract=extract,
            dry_run=dry_run,
            probe_remote=probe_remote,
            backend=backend,  # type: ignore[arg-type]
            connections=connections,
            abdm_cli=abdm_cli,
            extract_only=extract_only,
        )
        mode_label = (
            "EXTRACT ONLY" if extract_only else ("DRY RUN" if dry_run else f"EXECUTE ({backend})")
        )
        table = Table(title=f"KITTI Tracking Download ({mode_label})")
        table.add_column("Component", style="cyan")
        table.add_column("Est. Size")
        table.add_column("Status")
        table.add_column("URL")
        for e in entries:
            table.add_row(e["component"], e["estimated_size"], e["status"], e["url"])
        console.print(table)
        run.record_metric("components", comp_list)
        run.record_metric("backend", backend)
        run.record_metric("connections", connections)
        run.record_metric("dry_run", dry_run)
        run.record_metric("extract_only", extract_only)
        run.log_event(
            "download_kitti_completed",
            dry_run=dry_run,
            backend=backend,
            count=len(entries),
        )


@app.command("eda")
def eda(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eda_summary.json"),
    no_qc: Annotated[bool, typer.Option("--no-qc", help="Skip Auto-QC pass during EDA.")] = False,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run real KITTI Tracking EDA, split balance diagnostics, and optional Auto-QC."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="eda",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "run_qc": not no_qc},
    ) as run:
        report = run_kitti_eda(root_dir=root_dir, dataset_cfg=cfg.dataset, run_qc=not no_qc)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        table = Table(title=f"KITTI Tracking EDA — {report['qc_mode']}")
        table.add_column("Split", style="cyan")
        table.add_column("Seqs", justify="right")
        table.add_column("Frames", justify="right")
        table.add_column("Share", justify="right")
        table.add_column("Objects", justify="right")
        table.add_column("Car", justify="right")
        table.add_column("Ped", justify="right")
        table.add_column("Cyc", justify="right")
        table.add_column("QC Flags", justify="right")
        for split_name, info in report["by_split"].items():
            cc = info["class_counts"]
            table.add_row(
                split_name,
                str(info["sequences"]),
                str(info["total_frames"]),
                f"{info['frame_share_pct']}%",
                str(info["total_objects"]),
                str(cc.get("car", 0)),
                str(cc.get("pedestrian", 0)),
                str(cc.get("cyclist", 0)),
                str(info["qc_flag_count"]),
            )
        console.print(table)
        console.print(
            f"Totals: {report['totals']} | Warnings: {len(report['balance_warnings'])} "
            f"-> {output_path}"
        )
        for warning in report["balance_warnings"]:
            console.print(f"[yellow]WARNING:[/yellow] {warning}")

        run.record_output("eda_summary", str(output_path))
        run.record_metric("totals", report["totals"])
        run.record_metric("qc_mode", report["qc_mode"])
        run.record_metric("balance_warnings", report["balance_warnings"])
        run.log_event(
            "eda_completed",
            sequences=report["totals"]["sequences"],
            total_frames=report["totals"]["total_frames"],
            total_objects=report["totals"]["total_objects"],
            qc_flags=report["totals"]["qc_flags"],
        )


@app.command("export-yolo")
def export_yolo(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/processed/yolo_seed10"),
    pool_fraction: Annotated[float, typer.Option("--pool-fraction")] = 0.10,
    strategy: Annotated[
        str, typer.Option("--strategy", help="seed_diverse | random")
    ] = "seed_diverse",
    labels_only: Annotated[
        bool,
        typer.Option(
            "--labels-only/--with-images", help="Export labels/data.yaml only by default."
        ),
    ] = True,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Export deterministic Ultralytics YOLO dataset with locked sequence-level splits."""
    if strategy not in ("seed_diverse", "random"):
        raise typer.BadParameter("strategy must be 'seed_diverse' or 'random'")
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="export-yolo",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={
            "root_dir": str(root_dir),
            "output_dir": str(output_dir),
            "pool_fraction": pool_fraction,
            "strategy": strategy,
            "labels_only": labels_only,
        },
    ) as run:
        manifest = export_yolo_dataset(
            root_dir=root_dir,
            output_dir=output_dir,
            dataset_cfg=cfg.dataset,
            al_cfg=cfg.active_learning,
            pool_fraction=pool_fraction,
            strategy=strategy,  # type: ignore[arg-type]
            labels_only=labels_only,
        )
        run.record_output("data_yaml", manifest["data_yaml"])
        run.record_metric("selection_sha256", manifest["selection_sha256"])
        run.record_metric("splits", manifest["splits"])
        run.log_event(
            "yolo_export_completed",
            selection_sha256=manifest["selection_sha256"],
            train_frames=manifest["splits"]["train"]["frames"],
            val_frames=manifest["splits"]["val"]["frames"],
            test_frames=manifest["splits"]["golden_test"]["frames"],
        )
        console.print(
            f"[green]YOLO export OK[/green] — sha256={manifest['selection_sha256'][:16]}... "
            f"-> {manifest['data_yaml']}"
        )


def _load_vlm_feedback_jsonl(vlm_jsonl: Path) -> dict[tuple[str, int], CriticFeedback]:
    feedback: dict[tuple[str, int], CriticFeedback] = {}
    if not vlm_jsonl.is_file():
        return feedback
    for line in vlm_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        seq_id = str(row["seq_id"])
        frame_id = int(row["frame_id"])
        vlm_boxes = [
            Detection2D(
                canonical_class=str(b["canonical_class"]),
                score=float(b.get("score", 0.8)),
                box2d=Box2D(
                    x1=float(b["box2d"][0]),
                    y1=float(b["box2d"][1]),
                    x2=float(b["box2d"][2]),
                    y2=float(b["box2d"][3]),
                ),
            )
            for b in row.get("vlm_boxes", [])
        ]
        feedback[(seq_id, frame_id)] = CriticFeedback(
            frame_id=frame_id,
            proposed_boxes=vlm_boxes,
            disagreement_score=float(row["disagreement_score"]),
            rationale=str(row.get("rationale", "")),
            raw_response=dict(row.get("stats", {})),
        )
    return feedback


@app.command("mine-demo")
def mine_demo(
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/synthetic/mining_demo"),
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/mining_queue.json"),
    target_k: Annotated[int, typer.Option("--target-k", min=1, max=20)] = 4,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run an offline end-to-end 2-stage mining + simulated VLM critic smoke demo."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="mine-demo",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"output_dir": str(output_dir), "target_k": target_k},
    ) as run:
        root_dir = create_synthetic_kitti_tracking(
            output_dir,
            sequences=["0000", "0001"],
            num_frames=12,
            seed=cfg.active_learning.seed,
            inject_defects=False,
        )
        ignore_set = set(cfg.dataset.ignore_classes)
        frame_records: list[dict] = []
        dets_by_key: dict[tuple[str, int], list[Detection2D]] = {}
        gt_by_key: dict[tuple[str, int], list[Detection2D]] = {}

        for seq_id in ("0000", "0001"):
            calib = parse_kitti_calib(root_dir / "training" / "calib" / f"{seq_id}.txt")
            frames, _ = parse_kitti_tracking_labels(
                root_dir / "training" / "label_02" / f"{seq_id}.txt",
                cfg.dataset.class_map,
                ignore_set,
            )
            velo_dir = root_dir / "training" / "velodyne" / seq_id
            for fid in sorted(frames.keys()):
                pts_velo = load_velodyne_bin(velo_dir / f"{fid:06d}.bin")
                gt_dets = [
                    Detection2D(canonical_class=o.canonical_class, score=0.98, box2d=o.box2d)
                    for o in frames[fid]
                ]
                # Simulate realistic student v0 failure modes on select frames
                if seq_id == "0000" and fid == 3:
                    # Missed car + uncertain remaining predictions
                    student_dets = [
                        Detection2D(
                            canonical_class=d.canonical_class,
                            score=0.48,
                            box2d=d.box2d,
                            class_probs={"car": 0.5, "pedestrian": 0.3, "cyclist": 0.2},
                        )
                        for d in gt_dets[1:]
                    ]
                elif seq_id == "0000" and fid == 9:
                    # Ghost FP box with zero LiDAR points
                    ghost = Detection2D(
                        canonical_class="car",
                        score=0.51,
                        box2d=Box2D(x1=120.0, y1=100.0, x2=185.0, y2=150.0),
                    )
                    student_dets = [*gt_dets, ghost]
                elif seq_id == "0001" and fid == 5:
                    # Confused class/confidence on pedestrian
                    student_dets = [
                        Detection2D(
                            canonical_class="car" if d.canonical_class == "pedestrian" else d.canonical_class,  # noqa: E501
                            score=0.46,
                            box2d=d.box2d,
                            class_probs={"car": 0.45, "pedestrian": 0.45, "cyclist": 0.10},
                        )
                        for d in gt_dets
                    ]
                elif seq_id == "0001" and fid == 6:
                    # Adjacent high-uncertainty frame (tests temporal stride >= 5)
                    student_dets = [
                        Detection2D(canonical_class=d.canonical_class, score=0.50, box2d=d.box2d)
                        for d in gt_dets
                    ]
                else:
                    student_dets = [
                        Detection2D(canonical_class=d.canonical_class, score=0.94, box2d=d.box2d)
                        for d in gt_dets
                    ]

                u_score = compute_frame_uncertainty(student_dets)
                lidar_stats = compute_frame_lidar_anomaly(
                    student_dets, pts_velo, calib, cfg.dataset.geometry, cfg.dataset.image_size
                )
                dets_by_key[(seq_id, fid)] = student_dets
                gt_by_key[(seq_id, fid)] = gt_dets
                frame_records.append(
                    {
                        "seq_id": seq_id,
                        "frame_id": fid,
                        "uncertainty_score": round(u_score, 4),
                        "lidar_anomaly_score": lidar_stats["anomaly_score"],
                        "lidar_details": lidar_stats,
                    }
                )

        stage1_out = run_stage1_gate(frame_records, cfg.active_learning)
        vlm_fb: dict[tuple[str, int], CriticFeedback] = {}
        for rec in stage1_out["records"]:
            if not rec["gated_for_vlm"]:
                continue
            key = (str(rec["seq_id"]), int(rec["frame_id"]))
            vlm_fb[key] = compute_cross_modal_disagreement(
                frame_id=key[1], student_dets=dets_by_key[key], vlm_dets=gt_by_key[key]
            )

        queue = select_active_learning_batch(
            stage1_out,
            vlm_fb,
            cfg.active_learning,
            cfg.dataset,
            target_k=target_k,
            source="synthetic_demo",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")

        table = Table(
            title=f"Mining Queue Demo — VLM Savings: {queue['vlm_savings_pct']}%"
        )
        table.add_column("Seq/Frame", style="cyan")
        table.add_column("Composite", justify="right")
        table.add_column("Uncert.", justify="right")
        table.add_column("LiDAR", justify="right")
        table.add_column("VLM Dis.", justify="right")
        table.add_column("Rationale")
        for item in queue["queue"]:
            table.add_row(
                f"{item['seq_id']}/{item['frame_id']:06d}",
                f"{item['composite_score']:.3f}",
                f"{item['uncertainty_score']:.3f}",
                f"{item['lidar_anomaly_score']:.3f}",
                (
                    f"{item['vlm_disagreement_score']:.3f}"
                    if item["vlm_disagreement_score"] is not None
                    else "—"
                ),
                item["rationale"],
            )
        console.print(table)
        console.print(
            f"Gated {stage1_out['gated_count']}/{stage1_out['total_frames']} frames for VLM "
            f"(saved {queue['vlm_savings_pct']}%) | sha256={queue['selection_sha256'][:16]}... "
            f"-> {output_path}"
        )

        run.record_output("mining_queue", str(output_path))
        run.record_metric("vlm_savings_pct", queue["vlm_savings_pct"])
        run.record_metric("selected_count", queue["selected_count"])
        run.record_metric("selection_sha256", queue["selection_sha256"])
        run.log_event(
            "mine_demo_completed",
            vlm_savings_pct=queue["vlm_savings_pct"],
            selected_count=queue["selected_count"],
        )


@app.command("mine")
def mine(
    stage1_inputs: Annotated[
        Path, typer.Option("--stage1-inputs", help="JSON with student predictions per frame.")
    ],
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    vlm_jsonl: Annotated[Path | None, typer.Option("--vlm-jsonl")] = None,
    target_k: Annotated[int, typer.Option("--target-k", min=1)] = 50,
    round_id: Annotated[str | None, typer.Option("--round-id")] = None,
    prev_manifest: Annotated[Path | None, typer.Option("--prev-manifest")] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/mining_queue.json"),
    gate_out: Annotated[Path, typer.Option("--gate-out")] = Path("logs/runs/stage1_gate.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Score real student predictions, emit stage1_gate.json, and select AL mining batch."""
    cfg, sha_map = load_project_config(config_dir)
    raw_items = json.loads(stage1_inputs.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise typer.BadParameter("stage1_inputs JSON must be a list of frame prediction dicts.")

    allowed_pool = set(cfg.dataset.sequence_split.train_pool)
    for entry in raw_items:
        s_id = str(entry.get("seq_id", "")).strip()
        if s_id not in allowed_pool:
            raise typer.BadParameter(
                f"DATA LEAKAGE BLOCKED in stage1_inputs: sequence '{s_id}' is not in train_pool"
            )

    already_selected: set[tuple[str, int]] = set()
    if prev_manifest is not None:
        if not prev_manifest.is_file():
            raise typer.BadParameter(f"--prev-manifest not found: {prev_manifest}")
        pm_data = json.loads(prev_manifest.read_text(encoding="utf-8"))
        for s_id, fids in (pm_data.get("selected_frames") or {}).get("train", {}).items():
            for f in fids:
                already_selected.add((str(s_id), int(f)))

    with RunContext(
        command="mine",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"stage1_inputs": str(stage1_inputs), "target_k": target_k},
    ) as run:
        calib_cache: dict[str, object] = {}
        imgsz_cache: dict[str, tuple[int, int]] = {}
        frame_records: list[dict] = []
        for entry in raw_items:
            seq_id = str(entry["seq_id"]).strip()
            fid = int(entry["frame_id"])
            dets = [
                Detection2D(
                    canonical_class=str(d["canonical_class"]),
                    score=float(d.get("score", 0.5)),
                    box2d=Box2D(
                        x1=float(d["box2d"][0]),
                        y1=float(d["box2d"][1]),
                        x2=float(d["box2d"][2]),
                        y2=float(d["box2d"][3]),
                    ),
                    class_probs=dict(d.get("class_probs", {})),
                )
                for d in entry.get("student_dets", [])
            ]
            if seq_id not in calib_cache:
                cpath = root_dir / "training" / "calib" / f"{seq_id}.txt"
                calib_cache[seq_id] = parse_kitti_calib(cpath) if cpath.is_file() else None
                imgsz_cache[seq_id] = resolve_sequence_image_size(
                    root_dir, seq_id, cfg.dataset.image_size
                )
            bin_path = root_dir / "training" / "velodyne" / seq_id / f"{fid:06d}.bin"
            pts = load_velodyne_bin(bin_path) if bin_path.is_file() else None
            u_score = compute_frame_uncertainty(dets)
            lidar_stats = compute_frame_lidar_anomaly(
                dets,
                pts,
                calib_cache[seq_id],  # type: ignore[arg-type]
                cfg.dataset.geometry,
                imgsz_cache[seq_id],
            )
            frame_records.append(
                {
                    "seq_id": seq_id,
                    "frame_id": fid,
                    "img_w": imgsz_cache[seq_id][0],
                    "img_h": imgsz_cache[seq_id][1],
                    "uncertainty_score": round(u_score, 4),
                    "lidar_anomaly_score": lidar_stats["anomaly_score"],
                    "lidar_details": lidar_stats,
                    "student_dets": entry.get("student_dets", []),
                }
            )

        stage1_out = run_stage1_gate(frame_records, cfg.active_learning)
        gate_out.parent.mkdir(parents=True, exist_ok=True)
        gate_out.write_text(json.dumps(stage1_out, indent=2), encoding="utf-8")

        vlm_fb = _load_vlm_feedback_jsonl(vlm_jsonl) if vlm_jsonl else {}
        queue = select_active_learning_batch(
            stage1_out,
            vlm_fb,
            cfg.active_learning,
            cfg.dataset,
            target_k=target_k,
            already_selected=already_selected or None,
            source="real",
            round_id=round_id,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")

        run.record_output("stage1_gate", str(gate_out))
        run.record_output("mining_queue", str(output_path))
        run.record_metric("vlm_savings_pct", queue["vlm_savings_pct"])
        run.record_metric("selected_count", queue["selected_count"])
        run.log_event("mine_completed", selected=queue["selected_count"])
        console.print(
            f"[green]Mining OK[/green] — gated={stage1_out['gated_count']}/"
            f"{stage1_out['total_frames']} (saved {queue['vlm_savings_pct']}% VLM) -> {output_path}"
        )


@app.command("build-round")
def build_round(
    prev_manifest: Annotated[Path, typer.Option("--prev-manifest")] = Path(
        "data/processed/yolo_seed10/export_manifest.json"
    ),
    round_id: Annotated[str, typer.Option("--round-id")] = "round_r2_al",
    target_pool_fraction: Annotated[float, typer.Option("--target-fraction")] = 0.20,
    strategy: Annotated[str, typer.Option("--strategy", help="al | random")] = "al",
    mining_queue: Annotated[Path, typer.Option("--mining-queue")] = Path(
        "logs/runs/mining_queue.json"
    ),
    reviews_dir: Annotated[Path, typer.Option("--reviews-dir")] = Path("logs/reviews"),
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/processed/yolo_r2_al"),
    labels_only: Annotated[
        bool,
        typer.Option("--labels-only/--with-images", help="Export labels/data.yaml only."),
    ] = True,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Build next Active Learning or Random round with replay mix and review overrides."""
    if strategy not in ("al", "random"):
        raise typer.BadParameter("strategy must be 'al' or 'random'")
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="build-round",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={
            "round_id": round_id,
            "strategy": strategy,
            "target_pool_fraction": target_pool_fraction,
            "prev_manifest": str(prev_manifest),
        },
    ) as run:
        manifest = build_active_learning_round(
            root_dir=root_dir,
            prev_manifest_path=prev_manifest,
            output_dir=output_dir,
            dataset_cfg=cfg.dataset,
            al_cfg=cfg.active_learning,
            round_id=round_id,
            target_pool_fraction=target_pool_fraction,
            strategy=strategy,  # type: ignore[arg-type]
            mining_queue_path=mining_queue if strategy == "al" else None,
            reviews_dir=reviews_dir,
            labels_only=labels_only,
        )
        run.record_output("data_yaml", manifest["data_yaml"])
        run.record_metric("selection_sha256", manifest["selection_sha256"])
        run.record_metric("total_train_frames", manifest["total_train_frames"])
        run.record_metric("newly_added_frames", manifest["newly_added_frames"])
        run.log_event(
            "build_round_completed",
            round_id=round_id,
            strategy=strategy,
            total_train_frames=manifest["total_train_frames"],
        )
        console.print(
            f"[green]Round OK[/green] {round_id} ({strategy}) — "
            f"total={manifest['total_train_frames']} (+{manifest['newly_added_frames']}, "
            f"rejected={manifest['rejected_count']}) -> {manifest['data_yaml']}"
        )


@app.command("evaluate")
def evaluate(
    predictions: Annotated[Path, typer.Option("--predictions", help="Predictions JSON file.")],
    split: Annotated[str, typer.Option("--split", help="val | golden_test")] = "golden_test",
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    baseline_report: Annotated[Path | None, typer.Option("--baseline-report")] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eval_report.json"),
    iou_threshold: Annotated[float, typer.Option("--iou-threshold")] = 0.5,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run slice-based AP50 evaluation and optional regression gate check."""
    if split not in ("val", "golden_test"):
        raise typer.BadParameter("split must be 'val' or 'golden_test'")
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="evaluate",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"predictions": str(predictions), "split": split},
    ) as run:
        preds = load_predictions_json(predictions)
        report = evaluate_predictions_by_slice(
            root_dir=root_dir,
            predictions=preds,
            dataset_cfg=cfg.dataset,
            split=split,  # type: ignore[arg-type]
            iou_threshold=iou_threshold,
            dataset_config_sha256=sha_map["dataset"],
        )
        gate: dict | None = None
        if baseline_report is not None and baseline_report.is_file():
            base_data = json.loads(baseline_report.read_text(encoding="utf-8"))
            gate = check_regression_gate(
                base_data,
                report,
                max_easy_map_drop=cfg.active_learning.regression_gate.max_easy_map_drop,
            )
            report["regression_gate"] = gate

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        table = Table(title=f"Slice Evaluation ({split}, IoU={iou_threshold})")
        table.add_column("Slice", style="cyan")
        table.add_column("GT Count", justify="right")
        table.add_column("mAP50", justify="right")
        table.add_column("Recall", justify="right")
        table.add_row(
            "overall",
            str(report["overall"]["gt_count"]),
            f"{report['overall']['mAP50']:.4f}",
            f"{report['overall']['recall']:.4f}",
        )
        for sname, sdata in report["slices"].items():
            table.add_row(
                sname,
                str(sdata["gt_count"]),
                f"{sdata['mAP50']:.4f}",
                f"{sdata['recall']:.4f}",
            )
        console.print(table)
        if gate is not None:
            color = "green" if gate["passed"] else "red"
            console.print(f"[{color}]{gate['reason']}[/{color}]")

        run.record_output("eval_report", str(output_path))
        run.record_metric("overall_mAP50", report["overall"]["mAP50"])
        if gate is not None:
            run.record_metric("gate_passed", gate["passed"])
        run.log_event("evaluate_completed", overall_mAP50=report["overall"]["mAP50"])


@app.command("benchmark-onnx")
def benchmark_onnx(
    model: Annotated[Path, typer.Option("--model", help="Path to exported .onnx file.")],
    imgsz: Annotated[int, typer.Option("--imgsz")] = 640,
    warmup: Annotated[int, typer.Option("--warmup")] = 5,
    runs: Annotated[int, typer.Option("--runs")] = 30,
    provider: Annotated[str, typer.Option("--provider", help="auto | cuda | cpu")] = "auto",
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/onnx_bench.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Benchmark ONNX detector latency (mean/p50/p95 ms) and throughput (FPS)."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="benchmark-onnx",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"model": str(model), "imgsz": imgsz, "provider": provider},
    ) as run:
        result = benchmark_onnx_model(
            model_path=model, imgsz=imgsz, warmup=warmup, runs=runs, provider=provider
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        run.record_output("onnx_bench", str(output_path))
        run.record_metric("fps", result["fps"])
        run.record_metric("p95_ms", result["p95_ms"])
        run.log_event("onnx_bench_completed", fps=result["fps"], p95_ms=result["p95_ms"])
        console.print(
            f"[green]ONNX Bench OK[/green] ({result['provider']}) — "
            f"mean={result['mean_ms']}ms p95={result['p95_ms']}ms fps={result['fps']} -> "
            f"{output_path}"
        )


@app.command("download-nuscenes")
def download_nuscenes(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/nuscenes_mini"),
    connections: Annotated[int, typer.Option("--connections", min=1, max=16)] = 8,
    extract: Annotated[bool, typer.Option("--extract/--no-extract")] = True,
    dry_run: Annotated[bool, typer.Option("--dry-run/--execute")] = True,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Download and safely extract official nuScenes v1.0-mini (~3.88 GB, no login)."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="download-nuscenes",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "connections": connections, "dry_run": dry_run},
    ) as run:
        result = download_nuscenes_mini(
            root_dir=root_dir, connections=connections, extract=extract, dry_run=dry_run
        )
        run.record_metric("status", result["status"])
        run.record_output("archive_path", result["archive_path"])
        run.log_event("download_nuscenes_completed", status=result["status"])
        console.print(f"[green]nuScenes mini[/green]: {result}")


@app.command("eda-nuscenes")
def eda_nuscenes(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/nuscenes_mini"),
    version: Annotated[str, typer.Option("--version")] = "v1.0-mini",
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/nuscenes_eda_summary.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run zero-devkit EDA on nuScenes OOD lighting/weather slices and two-wheeler share."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="eda-nuscenes",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "version": version},
    ) as run:
        report = run_nuscenes_eda(root_dir=root_dir, version=version)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        run.record_output("nuscenes_eda_summary", str(output_path))
        run.record_metric("totals", report["totals"])
        run.record_metric("scenes_by_condition", report["scenes_by_condition"])
        run.log_event("eda_nuscenes_completed", totals=report["totals"])
        console.print(
            f"[green]nuScenes EDA OK[/green] — {report['totals']} | "
            f"conditions={report['scenes_by_condition']} -> {output_path}"
        )


@app.command("offboard-4d")
def offboard_4d(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    sequences: Annotated[str, typer.Option("--sequences")] = "0000,0001,0013",
    all_sequences: Annotated[
        bool,
        typer.Option(
            "--all-sequences",
            help="Process all 21 KITTI Tracking sequences from configs/dataset.yaml.",
        ),
    ] = False,
    window_radius: Annotated[int, typer.Option("--window-radius", min=1, max=5)] = 2,
    max_tracks: Annotated[int | None, typer.Option("--max-tracks")] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/offboard_4d_summary.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run 4D Offboard RTS smoothing, static/dynamic split, and Track-Local Multi-Sweep audit."""
    cfg, sha_map = load_project_config(config_dir)
    if all_sequences:
        seq_list = sorted(
            cfg.dataset.sequence_split.train_pool
            + cfg.dataset.sequence_split.val
            + cfg.dataset.sequence_split.golden_test
        )
    else:
        seq_list = [s.strip() for s in sequences.split(",") if s.strip()]
    with RunContext(
        command="offboard-4d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"root_dir": str(root_dir), "sequences": seq_list, "window_radius": window_radius},
    ) as run:
        seq_reports = [
            run_offboard_4d_sequence(
                root_dir=root_dir,
                seq_id=s,
                dataset_cfg=cfg.dataset,
                window_radius=window_radius,
                max_tracks=max_tracks,
            )
            for s in seq_list
        ]
        payload = {"sequences": seq_list, "window_radius": window_radius, "reports": seq_reports}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        table = Table(title=f"4D Offboard Auto-Labeling (±{window_radius} sweeps)")
        table.add_column("Seq", style="cyan")
        table.add_column("Tracks (S/D)", justify="right")
        table.add_column("Pos Jitter (before→after)", justify="right")
        table.add_column("Sparse Rescue", justify="right")
        table.add_column("Density Gain", justify="right")
        for r in seq_reports:
            sm = r["smoothing_summary"]
            ms = r["multisweep_rescue"]
            table.add_row(
                r["seq_id"],
                f"{r['tracks_processed']} ({r['static_tracks']}/{r['dynamic_tracks']})",
                f"{sm['mean_pos_jitter_before_m']:.3f} → {sm['mean_pos_jitter_after_m']:.3f} m",
                f"{ms['rescued_to_ge15pts']}/{ms['sparse_tracks_lt15pts']} "
                f"({ms['rescue_rate_pct']}%)",
                f"{ms['mean_density_gain_ratio']:.2f}×",
            )
        console.print(table)
        run.record_output("offboard_4d_summary", str(output_path))
        run.log_event("offboard_4d_completed", sequences=len(seq_reports))


@app.command("sea-catalog")
def sea_catalog(
    probe_hf: Annotated[bool, typer.Option("--probe-hf")] = False,
) -> None:
    """Display SEA / dense-motorbike dataset catalog and optionally probe HuggingFace API."""
    table = Table(title="SEA Dense-Motorbike Dataset Catalog")
    table.add_column("Dataset ID", style="cyan")
    table.add_column("Source")
    table.add_column("Domain")
    for item in SEA_DATASET_CATALOG:
        table.add_row(item["id"], item["source"], item["domain"])
    console.print(table)
    if probe_hf:
        info = probe_hf_dataset_files("thirdeyelabs/indian-road-dataset")
        console.print(f"HuggingFace probe: {info}")


@app.command("decide")
def decide(
    mode: Annotated[
        str, typer.Option("--mode", help="all | next-action | triage | release")
    ] = "all",
    round_id: Annotated[str, typer.Option("--round-id")] = "round_current",
    apply: Annotated[
        bool,
        typer.Option(
            "--apply/--dry-run",
            help="Write bounded auto_approve/auto_reject decisions (never overwrites humans).",
        ),
    ] = False,
    record_ledger: Annotated[
        bool,
        typer.Option("--record-ledger", help="Append verdict summary to decision_ledger.jsonl."),
    ] = False,
    baseline_report: Annotated[Path | None, typer.Option("--baseline-report")] = None,
    candidate_report: Annotated[Path | None, typer.Option("--candidate-report")] = None,
    onnx_bench: Annotated[Path | None, typer.Option("--onnx-bench")] = None,
    onnx_profile: Annotated[str, typer.Option("--onnx-profile")] = "default",
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/decision_report.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run deterministic, fail-closed AutoLoop Decision Agent (next-action/triage/release)."""
    if mode not in ("all", "next-action", "triage", "release"):
        raise typer.BadParameter("mode must be one of: all, next-action, triage, release")
    cfg, sha_map = load_project_config(config_dir)
    policy_sha = sha_map.get("decision_policy", sha_map["bundle_sha256"])
    with RunContext(
        command="decide",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"mode": mode, "round_id": round_id, "apply": apply, "onnx_profile": onnx_profile},
    ) as run:
        project_root = Path(".").resolve()
        full_state = build_decision_agent_state(
            project_root=project_root, config_dir=config_dir, round_id=round_id
        )
        payload: dict = {
            "mode": mode,
            "policy_version": full_state["policy_version"],
            "policy_sha256": policy_sha,
            "dry_run": not apply,
        }

        if mode in ("all", "next-action"):
            payload["next_action"] = full_state["next_action"]
            na = full_state["next_action"]
            console.print(
                f"[cyan]NEXT ACTION:[/cyan] {na['action_id']} (risk={na['risk']}) — {na['title']}"
            )
            console.print(f"  Rationale: {na['rationale']}")
            if na["recommended_command"]:
                console.print(f"  Command:   {na['recommended_command']}")

        if mode in ("all", "triage"):
            triage_res = (
                triage_review_queue(
                    project_root=project_root, config_dir=config_dir, round_id=round_id, apply=True
                )
                if apply
                else full_state["triage"]
            )
            payload["triage"] = triage_res
            tc = triage_res["counts"]
            console.print(
                f"[cyan]TRIAGE ({'APPLY' if apply else 'DRY-RUN'}):[/cyan] "
                f"approve={tc['auto_approve']} defer={tc['defer_stage1_only']} "
                f"reject={tc['auto_reject']} escalate={tc['escalate_human']} "
                f"applied={triage_res['applied_count']}"
            )

        if mode in ("all", "release"):
            if baseline_report or candidate_report or onnx_bench:
                def _load_required_dict(p: Path | None, flag: str) -> dict | None:
                    if p is None:
                        return None
                    if not p.is_file():
                        raise typer.BadParameter(f"{flag} not found: {p}")
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        raise typer.BadParameter(f"{flag} must contain a JSON object: {p}")
                    return data

                base_d = _load_required_dict(baseline_report, "--baseline-report")
                cand_d = _load_required_dict(candidate_report, "--candidate-report")
                ob_d = _load_required_dict(onnx_bench, "--onnx-bench")
                rel = decide_model_release(
                    base_d, cand_d, ob_d, cfg.decision_policy, cfg.active_learning, onnx_profile
                ).model_dump()
            else:
                rel = full_state["release"]
            payload["release"] = rel
            console.print(
                f"[cyan]RELEASE GATE:[/cyan] {rel['verdict']} (risk={rel['risk']}) — "
                f"{rel['rationale']}"
            )

        if record_ledger and mode in ("all", "next-action"):
            na = payload["next_action"]
            append_decision_record(
                project_root / "logs" / "decisions",
                DecisionRecord(
                    decision_id=f"next-{run.manifest.run_id}",
                    kind="next_action",
                    actor="auto_policy",
                    verdict=na["action_id"],
                    summary=na["title"],
                    policy_sha256=policy_sha,
                    dry_run=not apply,
                    details={"risk": na["risk"], "confidence": na["confidence"]},
                ),
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        run.record_output("decision_report", str(output_path))
        run.log_event("decide_completed", mode=mode, apply=apply)


@app.command("predict-yolo")
def predict_yolo(
    weights: Annotated[Path, typer.Option("--weights", help="Path to .pt or .onnx model.")],
    split: Annotated[
        str, typer.Option("--split", help="train_pool | val | golden_test")
    ] = "golden_test",
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    imgsz: Annotated[int, typer.Option("--imgsz")] = 640,
    conf: Annotated[float, typer.Option("--conf")] = 0.05,
    iou: Annotated[float, typer.Option("--iou")] = 0.60,
    device: Annotated[str, typer.Option("--device")] = "0",
    batch: Annotated[int, typer.Option("--batch")] = 8,
    output_format: Annotated[
        str, typer.Option("--format", help="eval | mine")
    ] = "eval",
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/predictions.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run batched YOLO/ONNX inference on a KITTI split and emit predictions JSON."""
    if split not in ("train_pool", "val", "golden_test"):
        raise typer.BadParameter("split must be 'train_pool', 'val', or 'golden_test'")
    if output_format not in ("eval", "mine"):
        raise typer.BadParameter("format must be 'eval' or 'mine'")
    if output_format == "mine" and split != "train_pool":
        raise typer.BadParameter(
            "DATA LEAKAGE BLOCKED: --format mine is strictly restricted to split='train_pool'"
        )
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="predict-yolo",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={
            "weights": str(weights),
            "split": split,
            "imgsz": imgsz,
            "conf": conf,
            "format": output_format,
        },
    ) as run:
        preds = run_yolo_inference_on_split(
            weights_path=weights,
            root_dir=root_dir,
            dataset_cfg=cfg.dataset,
            split=split,  # type: ignore[arg-type]
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            batch=batch,
            output_format=output_format,  # type: ignore[arg-type]
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(preds), encoding="utf-8")
        run.record_output("predictions", str(output_path))
        run.record_metric("frames_predicted", len(preds))
        run.log_event("predict_yolo_completed", split=split, frames=len(preds))
        console.print(
            f"[green]Predict OK[/green] ({split}, {output_format}) — "
            f"{len(preds)} frames -> {output_path}"
        )


@app.command("eval-nuscenes-ood")
def eval_nuscenes_ood(
    weights: Annotated[Path, typer.Option("--weights", help="Path to trained .pt or .onnx.")],
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/nuscenes_mini"),
    version: Annotated[str, typer.Option("--version")] = "v1.0-mini",
    imgsz: Annotated[int, typer.Option("--imgsz")] = 640,
    conf: Annotated[float, typer.Option("--conf")] = 0.05,
    device: Annotated[str, typer.Option("--device")] = "0",
    batch: Annotated[int, typer.Option("--batch")] = 4,
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/nuscenes_ood_report.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Evaluate a KITTI-trained detector on nuScenes CAM_FRONT Day/Night/Rain OOD slices."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="eval-nuscenes-ood",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"weights": str(weights), "root_dir": str(root_dir), "imgsz": imgsz},
    ) as run:
        report = evaluate_nuscenes_ood(
            root_dir=root_dir,
            weights_path=weights,
            canonical_classes=cfg.dataset.canonical_classes,
            imgsz=imgsz,
            conf=conf,
            device=device,
            batch=batch,
            version=version,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        run.record_output("nuscenes_ood_report", str(output_path))
        run.record_metric("overall_mAP50", report["overall"]["mAP50"])
        run.record_metric("domain_shift", report["domain_shift"])
        run.log_event("eval_nuscenes_ood_completed", overall_mAP50=report["overall"]["mAP50"])

        table = Table(title="nuScenes v1.0-mini OOD Stress Test (CAM_FRONT)")
        table.add_column("Condition", style="cyan")
        table.add_column("Frames", justify="right")
        table.add_column("GT", justify="right")
        table.add_column("mAP@50", justify="right")
        table.add_column("Recall", justify="right")
        for cond, info in report["by_condition"].items():
            table.add_row(
                cond,
                str(info["frames"]),
                str(info["gt_count"]),
                f"{info['mAP50']:.4f}",
                f"{info['recall']:.4f}",
            )
        console.print(table)
        console.print(f"Domain shift: {report['domain_shift']} -> {output_path}")


@app.command("prepare-night-rain")
def prepare_night_rain(
    source_dir: Annotated[
        Path, typer.Option("--source-dir", help="Source YOLO dataset dir (e.g., yolo_r2_al).")
    ] = Path("data/processed/yolo_r2_al"),
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Destination YOLO dataset directory.")
    ] = Path("data/processed/yolo_r2_al_night_rain"),
    night_fraction: Annotated[float, typer.Option("--night-fraction")] = 0.35,
    rain_fraction: Annotated[float, typer.Option("--rain-fraction")] = 0.25,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    max_train_images: Annotated[int | None, typer.Option("--max-train-images")] = None,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Build a Night/Rain domain-adapted YOLO training set (train_pool only; zero leakage)."""
    cfg, sha_map = load_project_config(config_dir)
    with RunContext(
        command="prepare-night-rain",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={
            "source_dir": str(source_dir),
            "night_fraction": night_fraction,
            "rain_fraction": rain_fraction,
            "seed": seed,
            "max_train_images": max_train_images,
        },
    ) as run:
        manifest = build_night_rain_dataset(
            source_yolo_dir=source_dir,
            output_dir=output_dir,
            dataset_cfg=cfg.dataset,
            night_fraction=night_fraction,
            rain_fraction=rain_fraction,
            seed=seed,
            max_train_images=max_train_images,
        )
        run.record_output("domain_adapt_manifest", str(output_dir / "domain_adapt_manifest.json"))
        run.record_metric("counts", manifest["counts"])
        run.log_event("prepare_night_rain_completed", counts=manifest["counts"])
        console.print(
            f"[green]Night/Rain Dataset Ready[/green] -> {output_dir} | {manifest['counts']}"
        )


@app.command("export-kitti3d")
def export_kitti3d(
    pool_fraction: Annotated[float, typer.Option("--pool-fraction")] = 0.10,
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path(
        "data/processed/kitti3d_seed10"
    ),
    root_dir: Annotated[Path | None, typer.Option("--root-dir")] = None,
    with_sensors: Annotated[
        bool, typer.Option("--with-sensors", help="Also link/copy velodyne, calib, and image_2.")
    ] = False,
    export_full_pool: Annotated[
        bool,
        typer.Option(
            "--export-full-pool",
            help="Also emit ImageSets/train_pool.txt covering 100% of train_pool for 3D mining.",
        ),
    ] = False,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Export sequence-isolated KITTI Tracking frames into KITTI Object 3D layout."""
    cfg, sha_map = load_project_config(config_dir)
    ds_root = root_dir or Path(cfg.dataset.root_dir)
    with RunContext(
        command="export-kitti3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={
            "root_dir": str(ds_root),
            "pool_fraction": pool_fraction,
            "with_sensors": with_sensors,
            "export_full_pool": export_full_pool,
        },
    ) as run:
        manifest = export_kitti3d_dataset(
            root_dir=ds_root,
            output_dir=output_dir,
            dataset_cfg=cfg.dataset,
            pool_fraction=pool_fraction,
            min_stride=cfg.active_learning.temporal_min_stride_frames,
            seed=seed,
            labels_only=not with_sensors,
            export_full_pool=export_full_pool,
        )
        run.record_output("export_manifest_3d", str(output_dir / "export_manifest_3d.json"))
        run.record_metric("splits", manifest["splits"])
        run.log_event("export_kitti3d_completed", splits=manifest["splits"])
        console.print(f"[green]KITTI 3D Export OK[/green] -> {output_dir} | {manifest['splits']}")


@app.command("evaluate-3d")
def evaluate_3d(
    predictions: Annotated[Path, typer.Option("--predictions", help="3D predictions JSON path.")],
    split: Annotated[str, typer.Option("--split")] = "golden_test",
    baseline_report: Annotated[Path | None, typer.Option("--baseline-report")] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eval_3d_report.json"),
    root_dir: Annotated[Path | None, typer.Option("--root-dir")] = None,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Evaluate 3D detections with exact rotated BEV & 3D AP and fail-closed regression gate."""
    cfg, sha_map = load_project_config(config_dir)
    ds_root = root_dir or Path(cfg.dataset.root_dir)
    with RunContext(
        command="evaluate-3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"predictions": str(predictions), "split": split},
    ) as run:
        preds = load_predictions_3d_json(predictions)
        base_data = (
            json.loads(baseline_report.read_text(encoding="utf-8"))
            if baseline_report is not None and baseline_report.is_file()
            else None
        )
        report = evaluate_predictions_3d(
            root_dir=ds_root,
            predictions_by_key=preds,
            split=split,  # type: ignore[arg-type]
            dataset_cfg=cfg.dataset,
            baseline_report=base_data,
            max_easy_map_drop=cfg.active_learning.regression_gate.max_easy_map_drop,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        run.record_output("eval_3d_report", str(output_path))
        run.record_metric("overall_mAP_3d", report["overall"]["mAP_3d"])
        run.record_metric("overall_mAP_bev", report["overall"]["mAP_bev"])
        run.log_event("evaluate_3d_completed", mAP_3d=report["overall"]["mAP_3d"])
        console.print(
            f"[green]3D Eval OK[/green] ({split}) — "
            f"mAP_3d={report['overall']['mAP_3d']:.4f} | "
            f"mAP_bev={report['overall']['mAP_bev']:.4f} -> {output_path}"
        )


@app.command("mine-3d")
def mine_3d(
    preds_2d: Annotated[Path, typer.Option("--preds-2d", help="2D student predictions JSON.")],
    preds_3d: Annotated[Path, typer.Option("--preds-3d", help="3D student predictions JSON.")],
    target_k: Annotated[int, typer.Option("--target-k")] = 100,
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/mining_queue_3d.json"
    ),
    dataset_root: Annotated[Path | None, typer.Option("--dataset-root")] = None,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run Stage 2 3D<->2D Cross-Modal Critic strictly on train_pool frames."""
    cfg, sha_map = load_project_config(config_dir)
    ds_root = dataset_root or Path(cfg.dataset.root_dir)
    allowed_pool = set(cfg.dataset.sequence_split.train_pool)
    with RunContext(
        command="mine-3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"preds_2d": str(preds_2d), "preds_3d": str(preds_3d), "target_k": target_k},
    ) as run:
        p2 = load_predictions_json(preds_2d)
        p3 = load_predictions_3d_json(preds_3d)
        keys = sorted(set(p2.keys()) | set(p3.keys()))
        pool_keys = [k for k in keys if k[0] in allowed_pool]
        if not pool_keys:
            raise ValueError("No train_pool frames found in provided 2D/3D predictions.")

        calib_cache: dict[str, object] = {}
        size_cache: dict[str, tuple[int, int]] = {}
        ignore_cache: dict[str, dict[int, list[Box2D]]] = {}
        ignore_classes = set(cfg.dataset.ignore_classes)
        records: list[dict[str, object]] = []
        for seq_id, fid in pool_keys:
            calib_path = ds_root / "training" / "calib" / f"{seq_id}.txt"
            if not calib_path.is_file():
                continue
            if seq_id not in calib_cache:
                calib_cache[seq_id] = parse_kitti_calib(calib_path)
                size_cache[seq_id] = resolve_sequence_image_size(
                    ds_root, seq_id, cfg.dataset.image_size
                )
                seq_ign: dict[int, list[Box2D]] = {}
                lbl_path = ds_root / "training" / "label_02" / f"{seq_id}.txt"
                if lbl_path.is_file():
                    for line in lbl_path.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) < 10 or parts[2] not in ignore_classes:
                            continue
                        b = Box2D(
                            x1=float(parts[6]),
                            y1=float(parts[7]),
                            x2=float(parts[8]),
                            y2=float(parts[9]),
                        )
                        if b.is_valid:
                            seq_ign.setdefault(int(parts[0]), []).append(b)
                ignore_cache[seq_id] = seq_ign
            velo_path = ds_root / "training" / "velodyne" / seq_id / f"{fid:06d}.bin"
            pts_velo = load_velodyne_bin(velo_path) if velo_path.is_file() else None
            records.append(
                compute_3d_2d_cross_modal_critic(
                    seq_id=seq_id,
                    frame_id=fid,
                    dets_2d=p2.get((seq_id, fid), []),
                    dets_3d=p3.get((seq_id, fid), []),
                    calib=calib_cache[seq_id],  # type: ignore[arg-type]
                    image_size=size_cache[seq_id],
                    pts_velo=pts_velo,
                    ignore_boxes=ignore_cache[seq_id].get(fid),
                )
            )

        queue = build_stage2_mining_queue(records, cfg.dataset, cfg.active_learning, target_k)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(queue, indent=2), encoding="utf-8")
        run.record_output("mining_queue_3d", str(output_path))
        run.record_metric("selected_count", queue["selected_count"])
        run.log_event("mine_3d_completed", selected=queue["selected_count"])
        console.print(
            f"[green]3D Mining OK[/green] — selected {queue['selected_count']} / "
            f"{queue['total_candidates']} train_pool frames -> {output_path}"
        )


@app.command("ui")
def ui(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8765,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Launch local zero-dependency AutoLoop Control Tower dashboard."""
    serve_dashboard(host=host, port=port, project_root=Path("."), config_dir=config_dir)


if __name__ == "__main__":
    app()
