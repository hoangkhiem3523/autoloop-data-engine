"""Typer CLI entry point for AutoLoop (7 lean commands with JSONL logging & RunManifest)."""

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
from autoloop.core.schemas import Box2D, CriticFeedback, Detection2D
from autoloop.data.download_kitti import download_kitti_tracking, verify_kitti_tracking_layout
from autoloop.data.eda import resolve_sequence_image_size, run_kitti_eda
from autoloop.data.kitti_tracking import (
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.eval.slice_eval import (
    check_regression_gate,
    evaluate_mining_ablation,
    evaluate_predictions_by_slice,
    load_predictions_json,
)
from autoloop.eval.yolo_infer import run_yolo_inference_on_split
from autoloop.logging_utils import RunContext
from autoloop.mining.acquisition import select_active_learning_batch
from autoloop.mining.stage1_filter import (
    compute_frame_lidar_anomaly,
    compute_frame_uncertainty,
    run_stage1_gate,
)
from autoloop.mining.vlm_critic import compute_cross_modal_disagreement
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags

app = typer.Typer(
    name="autoloop",
    help="AutoLoop: Cross-Modal Perception Data Curation, Auto-QC & Slice Gate.",
    no_args_is_help=True,
)
console = Console()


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
    pkgs = ["torch", "ultralytics"]
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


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


def _load_ignore_boxes_by_key(
    root_dir: Path,
    seq_ids: set[str],
    ignore_classes: set[str],
) -> dict[tuple[str, int], list[Box2D]]:
    out: dict[tuple[str, int], list[Box2D]] = {}
    label_dir = root_dir / "training" / "label_02"
    for seq_id in seq_ids:
        lbl_path = label_dir / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 10 or parts[2] not in ignore_classes:
                continue
            box = Box2D(
                x1=float(parts[6]),
                y1=float(parts[7]),
                x2=float(parts[8]),
                y2=float(parts[9]),
            )
            if box.is_valid:
                out.setdefault((seq_id, int(parts[0])), []).append(box)
    return out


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

        img_size = resolve_sequence_image_size(root_dir, seq_id, cfg.dataset.image_size)
        velo_loader = (
            (
                lambda fid, vd=velo_dir: (
                    load_velodyne_bin(vd / f"{fid:06d}.bin")
                    if (vd / f"{fid:06d}.bin").is_file()
                    else None
                )
            )
            if velo_dir.is_dir()
            else None
        )
        flags = run_sequence_qc(
            seq_id=seq_id,
            frames_objects=frames,
            calib=calib,
            velodyne_loader=velo_loader,
            dataset_cfg=cfg.dataset,
            image_size=img_size,
        )
        all_flags.extend(flags)

    return all_flags, dict(sorted(slice_counts.items())), ignored_total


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
        run.log_event("doctor_completed", kitti_ready=dataset_status["ready"], free_disk_gb=free_gb)


@app.command("download-kitti")
def download_kitti(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    components: Annotated[
        str, typer.Option("--components", help="Comma-separated components to download.")
    ] = "calib,label_2,oxts,image_2,velodyne",
    connections: Annotated[
        int, typer.Option("--connections", min=1, max=32, help="Parallel Range threads.")
    ] = 8,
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
    """Plan, download (parallel HTTP Range), or extract KITTI Tracking archives."""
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
            connections=connections,
            extract_only=extract_only,
        )
        mode_label = "EXTRACT ONLY" if extract_only else ("DRY RUN" if dry_run else "EXECUTE")
        table = Table(title=f"KITTI Tracking Download ({mode_label})")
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
        run.record_output("eda_summary", str(output_path))
        run.record_metric("totals", report["totals"])
        run.log_event("eda_completed", total_frames=report["totals"]["total_frames"])


@app.command()
def qc(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    sequences: Annotated[
        str | None, typer.Option("--sequences", help="Comma-separated seq IDs, e.g. 0000,0001")
    ] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/qc_flags.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run deterministic Auto-QC rules across KITTI Tracking sequences."""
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
        run.record_metric("total_flags", len(flags))
        run.log_event("qc_completed", total_flags=len(flags), sequences=len(seq_list))
        console.print(f"[green]QC done[/green]: {len(flags)} flags -> {output_path}")


@app.command("predict-yolo")
def predict_yolo(
    weights: Annotated[Path, typer.Option("--weights", help="Path to frozen .pt or .onnx model.")],
    split: Annotated[
        str, typer.Option("--split", help="train_pool | val | golden_test")
    ] = "golden_test",
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    imgsz: Annotated[int, typer.Option("--imgsz")] = 640,
    conf: Annotated[float, typer.Option("--conf")] = 0.05,
    iou: Annotated[float, typer.Option("--iou")] = 0.60,
    device: Annotated[str, typer.Option("--device")] = "0",
    batch: Annotated[int, typer.Option("--batch")] = 8,
    output_format: Annotated[str, typer.Option("--format", help="eval | mine")] = "eval",
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/predictions.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run batched frozen YOLO inference on a KITTI split and emit predictions JSON."""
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
        inputs={"weights": str(weights), "split": split, "imgsz": imgsz, "format": output_format},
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


@app.command("mine")
def mine(
    stage1_inputs: Annotated[
        Path, typer.Option("--stage1-inputs", help="JSON with student predictions per frame.")
    ],
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    vlm_jsonl: Annotated[Path | None, typer.Option("--vlm-jsonl")] = None,
    target_k: Annotated[int, typer.Option("--target-k", min=1)] = 50,
    prev_manifest: Annotated[Path | None, typer.Option("--prev-manifest")] = None,
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/mining_queue.json"),
    gate_out: Annotated[Path, typer.Option("--gate-out")] = Path("logs/runs/stage1_gate.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Score predictions with summed entropy + LiDAR corridor, gate top 30%, and select batch."""
    cfg, sha_map = load_project_config(config_dir)
    al = cfg.active_learning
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
            u_score = compute_frame_uncertainty(
                dets,
                candidate_conf_threshold=al.candidate_conf_threshold,
                vru_class_weight=al.vru_class_weight,
                decay_scale=al.uncertainty_decay_scale,
            )
            lidar_stats = compute_frame_lidar_anomaly(
                dets,
                pts,
                calib_cache[seq_id],  # type: ignore[arg-type]
                cfg.dataset.geometry,
                imgsz_cache[seq_id],
                operating_conf_threshold=al.operating_conf_threshold,
                corridor_half_width_m=al.lidar_corridor_half_width_m,
                corridor_z_range_m=(al.lidar_corridor_z_min_m, al.lidar_corridor_z_max_m),
                corridor_y_range_m=(al.lidar_corridor_y_min_m, al.lidar_corridor_y_max_m),
                cell_size_m=al.lidar_corridor_cell_size_m,
                min_pts_per_cell=al.lidar_corridor_min_pts_per_cell,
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

        stage1_out = run_stage1_gate(frame_records, al)
        gate_out.parent.mkdir(parents=True, exist_ok=True)
        gate_out.write_text(json.dumps(stage1_out, indent=2), encoding="utf-8")

        vlm_fb = _load_vlm_feedback_jsonl(vlm_jsonl) if vlm_jsonl else {}
        queue = select_active_learning_batch(
            stage1_out,
            vlm_fb,
            al,
            cfg.dataset,
            target_k=target_k,
            already_selected=already_selected or None,
            source="real",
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


@app.command("evaluate")
def evaluate(
    mode: Annotated[
        str, typer.Option("--mode", help="slice | mining-ablation")
    ] = "slice",
    predictions: Annotated[
        Path | None, typer.Option("--predictions", help="Predictions JSON file (slice mode).")
    ] = None,
    split: Annotated[str, typer.Option("--split", help="val | golden_test")] = "golden_test",
    baseline_report: Annotated[Path | None, typer.Option("--baseline-report")] = None,
    stage1_gate: Annotated[
        Path | None, typer.Option("--stage1-gate", help="Stage 1 gate JSON (mining-ablation mode).")
    ] = None,
    vlm_jsonl: Annotated[Path | None, typer.Option("--vlm-jsonl")] = None,
    exclude_manifest: Annotated[
        Path | None, typer.Option("--exclude-manifest", help="Seed manifest to exclude from pool.")
    ] = None,
    conf_thresh: Annotated[
        float | None, typer.Option("--conf-thresh", help="Fixed operating confidence threshold.")
    ] = None,
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eval_report.json"),
    iou_threshold: Annotated[float, typer.Option("--iou-threshold")] = 0.5,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run slice-based AP50 + regression gate OR 4-rung mining ablation + Risk-Coverage."""
    if mode not in ("slice", "mining-ablation"):
        raise typer.BadParameter("mode must be 'slice' or 'mining-ablation'")
    cfg, sha_map = load_project_config(config_dir)
    al = cfg.active_learning

    if mode == "mining-ablation":
        if stage1_gate is None or not stage1_gate.is_file():
            raise typer.BadParameter("--stage1-gate is required for --mode mining-ablation")
        op_conf = al.operating_conf_threshold if conf_thresh is None else conf_thresh
        with RunContext(
            command="evaluate",
            config_sha256=sha_map,
            log_dir=cfg.logging.log_dir,
            manifest_dir=cfg.logging.manifest_dir,
            level=cfg.logging.level,
            console_rich=cfg.logging.console_rich,
            jsonl_enabled=cfg.logging.jsonl_enabled,
            inputs={"mode": mode, "stage1_gate": str(stage1_gate), "conf_thresh": op_conf},
        ) as run:
            gate_data = json.loads(stage1_gate.read_text(encoding="utf-8"))
            excluded: set[tuple[str, int]] = set()
            if exclude_manifest is not None and exclude_manifest.is_file():
                ex_data = json.loads(exclude_manifest.read_text(encoding="utf-8"))
                for s_id, fids in (ex_data.get("selected_frames") or {}).get("train", {}).items():
                    for f in fids:
                        excluded.add((str(s_id), int(f)))

            frame_preds: dict[tuple[str, int], list[Detection2D]] = {}
            s_2d: dict[tuple[str, int], float] = {}
            s_lidar: dict[tuple[str, int], float] = {}
            s_2d_lidar: dict[tuple[str, int], float] = {}
            split_keys: list[tuple[str, int]] = []
            for rec in gate_data.get("records", []):
                key = (str(rec["seq_id"]), int(rec["frame_id"]))
                if key in excluded:
                    continue
                split_keys.append(key)
                frame_preds[key] = [
                    Detection2D(
                        canonical_class=str(d["canonical_class"]),
                        score=float(d.get("score", 0.5)),
                        box2d=Box2D(*(float(v) for v in d["box2d"])),
                        class_probs=dict(d.get("class_probs", {})),
                    )
                    for d in rec.get("student_dets", [])
                ]
                s_2d[key] = float(rec.get("uncertainty_score", 0.0))
                s_lidar[key] = float(rec.get("lidar_anomaly_score", 0.0))
                s_2d_lidar[key] = float(rec.get("stage1_priority", 0.0))

            strategies: dict[str, dict[tuple[str, int], float]] = {
                "2d_summed_entropy": s_2d,
                "2d_plus_lidar": s_2d_lidar,
            }
            vlm_overlap = 0
            if vlm_jsonl is not None and vlm_jsonl.is_file():
                vlm_fb = _load_vlm_feedback_jsonl(vlm_jsonl)
                ign_map = _load_ignore_boxes_by_key(
                    root_dir, {k[0] for k in split_keys}, set(cfg.dataset.ignore_classes)
                )
                w = al.scoring_weights
                s_full: dict[tuple[str, int], float] = {}
                for key in split_keys:
                    fb = vlm_fb.get(key)
                    dis = 0.0
                    if fb is not None:
                        vlm_overlap += 1
                        op_dets = [d for d in frame_preds[key] if d.score >= op_conf]
                        recomputed = compute_cross_modal_disagreement(
                            key[1],
                            op_dets,
                            fb.proposed_boxes,
                            ignore_boxes=ign_map.get(key),
                        )
                        dis = recomputed.disagreement_score
                    s_full[key] = (
                        w.uncertainty * s_2d[key]
                        + w.lidar_depth_anomaly * s_lidar[key]
                        + w.vlm_disagreement * dis
                    )
                strategies["2d_lidar_vlm7b"] = s_full

            report = evaluate_mining_ablation(
                root_dir=root_dir,
                dataset_cfg=cfg.dataset,
                frame_predictions=frame_preds,
                score_strategies=strategies,
                conf_thresh=op_conf,
                split_keys=split_keys,
                iou_threshold=iou_threshold,
            )
            report["vlm_overlap_frames"] = vlm_overlap
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            run.record_output("mining_ablation_report", str(output_path))
            run.log_event("mining_ablation_completed", frames=report["frames"])
            console.print(
                f"[green]Mining ablation OK[/green] ({report['frames']} fr, "
                f"conf={op_conf}, vlm={vlm_overlap}) -> {output_path}"
            )
        return

    if split not in ("val", "golden_test"):
        raise typer.BadParameter("split must be 'val' or 'golden_test'")
    if predictions is None or not predictions.is_file():
        raise typer.BadParameter("--predictions is required for --mode slice")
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
                max_easy_map_drop=al.regression_gate.max_easy_map_drop,
                max_per_class_map_drop=al.regression_gate.max_per_class_map_drop,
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


if __name__ == "__main__":
    app()
