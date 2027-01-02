"""Typer CLI entry point for AutoLoop 3D Post-Prelabel Engine (7 pure-CPU commands)."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from autoloop import __version__
from autoloop.config import load_project_config
from autoloop.core.geometry import identity_velo_calib, parse_kitti_calib
from autoloop.data.cvat_3d import (
    export_datumaro_3d,
    export_kitti_tracking_labels,
    import_datumaro_3d,
    load_point_cloud,
)
from autoloop.data.download_kitti import download_kitti_tracking, verify_kitti_tracking_layout
from autoloop.data.eda import resolve_sequence_image_size, run_kitti_eda
from autoloop.data.kitti_tracking import (
    load_velodyne_bin,
    parse_kitti_tracking_labels,
    tag_object_slices,
)
from autoloop.eval.eval_3d import (
    evaluate_predictions_3d,
    evaluate_prelabel_pipeline,
    evaluate_raysym4d_ablation,
    load_predictions_3d_json,
)
from autoloop.logging_utils import RunContext
from autoloop.prelabel.refiner_4d import parse_kitti_oxts_poses, refine_3d_prelabels_sequence
from autoloop.prelabel.triage_3d import detect_missing_id_candidates, triage_3d_tracks
from autoloop.qc.rules import run_sequence_qc, summarize_qc_flags

app = typer.Typer(
    name="autoloop",
    help="AutoLoop: 3D Point-Cloud Post-Prelabel Refinement, Track Auto-QC & Missing-ID Engine.",
    no_args_is_help=True,
)
console = Console()


def _make_pc_loader(pc_dir: Path | None):
    if pc_dir is None or not pc_dir.is_dir():
        return None

    def _loader(fid: int):
        for ext in (".bin", ".pcd"):
            cand = pc_dir / f"{fid:06d}{ext}"
            if cand.is_file():
                return load_point_cloud(cand)
        return None

    return _loader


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
    """Validate local environment, configs, SHA-256 fingerprints, and KITTI 3D readiness."""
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
        dataset_status = verify_kitti_tracking_layout(Path(cfg.dataset.root_dir))

        table = Table(title=f"AutoLoop 3D Doctor v{__version__}")
        table.add_column("Check", style="cyan")
        table.add_column("Value")
        table.add_row("Python", sys.version.split()[0])
        table.add_row("Platform", platform.platform())
        table.add_row("Compute Mode", "Pure NumPy CPU (0 GPU required)")
        table.add_row("Free Disk (CWD)", f"{free_gb} GB")
        table.add_row("Config Bundle SHA-256", sha_map["bundle_sha256"][:16] + "...")
        kitti_label = (
            "FULL 3D READY (calib+label_2+oxts+velodyne)"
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
        run.record_metric("kitti_ready", dataset_status["ready"])
        run.log_event("doctor_completed", kitti_ready=dataset_status["ready"], free_disk_gb=free_gb)


@app.command("download-kitti")
def download_kitti(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    components: Annotated[
        str, typer.Option("--components", help="Comma-separated components to download.")
    ] = "calib,label_2,oxts,velodyne",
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
    """Plan, download (parallel HTTP Range), or extract KITTI Tracking 3D archives."""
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
        run.log_event("download_kitti_completed", dry_run=dry_run, count=len(entries))


@app.command("eda")
def eda(
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eda_summary.json"),
    no_qc: Annotated[bool, typer.Option("--no-qc", help="Skip Auto-QC pass during EDA.")] = False,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run KITTI Tracking 3D EDA, split balance diagnostics, and optional Auto-QC."""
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
        table.add_column("Objects", justify="right")
        table.add_column("Tracks", justify="right")
        table.add_column("QC Flags", justify="right")
        for split_name, info in report["by_split"].items():
            table.add_row(
                split_name,
                str(info["sequences"]),
                str(info["total_frames"]),
                str(info["total_objects"]),
                str(info["unique_tracks"]),
                str(info["qc_flag_count"]),
            )
        console.print(table)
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
    """Run deterministic 3D/temporal Auto-QC rules across KITTI Tracking sequences."""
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


@app.command("refine-3d")
def refine_3d(
    input_labels: Annotated[
        Path,
        typer.Option(
            "--input", help="Input 3D prelabels (KITTI label_02 .txt or Datumaro 3D .json)."
        ),
    ],
    pointcloud_dir: Annotated[
        Path | None,
        typer.Option("--pointcloud-dir", help="Directory containing 000000.bin or 000000.pcd."),
    ] = None,
    calib_file: Annotated[
        Path | None,
        typer.Option("--calib", help="Optional KITTI calib .txt (omit for pure LiDAR)."),
    ] = None,
    oxts_file: Annotated[
        Path | None, typer.Option("--oxts", help="Optional KITTI OxTS ego-pose .txt.")
    ] = None,
    seq_id: Annotated[str, typer.Option("--seq-id")] = "0000",
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("logs/runs/cvat_export"),
    include_drafts: Annotated[
        bool,
        typer.Option(
            "--include-drafts/--no-drafts",
            help="Embed 4D Missing-ID proposals as MISSING_DRAFT tracks in Datumaro 3D JSON.",
        ),
    ] = True,
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Refine noisy 3D prelabels, triage tracks, detect Missing IDs, and export CVAT Datumaro 3D."""
    if not input_labels.is_file():
        raise typer.BadParameter(f"Input labels file not found: {input_labels}")
    cfg, sha_map = load_project_config(config_dir)
    calib = parse_kitti_calib(calib_file) if (calib_file and calib_file.is_file()) else None
    oxts = parse_kitti_oxts_poses(oxts_file) if (oxts_file and oxts_file.is_file()) else {}
    pc_loader = _make_pc_loader(pointcloud_dir)

    with RunContext(
        command="refine-3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"input": str(input_labels), "seq_id": seq_id},
    ) as run:
        if input_labels.suffix.lower() == ".json":
            raw_frames = import_datumaro_3d(
                input_labels, calib=calib, class_map=cfg.dataset.class_map
            )
        else:
            raw_frames, _ = parse_kitti_tracking_labels(
                input_labels, cfg.dataset.class_map, set(cfg.dataset.ignore_classes)
            )

        refined_frames, ref_report = refine_3d_prelabels_sequence(
            seq_id=seq_id,
            frames_objects=raw_frames,
            calib=calib,
            velodyne_loader=pc_loader,
            oxts_poses=oxts,
            refiner_cfg=cfg.prelabel_3d.refiner,
            geom_cfg=cfg.dataset.geometry,
            image_size=cfg.dataset.image_size,
        )

        triage_items, triage_summary = triage_3d_tracks(
            seq_id=seq_id,
            frames_objects=refined_frames,
            calib=calib,
            velodyne_loader=pc_loader,
            triage_cfg=cfg.prelabel_3d.triage,
            geom_cfg=cfg.dataset.geometry,
        )
        triage_by_tid = {it.track_id: it for it in triage_items}

        # Determine full sequence frame IDs for Missing-ID scanning
        all_fids: list[int] = sorted(refined_frames.keys())
        if oxts:
            all_fids = sorted(set(all_fids) | set(oxts.keys()))
        elif pointcloud_dir is not None and pointcloud_dir.is_dir():
            pc_fids = [
                int(p.stem)
                for p in list(pointcloud_dir.glob("*.bin")) + list(pointcloud_dir.glob("*.pcd"))
                if p.stem.isdigit()
            ]
            if pc_fids:
                all_fids = sorted(set(all_fids) | set(pc_fids))

        missing_cands = (
            detect_missing_id_candidates(
                seq_id=seq_id,
                frames_objects=refined_frames,
                frame_ids=all_fids,
                velodyne_loader=pc_loader,
                calib=calib,
                oxts_poses=oxts,
                missing_cfg=cfg.prelabel_3d.missing_id,
            )
            if pc_loader is not None
            else []
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        datumaro_path = output_dir / "annotations" / "default.json"
        export_datumaro_3d(
            refined_frames,
            datumaro_path,
            calib=calib or identity_velo_calib(),
            canonical_classes=cfg.dataset.canonical_classes,
            triage_by_track=triage_by_tid,
            missing_candidates=missing_cands if include_drafts else None,
            all_frame_ids=all_fids,
            refined_track_ids=set(ref_report["refined_track_ids"]),
        )
        kitti_out = output_dir / f"{seq_id}_refined_kitti.txt"
        export_kitti_tracking_labels(
            refined_frames, kitti_out, calib=calib, image_size=cfg.dataset.image_size
        )

        triage_report_path = output_dir / "triage_report.json"
        triage_payload = {
            "seq_id": seq_id,
            "refinement": ref_report,
            "triage_summary": triage_summary,
            "review_tracks": [asdict(it) for it in triage_items if it.status == "REVIEW_TRACK"],
            "auto_ok_tracks": [asdict(it) for it in triage_items if it.status == "AUTO_OK"],
            "missing_id_candidates": [
                {
                    "draft_track_id": c.draft_track_id,
                    "canonical_class": c.canonical_class,
                    "confidence": c.confidence,
                    "frame_start": c.frame_start,
                    "frame_end": c.frame_end,
                    "num_frames": c.num_frames,
                    "mean_points": c.mean_points,
                    "mean_range_m": c.mean_range_m,
                }
                for c in missing_cands
            ],
        }
        triage_report_path.write_text(json.dumps(triage_payload, indent=2), encoding="utf-8")

        table = Table(title=f"AutoLoop 3D Post-Prelabel Summary (seq={seq_id})")
        table.add_column("Stage / Metric", style="cyan")
        table.add_column("Value")
        table.add_row(
            "Tracks (In -> Out)",
            f"{ref_report['input_tracks']} -> {ref_report['output_tracks']}",
        )
        table.add_row("Ghost Tracks Removed", str(ref_report["ghost_tracks_removed"]))
        table.add_row("Fragmented IDs Stitched", str(ref_report["stitched_merges"]))
        table.add_row("180-deg Flips Fixed", str(ref_report["heading_flips_fixed"]))
        table.add_row("Occlusion Gaps Filled", str(ref_report["occlusion_gaps_filled"]))
        table.add_row(
            "Track Triage (AUTO_OK / REVIEW)",
            f"{triage_summary['auto_ok_tracks']} ({triage_summary['auto_ok_pct']}%) / "
            f"{triage_summary['review_tracks']}",
        )
        table.add_row("Missing-ID Candidates", str(len(missing_cands)))
        table.add_row("CVAT Datumaro 3D JSON", str(datumaro_path))
        table.add_row("Triage Report JSON", str(triage_report_path))
        console.print(table)

        run.record_output("datumaro_3d", str(datumaro_path))
        run.record_output("triage_report", str(triage_report_path))
        run.record_metric("missing_id_candidates", len(missing_cands))
        run.log_event("refine_3d_completed", seq_id=seq_id, missing_cands=len(missing_cands))


@app.command("evaluate-3d")
def evaluate_3d(
    predictions: Annotated[Path, typer.Option("--predictions", help="3D predictions JSON file.")],
    split: Annotated[str, typer.Option("--split", help="val | golden_test")] = "golden_test",
    baseline_report: Annotated[Path | None, typer.Option("--baseline-report")] = None,
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path("logs/runs/eval_3d_report.json"),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Evaluate 3D predictions for rotated 3D & BEV mAP across slices + fail-closed gate."""
    if split not in ("val", "golden_test"):
        raise typer.BadParameter("split must be 'val' or 'golden_test'")
    if not predictions.is_file():
        raise typer.BadParameter(f"Predictions file not found: {predictions}")
    cfg, sha_map = load_project_config(config_dir)
    base_data = (
        json.loads(baseline_report.read_text(encoding="utf-8"))
        if (baseline_report and baseline_report.is_file())
        else None
    )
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
        report = evaluate_predictions_3d(
            root_dir=root_dir,
            predictions_by_key=preds,
            dataset_cfg=cfg.dataset,
            split=split,  # type: ignore[arg-type]
            baseline_report=base_data,
            max_easy_map_drop=cfg.prelabel_3d.regression_gate.max_easy_map_drop,
            max_per_class_map_drop=cfg.prelabel_3d.regression_gate.max_per_class_map_drop,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        table = Table(title=f"3D & BEV Slice Evaluation ({split})")
        table.add_column("Slice", style="cyan")
        table.add_column("GT", justify="right")
        table.add_column("mAP_3D", justify="right")
        table.add_column("mAP_BEV", justify="right")
        table.add_column("Recall_3D", justify="right")
        ov = report["overall"]
        table.add_row(
            "overall",
            str(ov["gt_count"]),
            f"{ov['mAP_3d']:.4f}",
            f"{ov['mAP_bev']:.4f}",
            f"{ov['recall_3d']:.4f}",
        )
        for s_name, s_data in report["slices"].items():
            table.add_row(
                s_name,
                str(s_data["gt_count"]),
                f"{s_data['mAP_3d']:.4f}",
                f"{s_data['mAP_bev']:.4f}",
                f"{s_data['recall_3d']:.4f}",
            )
        console.print(table)
        gate = report.get("regression_gate")
        if gate is not None:
            color = "green" if gate["passed"] else "red"
            console.print(f"[{color}]{gate['reason']}[/{color}]")

        run.record_output("eval_3d_report", str(output_path))
        run.record_metric("overall_mAP_3d", ov["mAP_3d"])
        run.log_event("evaluate_3d_completed", overall_mAP_3d=ov["mAP_3d"])


@app.command("benchmark-3d")
def benchmark_3d(
    split: Annotated[
        str, typer.Option("--split", help="val | golden_test | train_pool")
    ] = "val",
    sequences: Annotated[
        str | None, typer.Option("--sequences", help="Optional comma-separated sequence subset.")
    ] = None,
    no_missing_id: Annotated[
        bool, typer.Option("--no-missing-id", help="Skip 4D Missing-ID cluster evaluation.")
    ] = False,
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/benchmark_3d_report.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run controlled realistic 3D Post-Prelabel benchmark on real KITTI point clouds."""
    if split not in ("val", "golden_test", "train_pool"):
        raise typer.BadParameter("split must be 'val', 'golden_test', or 'train_pool'")
    cfg, sha_map = load_project_config(config_dir)
    seq_ov = [s.strip() for s in sequences.split(",") if s.strip()] if sequences else None

    with RunContext(
        command="benchmark-3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"split": split, "sequences": seq_ov, "run_missing_id": not no_missing_id},
    ) as run:
        report = evaluate_prelabel_pipeline(
            root_dir=root_dir,
            dataset_cfg=cfg.dataset,
            prelabel_cfg=cfg.prelabel_3d,
            split=split,  # type: ignore[arg-type]
            sequences_override=seq_ov,
            run_missing_id=not no_missing_id,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        raw = report["raw_prelabel"]
        ref = report["refined_4d"]
        act = report["refinement_actions"]
        tri = report["track_triage"]
        mis = report["missing_id_4d"]

        table = Table(title=f"3D Post-Prelabel Benchmark ({split}, {report['total_frames']} fr)")
        table.add_column("Metric", style="cyan")
        table.add_column("Raw Prelabel", justify="right")
        table.add_column("After 4D Refine", justify="right")
        table.add_row("Mean 3D IoU", f"{raw['mean_3d_iou']:.4f}", f"{ref['mean_3d_iou']:.4f}")
        table.add_row("Mean BEV IoU", f"{raw['mean_bev_iou']:.4f}", f"{ref['mean_bev_iou']:.4f}")
        table.add_row(
            "Occluded 3D IoU",
            f"{raw['occluded_mean_3d_iou']:.4f}",
            f"{ref['occluded_mean_3d_iou']:.4f}",
        )
        table.add_row("BEV@0.5 F1", f"{raw['bev50_f1']:.4f}", f"{ref['bev50_f1']:.4f}")
        table.add_row(
            "180-deg Flip Rate",
            f"{raw['heading_flip_180_rate_pct']:.2f}%",
            f"{ref['heading_flip_180_rate_pct']:.2f}%",
        )
        table.add_row(
            "ID Fragmentation Rate",
            f"{raw['id_fragmentation_rate_pct']:.2f}%",
            f"{ref['id_fragmentation_rate_pct']:.2f}%",
        )
        console.print(table)
        console.print(
            f"Refiner: gaps={act['recovered_gaps_bev50']}/{act['planted_gaps']} "
            f"({act['gap_recovery_rate_pct']}%), ghosts={act['removed_ghosts']}/"
            f"{act['planted_ghosts']} ({act['ghost_rejection_rate_pct']}%), "
            f"real_kept={act['real_track_retention_pct']}%"
        )
        console.print(
            f"Track Triage: Err@10%={tri['triage_err_recall_at_10']:.2%} "
            f"({tri['triage_lift_at_10']:.2f}x), Err@20%={tri['triage_err_recall_at_20']:.2%} "
            f"({tri['triage_lift_at_20']:.2f}x), AUTO_OK={tri['auto_ok_coverage_pct']}% "
            f"@ Box BEV Prec={tri['auto_ok_box_bev50_precision']:.2%}"
        )
        if mis["enabled"]:
            console.print(
                f"Missing-ID 4D: recall={mis['recovered_missing_tracks']}/"
                f"{mis['dropped_gt_tracks']} ({mis['missing_track_recall']:.2%}), "
                f"FP/100fr={mis['fp_candidates_per_100_frames']}"
            )

        run.record_output("benchmark_3d_report", str(output_path))
        run.log_event("benchmark_3d_completed", split=split, frames=report["total_frames"])


@app.command("predict-3d")
def predict_3d(
    checkpoint: Annotated[
        Path, typer.Option("--checkpoint", help="Pretrained PointPillars .pth checkpoint.")
    ] = Path("data/pretrained/pointpillars_epoch_160.pth"),
    sequences: Annotated[
        str, typer.Option("--sequences", help="Comma-separated KITTI Tracking seq IDs.")
    ] = "0002,0004,0007,0009,0015,0017",
    score_thr: Annotated[float, typer.Option("--score-thr")] = 0.05,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 2,
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/pointpillars_raw_6seq.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run frozen pretrained PointPillars 3D inference on KITTI Tracking sequences."""
    from autoloop.models.pointpillars_kitti import FrozenPointPillarsDetector

    if not checkpoint.is_file():
        raise typer.BadParameter(f"Checkpoint not found: {checkpoint}")
    cfg, sha_map = load_project_config(config_dir)
    seq_list = [s.strip() for s in sequences.split(",") if s.strip()]
    with RunContext(
        command="predict-3d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"checkpoint": str(checkpoint), "sequences": seq_list, "score_thr": score_thr},
    ) as run:
        det = FrozenPointPillarsDetector(checkpoint, score_thr=score_thr)
        records: list[dict] = []
        for seq_id in seq_list:
            calib = parse_kitti_calib(root_dir / "training" / "calib" / f"{seq_id}.txt")
            img_sz = resolve_sequence_image_size(root_dir, seq_id, cfg.dataset.image_size)
            bins = sorted((root_dir / "training" / "velodyne" / seq_id).glob("*.bin"))
            for i in range(0, len(bins), batch_size):
                chunk = bins[i : i + batch_size]
                clouds = [load_velodyne_bin(p) for p in chunk]
                preds = det.predict_batch(clouds, [calib] * len(chunk), [img_sz] * len(chunk))
                for p, dets in zip(chunk, preds, strict=True):
                    records.append(
                        {
                            "seq_id": seq_id,
                            "frame_id": int(p.stem),
                            "detections": [
                                {
                                    "canonical_class": d.canonical_class,
                                    "score": d.score,
                                    "track_id": -1,
                                    "box3d": {
                                        "h": round(d.box3d.h, 4),
                                        "w": round(d.box3d.w, 4),
                                        "l": round(d.box3d.l, 4),
                                        "x": round(d.box3d.x, 4),
                                        "y": round(d.box3d.y, 4),
                                        "z": round(d.box3d.z, 4),
                                        "rotation_y": round(d.box3d.rotation_y, 5),
                                    },
                                }
                                for d in dets
                            ],
                        }
                    )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
        run.record_output("raw_predictions_3d", str(output_path))
        run.record_metric("frames", len(records))
        console.print(f"[green]Predict-3D OK[/green]: {len(records)} frames -> {output_path}")


@app.command("ablate-raysym4d")
def ablate_raysym4d(
    raw_predictions: Annotated[
        Path, typer.Option("--raw-preds", help="Cached raw 3D detections JSON.")
    ] = Path("logs/runs/pointpillars_raw_6seq.json"),
    checkpoint: Annotated[
        Path, typer.Option("--checkpoint", help="Frozen PointPillars checkpoint for re-query.")
    ] = Path("data/pretrained/pointpillars_epoch_160.pth"),
    split: Annotated[str, typer.Option("--split", help="val | test")] = "val",
    root_dir: Annotated[Path, typer.Option("--root-dir")] = Path("data/kitti_tracking"),
    output_path: Annotated[Path, typer.Option("--output")] = Path(
        "logs/runs/raysym4d_ablation.json"
    ),
    config_dir: Annotated[Path, typer.Option("--config-dir")] = Path("configs"),
) -> None:
    """Run 5-rung RaySym-4D real-detector ablation on zero-leakage KITTI sequences."""
    from autoloop.models.pointpillars_kitti import FrozenPointPillarsDetector

    if split not in ("val", "test"):
        raise typer.BadParameter("split must be 'val' or 'test'")
    if not raw_predictions.is_file():
        raise typer.BadParameter(f"Raw predictions JSON not found: {raw_predictions}")
    cfg, sha_map = load_project_config(config_dir)
    rs = cfg.prelabel_3d.raysym_4d
    seqs = rs.research_val_seqs if split == "val" else rs.research_test_seqs

    with RunContext(
        command="ablate-raysym4d",
        config_sha256=sha_map,
        log_dir=cfg.logging.log_dir,
        manifest_dir=cfg.logging.manifest_dir,
        level=cfg.logging.level,
        console_rich=cfg.logging.console_rich,
        jsonl_enabled=cfg.logging.jsonl_enabled,
        inputs={"split": split, "sequences": seqs, "raw_preds": str(raw_predictions)},
    ) as run:
        raw_preds = load_predictions_3d_json(raw_predictions)
        det = FrozenPointPillarsDetector(checkpoint, score_thr=rs.tau_low)
        report = evaluate_raysym4d_ablation(
            root_dir=root_dir,
            dataset_cfg=cfg.dataset,
            raw_preds_by_key=raw_preds,
            sequences=seqs,
            raysym_cfg=rs,
            detector=det,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        table = Table(title=f"RaySym-4D Ablation ({split}, {report['total_frames']} fr)")
        table.add_column("Method", style="cyan")
        table.add_column("Car BEV@0.5 F1", justify="right")
        table.add_column("Car Occ Rec", justify="right")
        table.add_column("Car H.Occ Rec", justify="right")
        table.add_column("Car Easy P", justify="right")
        table.add_column("Rescued A/B", justify="right")
        for m_name, m_data in report["modes"].items():
            ov = m_data["car_overall_bev50_prf"]
            occ = m_data["slices"]["occluded"]["car_bev50_prf"]
            hocc = m_data["slices"]["heavily_occluded"]["car_bev50_prf"]
            easy = m_data["slices"]["easy"]["car_bev50_prf"]
            act = m_data["actions"]
            table.add_row(
                m_name,
                f"{ov['f1']:.4f}",
                f"{occ['recall']:.4f}",
                f"{hocc['recall']:.4f}",
                f"{easy['precision']:.4f}",
                f"{act['rescued_type_a']}/{act['rescued_type_b']}",
            )
        console.print(table)
        run.record_output("raysym4d_ablation", str(output_path))
        run.log_event("ablate_raysym4d_completed", split=split)
