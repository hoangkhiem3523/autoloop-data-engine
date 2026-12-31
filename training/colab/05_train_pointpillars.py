"""Colab L4 training & inference runner for Stage 2 PointPillars (OpenPCDet / MMDet3D).

Example usage on Colab L4 after running 04_smoke_test_pointpillars.py:
    !python training/colab/05_train_pointpillars.py \
        --backend openpcdet \
        --data-root /content/kitti3d_seed10 \
        --cfg-file tools/cfgs/kitti_models/pointpillar.yaml \
        --epochs 40 --batch-size 4 --seed 42 \
        --output-dir runs/pointpillars_seed10
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def sync_openpcdet_artifacts(
    openpcdet_root: Path,
    cfg_file: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Copy OpenPCDet checkpoints, eval result.pkl files, and logs into persistent output_dir."""
    src_dir = openpcdet_root / "output" / cfg_file.parent.name / cfg_file.stem / output_dir.name
    counts = {"ckpt_files": 0, "eval_files": 0, "log_files": 0}
    if not src_dir.is_dir():
        return counts

    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern, bucket in [
        ("ckpt/*.pth", "ckpt_files"),
        ("eval/**/result.pkl", "eval_files"),
        ("*.log", "log_files"),
    ]:
        for src in src_dir.glob(pattern):
            if not src.is_file():
                continue
            rel = src.relative_to(src_dir)
            dst = output_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            counts[bucket] += 1
    return counts


def build_training_command(
    backend: str,
    cfg_file: Path,
    epochs: int,
    batch_size: int,
    output_dir: Path,
    seed: int,
    ckpt: Path | None = None,
) -> list[str]:
    if backend == "openpcdet":
        cmd = [
            sys.executable,
            "tools/train.py",
            "--cfg_file",
            str(cfg_file),
            "--epochs",
            str(epochs),
            "--batch_size",
            str(batch_size),
            "--fix_random_seed",
            "--extra_tag",
            output_dir.name,
        ]
        if ckpt is not None:
            cmd.extend(["--ckpt", str(ckpt)])
        return cmd
    if backend == "mmdet3d":
        return [
            sys.executable,
            "tools/train.py",
            str(cfg_file),
            "--work-dir",
            str(output_dir),
            "--cfg-options",
            f"train_cfg.max_epochs={epochs}",
            f"train_dataloader.batch_size={batch_size}",
            f"randomness.seed={seed}",
        ]
    raise ValueError(f"Unsupported backend '{backend}'. Choose 'openpcdet' or 'mmdet3d'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 PointPillars Colab L4 runner")
    parser.add_argument("--backend", choices=["openpcdet", "mmdet3d"], default="openpcdet")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cfg-file", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pointpillars_seed10"))
    parser.add_argument("--openpcdet-root", type=Path, default=Path("."))
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = build_training_command(
        backend=args.backend,
        cfg_file=args.cfg_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        seed=args.seed,
        ckpt=args.ckpt,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "backend": args.backend,
        "data_root": str(args.data_root),
        "cfg_file": str(args.cfg_file),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "openpcdet_root": str(args.openpcdet_root),
        "ckpt": str(args.ckpt) if args.ckpt else None,
        "command": cmd,
        "dry_run": args.dry_run,
    }
    (args.output_dir / "train_plan.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(meta, indent=2))
        return

    returncode = 1
    try:
        res = subprocess.run(cmd, check=False)
        returncode = res.returncode
    finally:
        if args.backend == "openpcdet":
            sync_counts = sync_openpcdet_artifacts(
                args.openpcdet_root, args.cfg_file, args.output_dir
            )
            (args.output_dir / "sync_summary.json").write_text(
                json.dumps(sync_counts, indent=2), encoding="utf-8"
            )
            print("Synced OpenPCDet artifacts:", json.dumps(sync_counts), flush=True)
    if returncode != 0:
        raise SystemExit(returncode)

    print("\nReady-to-paste EXPERIMENTS.md Stage 2 row:")
    print(
        f"| `{args.output_dir.name}` | `PointPillars` ({args.backend}) | — | "
        "— | — | — | — | _TBD_ | Done |"
    )


if __name__ == "__main__":
    main()
