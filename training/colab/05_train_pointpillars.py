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
import subprocess
import sys
from pathlib import Path
from typing import Any


def build_training_command(
    backend: str,
    cfg_file: Path,
    epochs: int,
    batch_size: int,
    output_dir: Path,
    seed: int,
) -> list[str]:
    if backend == "openpcdet":
        return [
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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd = build_training_command(
        backend=args.backend,
        cfg_file=args.cfg_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "backend": args.backend,
        "data_root": str(args.data_root),
        "cfg_file": str(args.cfg_file),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "command": cmd,
        "dry_run": args.dry_run,
    }
    (args.output_dir / "train_plan.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(meta, indent=2))
        return

    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    print("\nReady-to-paste EXPERIMENTS.md Stage 2 row:")
    print(
        f"| `{args.output_dir.name}` | `PointPillars` ({args.backend}) | — | "
        "— | — | — | — | _TBD_ | Done |"
    )


if __name__ == "__main__":
    main()
