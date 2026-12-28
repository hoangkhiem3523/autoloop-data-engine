"""Reproducible Google Colab T4 trainer for AutoLoop Stage 1 Seed YOLO11s.

Example usage on Colab:
    !python training/colab/01_train_yolo11_seed.py \
        --data-yaml /content/yolo_seed10/data.yaml \
        --model yolo11s.pt --epochs 30 --imgsz 1280 --batch 16 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _extract_metrics(results: Any, names: dict[int, str]) -> dict[str, Any]:
    box = results.box
    per_class_ap50: dict[str, float] = {}
    if getattr(box, "ap50", None) is not None and getattr(box, "ap_class_index", None) is not None:
        for idx, val in zip(box.ap_class_index, box.ap50, strict=False):
            cls_name = names.get(int(idx), str(int(idx)))
            per_class_ap50[cls_name] = round(float(val), 4)
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class_ap50": per_class_ap50,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Stage 1 Seed YOLO11s")
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--lr0", type=float, default=0.005)
    parser.add_argument("--project", type=str, default="runs/seed_yolo11s")
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--metrics-out", type=Path, default=Path("seed_metrics.json"))
    args = parser.parse_args()

    from ultralytics import YOLO  # imported lazily so local CPU repo stays lightweight

    project_dir = Path(args.project).resolve()
    model = YOLO(args.model)
    train_res = model.train(
        data=str(args.data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        patience=args.patience,
        cos_lr=args.cos_lr,
        lr0=args.lr0,
        project=str(project_dir),
        name=args.name,
        deterministic=True,
    )

    save_dir = Path(getattr(train_res, "save_dir", project_dir / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt)) if best_pt.is_file() else model

    val_res = eval_model.val(data=str(args.data_yaml), split="val", imgsz=args.imgsz)
    test_res = eval_model.val(data=str(args.data_yaml), split="test", imgsz=args.imgsz)

    names = getattr(eval_model, "names", {})
    payload = {
        "model": args.model,
        "save_dir": str(save_dir),
        "best_weights": str(best_pt),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "patience": args.patience,
        "cos_lr": args.cos_lr,
        "lr0": args.lr0,
        "val": _extract_metrics(val_res, names),
        "golden_test": _extract_metrics(test_res, names),
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    print("\nReady-to-paste EXPERIMENTS.md row:")
    print(
        f"| seed_yolo11s | Seed `{args.model}` | 10% | {payload['val']['mAP50']:.4f} | "
        f"{payload['golden_test']['mAP50']:.4f} | — | — | 0% | _TBD_ | Done |"
    )


if __name__ == "__main__":
    main()
