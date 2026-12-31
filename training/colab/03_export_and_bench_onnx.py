"""Export YOLO11 weights to ONNX FP32/FP16/INT8 and benchmark latency vs mAP50.

Example usage on Google Colab or local GPU:
    python training/colab/03_export_and_bench_onnx.py \
        --weights runs/seed_yolo11s/train/weights/best.pt \
        --data-yaml /content/yolo_seed10/data.yaml \
        --imgsz 640 --output-dir runs/onnx_bench
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Allow standalone execution from repo root or Colab
_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _evaluate_onnx_adr007(
    onnx_path: Path,
    root_dir: Path,
    config_dir: Path,
    imgsz: int,
    conf: float = 0.05,
    iou: float = 0.60,
) -> dict[str, Any]:
    """Score exported ONNX using canonical AutoLoop slice_eval.py (ADR-007 ignore masking)."""
    from autoloop.config import load_project_config
    from autoloop.core.schemas import Box2D
    from autoloop.eval.slice_eval import evaluate_predictions_by_slice
    from autoloop.eval.yolo_infer import run_yolo_inference_on_split
    from autoloop.models.base import Detection2D

    cfg, sha_map = load_project_config(config_dir)
    raw_preds = run_yolo_inference_on_split(
        weights_path=onnx_path,
        root_dir=root_dir,
        dataset_cfg=cfg.dataset,
        split="golden_test",
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        output_format="eval",
    )
    preds_map: dict[tuple[str, int], list[Detection2D]] = {}
    for entry in raw_preds:
        key = (str(entry["seq_id"]), int(entry["frame_id"]))
        dets: list[Detection2D] = []
        for d in entry.get("detections", []):
            x1, y1, x2, y2 = (float(v) for v in d["box2d"])
            dets.append(
                Detection2D(
                    canonical_class=str(d["canonical_class"]),
                    score=float(d["score"]),
                    box2d=Box2D(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
        preds_map[key] = dets

    rep = evaluate_predictions_by_slice(
        root_dir=root_dir,
        predictions=preds_map,
        dataset_cfg=cfg.dataset,
        split="golden_test",
        dataset_config_sha256=sha_map["dataset"],
    )
    return {
        "golden_test_mAP50": round(float(rep["overall"]["mAP50"]), 4),
        "eval_protocol": "slice_eval_adr007",
        "slices_mAP50": {
            k: round(float(rep["slices"][k]["mAP50"]), 4)
            for k in ("easy", "moderate", "hard", "occluded", "far", "small")
            if k in rep["slices"]
        },
    }


def compute_delta_vs_fp32(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anchor ``delta_mAP50_vs_fp32`` strictly to the successful FP32 variant."""
    fp32_map50: float | None = None
    for row in results:
        if row.get("precision") != "FP32" or row.get("status") == "failed":
            continue
        val = row.get("golden_test_mAP50")
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            fp32_map50 = float(val)
            break

    for row in results:
        if row.get("status") == "failed":
            continue
        val = row.get("golden_test_mAP50")
        if fp32_map50 is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            row["delta_mAP50_vs_fp32"] = None
        else:
            row["delta_mAP50_vs_fp32"] = round(float(val) - fp32_map50, 4)
    return results


def _bench_onnx_file(model_path: Path, imgsz: int, runs: int = 30) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(model_path), providers=providers)
    inp = sess.get_inputs()[0]
    dtype = np.float16 if "float16" in str(inp.type) else np.float32
    x = np.random.default_rng(42).random((1, 3, imgsz, imgsz), dtype=np.float32).astype(dtype)

    for _ in range(5):
        sess.run(None, {inp.name: x})

    lats: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        lats.append((time.perf_counter() - t0) * 1000.0)

    lats.sort()
    mean_ms = sum(lats) / len(lats)
    return {
        "model_path": str(model_path),
        "provider": sess.get_providers()[0],
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(lats[len(lats) // 2], 3),
        "p95_ms": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark YOLO11 ONNX variants")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--root-dir", type=Path, default=Path("data/kitti_tracking"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/onnx_bench"))
    parser.add_argument("--out-json", type=Path, default=Path("onnx_bench.json"))
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    has_cuda = bool(torch.cuda.is_available())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fp16_kwargs: dict[str, Any] = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "half": True,
        "simplify": True,
    }
    if has_cuda:
        fp16_kwargs["device"] = 0
    variants = [
        ("FP32", {"format": "onnx", "imgsz": args.imgsz, "simplify": True}),
        ("FP16", fp16_kwargs),
        (
            "INT8",
            {
                "format": "onnx",
                "imgsz": args.imgsz,
                "int8": True,
                "data": str(args.data_yaml),
                "simplify": True,
            },
        ),
    ]

    use_adr007 = (
        (args.root_dir / "training" / "label_02").is_dir()
        and (args.root_dir / "training" / "image_02").is_dir()
        and args.config_dir.is_dir()
    )

    results: list[dict[str, Any]] = []
    for precision, export_kwargs in variants:
        try:
            model = YOLO(str(args.weights))
            exported = Path(model.export(**export_kwargs))
            target = args.output_dir / f"{args.weights.stem}_{precision.lower()}.onnx"
            shutil.copy2(exported, target)

            if use_adr007:
                eval_info = _evaluate_onnx_adr007(
                    onnx_path=target,
                    root_dir=args.root_dir,
                    config_dir=args.config_dir,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                )
            else:
                eval_res = YOLO(str(target)).val(
                    data=str(args.data_yaml), split="test", imgsz=args.imgsz
                )
                eval_info = {
                    "golden_test_mAP50": round(float(eval_res.box.map50), 4),
                    "eval_protocol": "ultralytics_val_fallback",
                }
            bench = _bench_onnx_file(target, imgsz=args.imgsz, runs=args.runs)
            results.append(
                {
                    "precision": precision,
                    **eval_info,
                    "delta_mAP50_vs_fp32": None,
                    **bench,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "precision": precision,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    compute_delta_vs_fp32(results)

    payload = {"weights": str(args.weights), "imgsz": args.imgsz, "variants": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
