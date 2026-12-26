"""Colab / Cloud GPU environment smoke test for AutoLoop Stage 1 (YOLO11/VLM) and Stage 2 (3D).

Usage on Google Colab:
    !python training/colab/00_env_smoke_test.py --output env_report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


def _estimate_colab_tier(gpu_name: str, vram_gb: float) -> str:
    upper = gpu_name.upper()
    if "A100" in upper or vram_gb >= 38:
        return "A100 (Heavy: 3D/VLM batch runs)"
    if "L4" in upper or vram_gb >= 20:
        return "L4 (Recommended: PointPillars + Qwen2.5-VL-7B 4-bit)"
    if "T4" in upper or vram_gb >= 14:
        return "T4 (Good: YOLO11s + Qwen2.5-VL-3B)"
    return "Local / Entry GPU (dev & light inference only)"


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def collect_env_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "free_disk_gb": round(shutil.disk_usage(Path.cwd()).free / (1024**3), 1),
        "cuda_available": False,
        "gpu_name": "none",
        "vram_gb": 0.0,
        "torch_version": None,
        "torch_cuda_version": None,
        "recommended_tier": "CPU only",
        "packages": {
            "torch": _has_module("torch"),
            "ultralytics": _has_module("ultralytics"),
            "onnx": _has_module("onnx"),
            "onnxruntime": _has_module("onnxruntime"),
            "transformers": _has_module("transformers"),
            "bitsandbytes": _has_module("bitsandbytes"),
            "spconv": _has_module("spconv"),
            "pcdet": _has_module("pcdet"),
            "mmdet3d": _has_module("mmdet3d"),
        },
        "stage_readiness": {},
    }

    if report["packages"]["torch"]:
        import torch

        report["torch_version"] = torch.__version__
        report["torch_cuda_version"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            report["gpu_name"] = props.name
            report["vram_gb"] = vram_gb
            report["recommended_tier"] = _estimate_colab_tier(props.name, vram_gb)

    pkgs = report["packages"]
    report["stage_readiness"] = {
        "stage1_yolo11_onnx": bool(
            report["cuda_available"] and pkgs["ultralytics"] and pkgs["onnxruntime"]
        ),
        "stage1_vlm_critic": bool(report["cuda_available"] and pkgs["transformers"]),
        "stage2_openpcdet_3d": bool(
            report["cuda_available"] and pkgs["spconv"] and pkgs["pcdet"]
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoLoop Colab/GPU environment smoke test")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = collect_env_report()
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
