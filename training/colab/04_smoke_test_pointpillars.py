"""15-minute Colab L4 preflight smoke test for Stage 2 PointPillars environment.

Checks CUDA/VRAM, ``spconv``, ``pcdet`` (OpenPCDet primary), ``mmdet3d`` (Plan B fallback),
and executes a lightweight Pillar scatter + 2D Conv sanity check without downloading datasets.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _run_pillar_scatter_sanity() -> dict[str, Any]:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return {"ok": False, "reason": "torch not installed"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Synthetic BEV pseudo-image (batch=1, C=64, H=128, W=128) mimicking PointPillars scatter
    x = torch.zeros((1, 64, 128, 128), device=device)
    x[:, :, 60:68, 60:68] = torch.randn((1, 64, 8, 8), device=device)
    backbone = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
    ).to(device)
    y = backbone(x)
    return {
        "ok": tuple(y.shape) == (1, 64, 64, 64),
        "device": device,
        "output_shape": list(y.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 PointPillars environment smoke test")
    parser.add_argument("--output", type=Path, default=Path("pointpillars_env_report.json"))
    args = parser.parse_args()

    cuda_ok = False
    gpu_name = "none"
    vram_gb = 0.0
    if _has_module("torch"):
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    has_spconv = _has_module("spconv")
    has_pcdet = _has_module("pcdet")
    has_mmdet3d = _has_module("mmdet3d")

    if has_pcdet and has_spconv:
        recommended = "openpcdet"
    elif has_mmdet3d:
        recommended = "mmdet3d"
    else:
        recommended = "install_openpcdet_or_mmdet3d_on_colab_l4"

    report = {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "packages": {
            "spconv": has_spconv,
            "pcdet": has_pcdet,
            "mmdet3d": has_mmdet3d,
        },
        "recommended_backend": recommended,
        "pillar_scatter_sanity": _run_pillar_scatter_sanity(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
