"""ONNX Runtime latency & throughput benchmarking with lazy optional dependency import."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np


def summarize_latencies_ms(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95 latency (ms) and throughput (FPS)."""
    if not latencies_ms:
        raise ValueError("latencies_ms must not be empty")
    ordered = sorted(float(x) for x in latencies_ms)
    n = len(ordered)
    mean_ms = sum(ordered) / n

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil((p / 100.0) * n) - 1))
        return ordered[idx]

    p50_ms = _pct(50.0)
    p95_ms = _pct(95.0)
    fps = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(fps, 2),
    }


def benchmark_onnx_model(
    model_path: Path,
    imgsz: int = 640,
    warmup: int = 5,
    runs: int = 30,
    provider: str = "auto",
) -> dict[str, Any]:
    """Benchmark an exported ONNX detector model using ONNX Runtime."""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime not installed. Run: uv sync --extra train") from exc

    available = ort.get_available_providers()
    if provider == "auto":
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
    elif provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(model_path), providers=providers)
    active_provider = session.get_providers()[0]
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    dtype = np.float16 if "float16" in str(input_meta.type) else np.float32
    dummy = np.random.default_rng(42).random((1, 3, imgsz, imgsz), dtype=np.float32).astype(dtype)

    for _ in range(max(0, warmup)):
        session.run(None, {input_name: dummy})

    latencies_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = summarize_latencies_ms(latencies_ms)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    return {
        "model_path": str(model_path),
        "size_mb": size_mb,
        "imgsz": imgsz,
        "warmup": warmup,
        "runs": runs,
        "provider": active_provider,
        **stats,
    }
