# Evaluation & Benchmarking

Core implementation lives under `src/autoloop/eval/`:
- `slice_eval.py` — exact AP@50 overall and per-slice (`easy`, `moderate`, `hard`, `occluded`, `truncated`, `far`, `small`) + regression gate (`autoloop evaluate`).
- `onnx_bench.py` — ONNX Runtime latency (`mean/p50/p95 ms`) and FPS benchmarking (`autoloop benchmark-onnx`).
- `training/colab/03_export_and_bench_onnx.py` — FP32/FP16/INT8 export & Golden Test delta script.
