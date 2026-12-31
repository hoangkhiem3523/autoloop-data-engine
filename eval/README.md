# Evaluation & Benchmarking

Core implementation lives under `src/autoloop/eval/`:
- `slice_eval.py` — exact AP@50 overall and per-slice (`easy`, `moderate`, `hard`, `occluded`, `truncated`, `far`, `small`) + `ADR-007` ignore masking + regression gate (`autoloop evaluate`).
- `eval_3d.py` — pure-NumPy rotated BEV / 3D IoU (Sutherland-Hodgman, CCW normalized) + fail-closed 3D regression gate (`autoloop evaluate-3d`).
- `nuscenes_ood.py` — zero-devkit `nuScenes v1.0-mini` `CAM_FRONT` Day/Night/Night_AfterRain OOD evaluator (`autoloop eval-nuscenes-ood`).
- `yolo_infer.py` — batched YOLO/ONNX inference emitting `eval` or `mine` JSON (`autoloop predict-yolo`).
- `onnx_bench.py` — ONNX Runtime latency (`mean/p50/p95 ms`) and FPS benchmarking (`autoloop benchmark-onnx`).
- `training/colab/03_export_and_bench_onnx.py` — FP32/FP16/INT8 ONNX export & benchmark: latency/FPS measured in `onnxruntime`, accuracy scored strictly by `slice_eval.py` (`ADR-007` ignore masking) at matching training resolution (`640px` / `1280px`).
