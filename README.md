# AutoLoop Data Engine

**Model-Agnostic Cross-Modal Perception Data Curation, Auto-QC & Slice Gate** *(2D + LiDAR-Depth + Gated VLM)*

AutoLoop focuses strictly on the algorithmic core that cuts perception labeling cost and prevents silent regressions before deployment — **no training loop, no Web UI, no 3D/4D bloat** *(full legacy `v0.2` repository including UI, fine-tuning, ONNX, `nuScenes`, 4D Offboard, and Stage 2 3D is archived on git branch `archive/v0.2-full`)*.

## What It Solves

1. **Sequence-Locked Anti-Leak Split & Auto-QC (`0` GPU):** Disjoint KITTI Tracking split (`13 train_pool / 4 val / 4 golden_test`) plus geometric/temporal QC rules (3D→2D near-plane clipped projection IoU, central-core LiDAR depth IQR, empty LiDAR boxes, teleport/size jitter, duplicate `track_id`).
2. **Cross-Modal Failure Mining (`2D + LiDAR Corridor + Gated VLM`):**
   - VRU-weighted **summed binary Shannon entropy** over candidate detections.
   - Cross-modal **LiDAR anomaly** on operating detections (`conf >= 0.20`, calibrated on `val`) + unexplained BEV cells inside the **`cam_rect` lateral driving corridor (`|x_cam| <= 4.5 m`**, equivalent to `|y_velo| <= 4.5 m`).
   - Top-30% gated **VLM Critic** (`Qwen2.5-VL`, `DontCare`-masked, native pixel mode) saving `70%` VLM compute.
   - **Strict temporal stride** (`min_stride = 5` frames, zero adjacent-frame violations).
3. **Model-Agnostic Slice & Per-Class Regression Gate:** Evaluates any 2D predictions JSON (`ADR-007` `DontCare` IoA / `Person` IoU masking) across `easy / moderate / hard / occluded / truncated / far / small`, fails closed on `easy` drop or per-class collapse, and benchmarks mining strategies via **Error Recall@10%/20%**, **Lift vs Random**, and **Micro Box-level Risk–Coverage** (`Precision ≥ 95%`, `Recall`, `F1`).

## Key Verified Results (`4,099` Unseen `train_pool` Frames, `val`-Locked `conf = 0.20`)

See [`EXPERIMENTS.md`](EXPERIMENTS.md) for full tables and honest limitations:

- **`2D Summed Entropy`:** `Err@10% = 29.62%` (**`2.96×` Random**), `Err@20% = 51.19%` (`2.56×`), `CritFN@10% = 31.65%` (`3.17×`).
- **`2D + Fixed LiDAR Corridor`:** On the `1,252` hard VLM-evaluated subset, outperforms `2D only` on `Err@10%` (`18.75%` vs `18.05%`), `Err@20%` (`35.53%` vs `35.10%`), and `CritFN@10%` (`29.82%` vs `25.99%`).
- **Risk–Coverage (fixed `conf = 0.20`):** Auto-approves **`40%` (`1,640 / 4,099`)** of unseen frames at **Micro Box Precision `95.17–95.48%`**, **Box Recall `88.11–89.06%`**, **Box F1 `91.51–92.16%`** (vs `89.97%` baseline precision).
- **Zero-Shot VLM-7B (4-bit) Caveat:** Precomputed `vlm_critic_7b.jsonl` adds box noise at `w_vlm = 0.30` (`Err@10%` drops `29.02% → 26.42%`), while boosting `CritFN@20%` (`48.91% → 50.74%`).

## Quickstart

```bash
uv sync --extra dev          # optional frozen YOLO inference: --extra infer
uv run ruff check src tests
uv run pytest -v
```

### 7 CLI Commands

```bash
uv run autoloop doctor
uv run autoloop download-kitti --dry-run
uv run autoloop eda
uv run autoloop qc --sequences 0000,0001
uv run autoloop predict-yolo --weights <best.pt> --split val --output logs/runs/val_preds.json
uv run autoloop mine --stage1-inputs <pool_preds.json> --vlm-jsonl logs/runs/vlm_critic_7b.jsonl --prev-manifest <seed_manifest.json> --target-k 456
uv run autoloop evaluate --mode slice --predictions <preds.json> --split golden_test --baseline-report <base.json>
uv run autoloop evaluate --mode mining-ablation --stage1-gate logs/runs/stage1_gate_fixed.json --vlm-jsonl logs/runs/vlm_critic_7b.jsonl --exclude-manifest <seed_manifest.json>
```

## Structure

```text
├── configs/                # dataset.yaml, active_learning.yaml, logging.yaml
├── docs/                   # data_contract.md, qc_guideline.md
├── src/autoloop/
│   ├── core/               # schemas.py, geometry.py, splits.py
│   ├── data/               # kitti_tracking.py, eda.py, download_kitti.py
│   ├── qc/                 # rules.py (deterministic geometry & temporal QC)
│   ├── mining/             # stage1_filter.py, vlm_critic.py, acquisition.py
│   ├── eval/               # slice_eval.py, yolo_infer.py
│   ├── cli.py              # 7-command Typer CLI
│   ├── config.py           # Pydantic validation + SHA-256 fingerprinting
│   └── logging_utils.py    # JSONL logger + RunManifest
├── tests/                  # 36 unit & regression tests
└── training/colab/         # 02_run_vlm_critic.py (frozen Qwen2.5-VL runner)
```

## License

MIT — public research data only (`KITTI Tracking`). Never commit datasets, weights, or `logs/`.
