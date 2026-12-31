# AutoLoop Data Engine

![Version](https://img.shields.io/badge/version-v0.2.0-0EA5E9)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![License](https://img.shields.io/badge/license-MIT-16A34A)
![SemVer](https://img.shields.io/badge/SemVer-2.0.0-0F172A)
![Changelog](https://img.shields.io/badge/changelog-Keep%20a%20Changelog-F59E0B)

> **Closed-Loop Multimodal Data Engine for Autonomous Perception** — *2D + VLM → 3D LiDAR–Camera*

AutoLoop is an end-to-end, config-driven **Data-Centric ↔ Model-Centric** pipeline built on public autonomous driving data (**KITTI Tracking** + **nuScenes v1.0-mini** OOD stress test). Instead of labeling every frame blindly, AutoLoop automatically mines the hardest 15–20% failure cases using **uncertainty**, **LiDAR depth consistency**, and a **gated VLM critic**, routes them to a fast **Review-by-Exception** tool, retrains the student detector across Active Learning rounds, validates slice-based regression gates, and benchmarks **ONNX FP16/INT8** deployment.

---

## Architecture Overview

```mermaid
flowchart LR
    DATA["KITTI Tracking<br/>21 seqs · 2D + LiDAR + Calib + OxTS"] --> SPLIT["Frozen Sequence Split<br/>Pool (13) · Val (4) · Golden Test (4)"]
    SPLIT --> STU["1. Student Pre-label<br/>Stage 1: YOLO11s<br/>Stage 2: + PointPillars 3D"]
    STU --> F1["2A. Cheap Local Gate (0 CU)<br/>Entropy + LiDAR Depth / Auto-QC<br/>Filters ~70% easy frames"]
    F1 -->|"Top 30% suspicious"| F2["2B. VLM Critic (Colab)<br/>Qwen2.5-VL-3B / 7B-4bit<br/>Cross-Modal Disagreement"]
    F2 -->|"Top 15% hardest"| TOOL["3. Review Tool (Local)<br/>FastAPI + React/Three.js<br/>ROI Multi-Frame + Multi-Sweep"]
    TOOL -->|"Gold GT + Replay"| TRAIN["4. Fine-Tune Loop (Colab)<br/>Active Learning vs Random Baseline"]
    TRAIN --> EVAL["5. Slice Eval & ONNX Gate<br/>Easy/Mod/Hard/Far/Occl + OOD<br/>ONNX FP32/FP16/INT8"]
    EVAL -->|"Pass Regression Gate"| STU
```

---

## Quickstart (Local — CPU / 4 GB GPU, 0 Colab CU)

```bash
# 1. Install core + dev dependencies with uv
uv sync --extra dev
# Dual-boot Windows/Ubuntu on shared NTFS? Isolate OS venvs to avoid wiping CUDA packages:
#   Windows PowerShell: $env:UV_PROJECT_ENVIRONMENT=".venv-win"; uv sync --extra dev
#   Ubuntu bash:        export UV_PROJECT_ENVIRONMENT=.venv-linux && uv sync --extra dev

# 2. Check version & environment, configs, SHA-256 fingerprints, GPU & dataset status
uv run autoloop version
uv run autoloop doctor

# 3. Validate strictly disjoint sequence-level split (13 / 4 / 4)
uv run autoloop split

# 4. Run offline synthetic end-to-end smoke test (geometry + slices + Auto-QC + JSONL logs)
uv run autoloop demo-synthetic

# 5. Run lint & unit test suite
uv run ruff check src tests
uv run pytest -v
```

Every `autoloop` command automatically emits:
- Structured JSONL execution log: `logs/runs/<run_id>.jsonl`
- Reproducible audit manifest (Git SHA, dirty flag, config SHA-256, metrics): `logs/manifests/<run_id>.json`

---

### Cloud Compute (Colab L4 — 24 GB)

| Notebook | Purpose | Recommended GPU | Open in Colab |
| :--- | :--- | :---: | :---: |
| [`01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb`](notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb) | `Qwen2.5-VL-7B` 4-bit Critic (`DontCare`-masked) + `YOLO11l @ 1280px` (`batch=4`) Night/Rain + `nuScenes` OOD + ONNX GPU | L4 24GB *(cost-efficient, no A100)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hoangkhiem3523/autoloop-data-engine/blob/main/notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb) |
| [`02_colab_stage2_pointpillars_3d.ipynb`](notebooks/02_colab_stage2_pointpillars_3d.ipynb) | Stage 2 3D LiDAR `PointPillars` (`OpenPCDet` / `MMDet3D` Plan B) + `evaluate-3d` + `mine-3d` | L4 24GB *(cost-efficient, no A100)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hoangkhiem3523/autoloop-data-engine/blob/main/notebooks/02_colab_stage2_pointpillars_3d.ipynb) |

> **Private Repo Note:** If running on Colab against a private GitHub repo, add `GH_TOKEN` in Colab Secrets (sidebar key icon); Cell 2 uses it strictly in memory for `git clone` without printing it.

---

## Two-Stage Roadmap (8 Weeks · 2–3h/Evening)

- **Stage 1 (Weeks 1–4) — Multimodal 2D + LiDAR-Depth + VLM Closed-Loop MVP**
  - Week 1: KITTI Tracking setup, verified 3D↔2D geometry, frozen sequence split, Auto-QC, Seed `YOLO11s`.
  - Week 2: Two-stage mining (local uncertainty + LiDAR depth → gated `Qwen2.5-VL` critic) + temporal diversity.
  - Week 3: Fast Review-by-Exception web tool + 3 Active Learning rounds vs. Random baseline.
  - Week 4: ONNX FP32/FP16/INT8 benchmark, slice regression gate, `nuScenes` Night/Rain OOD test, live demo.
- **Stage 2 (Weeks 5–8) — 3D LiDAR–Camera Closed-Loop & Multi-Frame Engine**
  - Week 5: Colab `spconv-cu124` + `OpenPCDet` smoke test & 3D Seed `PointPillars`.
  - Week 6: 3D↔2D Cross-Modal Critic + temporal track Auto-QC (ID-switch / teleport / size jitter).
  - Week 7: ROI-only WebGL scissor rendering + Track-Local Multi-Sweep + performance trace benchmarks.
  - Week 8: 3 Active Learning 3D rounds vs. Random baseline + engineering trade-offs report.

See [`docs/master_plan.md`](docs/master_plan.md) for full weekly exit criteria and CU budget.

---

## Experiment Results (Single Source of Truth)

All numbers are tracked exclusively in [`EXPERIMENTS.md`](EXPERIMENTS.md). No simulated or placeholder metrics are ever committed.

| Stage | Experiment | Status |
| :--- | :--- | :---: |
| Stage 1 | Seed `YOLO11s` (10% `train_pool`, RTX 3050) | Done (`golden_test` `0.6303`) |
| Stage 1 | AL R2/R3 vs Random R2/R3 (20%/30%, `0 CU`) | Done (`r2_al` champ `0.6479`; R3 gate caught regression) |
| Stage 1 | ONNX FP32 / INT8 Dyn Latency & mAP (`CPU`) | Done (`FP32` `0.6432` @ `50.77 ms` / `INT8` `9.33 MB` @ `101.20 ms`) |
| Stage 1 | OOD Stress Test (`nuScenes` Day / Night / Rain) | Done (`r2_al` Day `0.3517` → Night `0.0040`) |
| Stage 1.5 | 4D Offboard RTS + Multi-Sweep (21/21 seqs, `840` tracks) | Done (`59.83%` sparse rescue, `4.01×`, jitter `-90.9%`) |
| Stage 2 | `PointPillars` 3D AL Rounds 1–3 vs Random | Pending |

### Current Project Snapshot (Single Source for New Sessions)

| Area | State | Key Reference |
| :--- | :---: | :--- |
| **Stage 1 (`v0.2.0`)** | Done (`0 CU` local RTX 3050) | `EXPERIMENTS.md` (`r2_al` `0.6479`, ONNX FP32 `50.77 ms`, `nuScenes` Night `0.0040`, 21-seq 4D `59.83%`) |
| **Stage 1.1 (`ADR-011`)** | Code / Tests / Notebook Ready *(Colab L4 Pending)* | `docs/qc_guideline.md`, `domain_adapt.py`, `vlm_critic.py`, `01_colab_stage1_1_*.ipynb` |
| **Stage 2 (`ADR-012`)** | Code / Tests / Notebook Ready *(Colab L4 Pending)* | `eval_3d.py`, `critic_3d.py`, `kitti3d_export.py`, `pointpillars.py`, `02_colab_stage2_*.ipynb` |
| **Decisions & Tests** | `ADR-001`–`ADR-013` · `101` pytest passing | `DECISIONS.md`, `docs/logs/dev_log.md`, `.github/workflows/ci.yml` |

### Stage 1 `v0.2.0` Highlights
- **Active Learning Gain (`0 CU`, local RTX 3050):** `r2_al` (20% pool, 911 frames) leads `golden_test` at **`0.6479` mAP@50**, outperforming Random R2 on `easy` (`+0.0176`), `small` (`+0.0200`), `far` (`+0.0061`), and scarce `cyclist` (`+0.0243`). Round 3 regressions were caught automatically by the Decision Engine (`ROLLBACK` on `r3_al`).
- **Deployment & OOD Reality Check:** ONNX FP32 hits **`0.6432` mAP@50 @ `50.77 ms` CPU** (Dynamic INT8 shrinks `3.87×` to `9.33 MB` but runs `~2×` slower on CPU). On `nuScenes v1.0-mini`, `r2_al` jumps **`+0.0900`** on Day (`0.3517`) but collapses at Night (`0.0040`, `-98.9%`).
- **4D Offboard & SEA Gap Audit:** Full `21/21` KITTI Tracking OxTS world-frame RTS + `±2` multi-sweep rescued **`59.83%`** sparse tracks (`4.01×` density, jitter `-90.9%`). Audited `visaitech/vehicle-mixed-traffic-detection` (`57.04%` two-wheeler vs KITTI `4.40%`).
- **Control Tower Workbench (Views `01`–`09`):** Live Industrial Technical Light UI (`DESIGN.md`) covering Dataset/Split, Auto-QC, Mining Queue, Run Ledger, Stage 1 Playbook, Review Gate, AL Curve + ONNX + OOD Eval, Decision Agent, and 4D & Domain Gap.

---

## Zero-Leak & Reproducibility Policy

1. **Strict Public Data Only:** Only public datasets (`KITTI Tracking`, `nuScenes v1.0-mini`) are used. No proprietary company data or code.
2. **Sequence-Level Split Lock:** `train_pool` (13 seqs), `val` (4 seqs), and `golden_test` (4 seqs) are strictly disjoint and validated by automated assertions and unit tests.
3. **Config-Driven & Fingerprinted:** All thresholds live in `configs/*.yaml`; every run embeds exact SHA-256 digests in its `RunManifest`.
4. **No Unverified Artifacts in Git:** Datasets, weights, `.onnx`, `.bin`, `.zip`, and runtime logs are excluded via `.gitignore`.

---

## Repository Structure

```text
autoloop-data-engine/
├── .github/workflows/ci.yml      # Ruff + Pytest + synthetic CLI smoke test
├── configs/                      # Frozen YAML configs (dataset, active_learning, decision_policy, logging)
├── docs/
│   ├── logs/                     # Daily dev log & red-team audit ledger (red_team_audit.md)
│   ├── research/                 # Chinese AD SOTA & SEA motorbike strategy
│   ├── data_contract.md          # Canonical schemas, Auto-QC catalog & Stage 2 JSON contract
│   ├── master_plan.md            # 8-week roadmap & exit criteria
│   └── qc_guideline.md           # Canonical human + VLM QC guideline (v1.0)
├── logs/                         # Runtime JSONL logs & RunManifest JSONs (gitignored)
├── notebooks/                    # Turnkey Colab L4 (24 GB) notebooks (Stage 1.1 VLM/Night-Rain, Stage 2 PointPillars 3D)
├── scripts/
│   └── bump_version.py           # SemVer sync checker & automated bump tool
├── src/autoloop/
│   ├── cli.py                    # Typer CLI (eda, export-yolo, mine, predict-yolo, build-round, evaluate, benchmark-onnx, eval-nuscenes-ood, offboard-4d, download-nuscenes, eda-nuscenes, sea-catalog, decide, prepare-night-rain, export-kitti3d, evaluate-3d, mine-3d, ui)
│   ├── config.py                 # Pydantic validation + SHA-256 fingerprinting
│   ├── logging_utils.py          # JsonlFormatter + RunContext + RunManifest
│   ├── core/                     # schemas.py, geometry.py, splits.py
│   ├── data/                     # kitti_tracking.py, download_kitti.py, eda.py, yolo_export.py, round_builder.py, domain_adapt.py, kitti3d_export.py, nuscenes_adapter.py, sea_motorbike.py
│   ├── decision/                 # Autonomous Decision Engine (triage, next-action, release gate, audit ledger)
│   ├── eval/                     # slice_eval.py, eval_3d.py (rotated BEV/3D IoU), nuscenes_ood.py, yolo_infer.py, onnx_bench.py
│   ├── mining/                   # stage1_filter.py, vlm_critic.py (DontCare-masked), critic_3d.py, acquisition.py
│   ├── offboard/                 # track4d.py (OxTS world-frame RTS + Track-Local Multi-Sweep)
│   ├── qc/                       # rules.py (deterministic geometry & temporal QC rules)
│   ├── review/                   # store.py (append-only JSONL review ledger + 2D/3D/BEV/DontCare bundles)
│   ├── ui/                       # server.py + dashboard.html (Control Tower views 01-09 + BEV 3D canvas)
│   └── models/                   # base.py, pointpillars.py (lazy OpenPCDet / MMDet3D adapters)
├── .agents/skills/autoloop-decider/  # Persistent workspace decision skill & charter
├── AGENTS.md                     # Repository-level governance rules
├── tests/                        # Pytest suite (101 tests across geometry, splits, QC, mining, review, eval, 3D, 4D, nuScenes/SEA, decision agent, red-team)
├── training/colab/               # Scripts 00-05 (env smoke, YOLO11, VLM critic, ONNX, PointPillars smoke & train)
├── CHANGELOG.md                  # Keep a Changelog 1.1.0 release history
├── CONTRIBUTING.md               # Branching, Conventional Commits, PR & release checklist
├── DECISIONS.md                  # Architecture Decision Records (ADR-001 -> ADR-013)
├── DESIGN.md                     # Industrial Technical Light UI spec & anti-slop ban list
├── EXPERIMENTS.md                # Single Source of Truth experiment log
├── LICENSE                       # MIT License
├── SECURITY.md                   # Public-data-only & zero-leak policy
└── pyproject.toml                # PEP 621 packaging & uv config
```
