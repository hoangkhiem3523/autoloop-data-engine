# AutoLoop Data Engine (`v2.1` — `RaySym-4D` 3D Research)

**Zero-Retraining Offboard Occlusion Recovery, 4D Track Refinement & CVAT 3D Tooling for Frozen LiDAR Detectors**

AutoLoop investigates **physically grounded, zero-retraining offboard 3D occlusion recovery** directly on **real frozen pretrained `PointPillars` outputs** (`zhulf0804/PointPillars`, MIT) over **strictly zero-leakage KITTI Tracking sequences** — with native **CVAT Datumaro 3D 1.0 (`cuboid_3d` + `track_id`)** export.

*(Prior snapshots are archived safely on git branches `archive/v1.0-2d-curation` and `archive/v0.2-full`.)*

## Research Synthesis (`RaySym-4D`)

Combines four industry & academic principles into one zero-retraining offboard loop:

1. **Spherical Active-Beam LiDAR Ray-Carving (`prelabel/ray_carving.py` — Tesla / Huawei `GOD`):** Distinguishes *true occlusion shadows* from *verified free space* using only active `(elevation, azimuth)` bins with real laser returns; rejects sub-threshold ghosts and ray-gates mirrored points.
2. **Dual-Threshold Bidirectional World-ENU Linking (`prelabel/raysym_4d.py` — `CTRL` / `DetZero`):** Links high-confidence anchors (`score >= 0.40`) and ray-verified sub-threshold proposals (`0.06 <= score < 0.40`, `shadow_ratio >= 0.18`), handling both *Type-A* occlusion gaps and *Type-B* persistent partial-occlusion tracks.
3. **Canonical Velocity De-Smearing + Gated Bilateral Symmetry (`BtcDet`):** Warps neighboring sweeps `[t-8..t+8]` into object-canonical coordinates (preserving real reflectance intensity) and mirrors `lz → -lz` **only** for cars with reliable heading and `>= 75%` lateral occlusion asymmetry — strictly clipped against free space.
4. **Counterfactual Frozen-Detector Re-Query (`models/pointpillars_kitti.py`):** Exact `strict=True` pure-PyTorch port of `PointPillars` (`fp16 autocast`, `< 460 MB` VRAM on RTX 3050 Laptop) re-queries densified occluded candidates with rank-preserving score calibration.

## Key Real-Detector Results (Zero Synthetic Noise, Zero Train Overlap)

Official `avg-kitti/devkit_object.zip` mapping proves only **6 / 21** KITTI Tracking sequences have **0.0% overlap** with `PointPillars`'s training set (`research_val`: `0004, 0017` | locked unseen `research_test`: `0002, 0007, 0009, 0015`). Full tables & honest analysis live in [`EXPERIMENTS.md`](EXPERIMENTS.md):

- **vs. Frozen Single-Frame `PointPillars` (`raw_high` on unseen `research_test`, `2,212` fr):** `raysym_full` delivers **`Car 3D AP@0.7: 0.7008 → 0.7146` (`+0.0138`)**, **`Car BEV AP@0.7: 0.8029 → 0.8227` (`+0.0198`)**, **`Occ BEV AP@0.7: 0.7178 → 0.7471` (`+0.0293`)**, **`Occ Recall: 79.61% → 84.35%`**, and **`H.Occ Recall: 68.28% → 75.58%` (`+7.30%`)**.
- **Ablation Proof (Monotonic Gains on Unseen `test`):** `ego_only_requery` (`0.7109 / 0.8169`) → `+ Ray-Carving + De-Smear` (`0.7127 / 0.8206`, **`1,849` ghosts rejected**, `-28.6%` re-query candidates) → **`+ Gated Symmetry` (`0.7146 / 0.8227`, `H.Occ R +2.07%`)**.
- **Honest Finding vs. Classical `ctrl_rts`:** On unseen `research_test`, simple World-ENU `ctrl_rts` (`0.7207` `3D AP`, `0.8336` `BEV AP`, `0.8940` `F1`, `9.7s` CPU-only) **outperformed frozen single-frame re-query**, revealing both `Type-B` static-clutter FPs and single-sweep-to-multi-sweep domain shift — pointing directly toward learned multi-sweep track refinement (`DetZero` / `LabelFormer`) as the next step.

## Quickstart

```bash
uv sync --extra dev --extra research   # torch required only for predict-3d / ablate-raysym4d
uv run ruff check src tests
uv run pytest -v
```

### CLI Commands

```bash
uv run autoloop doctor
uv run autoloop download-kitti --dry-run
uv run autoloop eda
uv run autoloop qc --sequences 0000,0001
uv run autoloop predict-3d --checkpoint data/pretrained/pointpillars_epoch_160.pth --sequences 0002,0004,0007,0009,0015,0017
uv run autoloop ablate-raysym4d --raw-preds logs/runs/pointpillars_raw_6seq.json --split test --output logs/runs/raysym4d_ablation_test.json
uv run autoloop refine-3d --input <prelabel.txt|default.json> --pointcloud-dir <velodyne_or_pcd_dir> --calib <calib.txt> --oxts <oxts.txt> --seq-id 0002 --output-dir logs/runs/cvat_export
uv run autoloop evaluate-3d --predictions <preds_3d.json> --split golden_test --baseline-report <base.json>
```

## Structure

```text
├── configs/                # dataset.yaml, prelabel_3d.yaml, logging.yaml
├── docs/                   # data_contract.md, qc_guideline.md
├── src/autoloop/
│   ├── core/               # schemas.py, geometry.py (3D/BEV IoU & cam<->velo), splits.py
│   ├── data/               # kitti_tracking.py, cvat_3d.py (Datumaro 3D & .pcd), eda.py, download_kitti.py
│   ├── models/             # pointpillars_kitti.py (strict=True pure-PyTorch PointPillars wrapper)
│   ├── prelabel/           # ray_carving.py, raysym_4d.py, refiner_4d.py, triage_3d.py
│   ├── qc/                 # rules.py (deterministic 3D/temporal QC)
│   ├── eval/               # eval_3d.py (3D/BEV slice mAP, gate & RaySym-4D ablation harness)
│   ├── cli.py              # Typer CLI
│   ├── config.py           # Pydantic validation + SHA-256 fingerprinting
│   └── logging_utils.py    # JSONL logger + RunManifest
└── tests/                  # Offline unit & regression tests
```

## Future Work (Post-`v2.1.0`)

`v2.1.0` intentionally closes at the **Zero-Training / Geometry & Classical 4D Tracking** milestone to keep scope lean and leakage-free:

- **Why `v2.1.0` Closes Here (`ctrl_rts` > `raysym_full`):** On unseen `research_test` (`2,212` fr), classical World-ENU `ctrl_rts` (`Car 3D AP@0.7 = 0.7207`, `BEV AP = 0.8336`, `BEV@0.5 F1 = 0.8940`, `9.7s` CPU) outperformed zero-retraining counterfactual re-query `raysym_full` (`0.7146` `3D AP`, `0.8227` `BEV AP`, `0.8651` `F1`) due to `Type-B` static-clutter false positives (`506`) and single-sweep-to-multi-sweep domain shift in frozen 1-sweep `PointPillars`. Meanwhile, only `459` zero-leakage calibration frames (`0004, 0017`) exist outside locked `research_test`, making learned refiner training on this KITTI checkpoint under-determined without out-of-fold detector retraining.
- **Phase 2 Direction (`nuScenes` + Learned Multi-Sweep Refiner):** Benchmark on **360° `nuScenes val` (`150` strictly unseen scenes = `6,019` keyframes + `20Hz` intermediate sweeps)** with frozen pretrained **`CenterPoint` / `TransFusion-L`**, using a scene-disjoint `100 / 20 / 30` split to train an object-centric multi-sweep track refiner (`DetZero` / `LabelFormer`-style) with zero sensor domain shift and zero base-detector retraining.

## License

MIT — public research data only (`KITTI Tracking`). Never commit datasets, checkpoints (`.pth`), point clouds, or `logs/`.
