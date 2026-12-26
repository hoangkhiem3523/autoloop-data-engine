# Red-Team Adversarial Audit Ledger

Audit conducted by independent `adversarial-critic` subagent across `src/autoloop/`.
All findings (`RT-01`..`RT-25`) tracked with concrete remediation status and regression tests.

## Summary

| Severity | Total | Fixed | Acknowledged |
|---|---:|---:|---:|
| CRITICAL | 4 | 4 | 0 |
| HIGH | 9 | 9 | 0 |
| MEDIUM | 8 | 8 | 0 |
| LOW | 4 | 4 | 0 |
| **Total** | **25** | **25** | **0** |

## Findings

| ID | Severity | File(s) | Summary | Status | Regression Test |
|---|---|---|---|---|---|
| RT-01 | CRITICAL | `src/autoloop/data/nuscenes_adapter.py` | TarSlip / symlink / hardlink / prefix escape in `safe_extract_tar_gz` | FIXED (`is_relative_to`, link/dev/fifo block, `filter="data"`) | `test_rt01_safe_extract_blocks_symlink_and_prefix_escape` |
| RT-02 | CRITICAL | `src/autoloop/eval/slice_eval.py` | Slice AP50 penalized valid non-slice GT on shared frames as false positives | FIXED (`ignore_by_key` skips non-slice GT) | `test_rt02_rt13_slice_eval_ignores_non_slice_gt_and_fail_closed_gate` |
| RT-03 | CRITICAL | `src/autoloop/offboard/track4d.py` | RTS smoother & static/dynamic split ran in moving ego-camera frame (no OxTS compensation) | FIXED (OxTS SE(3) ENU world-frame RTS + round-trip back to cam_rect) | `test_rt03_oxts_roundtrip_and_static_parked_car_world_frame` |
| RT-04 | CRITICAL | `src/autoloop/ui/server.py` | Unbounded/negative `Content-Length` DoS on `POST /api/review/decision` | FIXED (`_is_ascii_digits` + strict `1..1_048_576` cap) | `test_rt04_rt05_rt06_server_security_guards` |
| RT-05 | HIGH | `src/autoloop/ui/server.py`, `dashboard.html` | Missing Host/Origin/CSRF/`Content-Type` checks on mutating local HTTP endpoint | FIXED (`Host` allowlist, `Origin` check, `X-AutoLoop-Token` CSRF meta tag) | `test_rt04_rt05_rt06_server_security_guards` |
| RT-06 | HIGH | `src/autoloop/ui/server.py` | Locked `val`/`golden_test` sequences reachable via Review Gate queue/frame/POST | FIXED (`train_pool` allowlist enforced on queue, frame, and POST) | `test_rt04_rt05_rt06_server_security_guards` |
| RT-07 | HIGH | `data/{eda,yolo_export,round_builder}.py` | Hardcoded `image_size` could mis-normalize sequences with differing PNG dimensions | FIXED (`resolve_sequence_image_size` reads real PNG dims per seq) | covered by export/EDA tests |
| RT-08 | HIGH | `src/autoloop/data/round_builder.py` | Non-cumulative review ledgers, rejected replay frames retained, `BoxOverrideItem` mismatch | FIXED (cumulative `review_round_ids`, `prev_train_set - rejected_keys`, handles `BoxOverrideItem` & dict) | `test_rt08_cumulative_override_and_rejected_replay_purge` |
| RT-09 | HIGH | `src/autoloop/mining/vlm_critic.py` | Ambiguous VLM prompt coordinate space and `auto` heuristic scaling risk | FIXED (explicit `[0, 1000]` in prompt, `qwen1000`/`pixel` modes retained) | `test_rt09_rt23_vlm_prompt_raw_decode_and_nan_conf` |
| RT-10 | HIGH | `src/autoloop/core/geometry.py` | `project_box3d_to_2d` dropped behind-camera corners instead of clipping cuboid edges | FIXED (clips all 12 cuboid edges to `z = min_z_m`) | `test_rt10_near_plane_edge_clipping` |
| RT-11 | HIGH | `src/autoloop/offboard/track4d.py` | Multi-sweep used raw unsmoothed boxes and skipped RTS parameter validation | FIXED (passes RTS-smoothed boxes + `z_cut`; validates `dt`, `meas_var`, `process_var`, monotonic `frames`, finite arrays) | `test_rt11_rt17_rts_validation_and_gap_aware_multisweep` |
| RT-12 | HIGH | `src/autoloop/data/download_kitti.py` | Parallel Range segment filenames collided when `--connections` changed | FIXED (scoped to `{dest.name}.{n_segs}x.{total_size}.part.{idx}`) | `test_rt12_parallel_part_paths_include_connection_count` |
| RT-13 | HIGH | `src/autoloop/eval/slice_eval.py` | Out-of-split predictions skewed `overall`; regression gate passed on mismatched/empty reports | FIXED (filters `split_preds` to `used_seqs`; fail-closed gate checks) | `test_rt02_rt13_slice_eval_ignores_non_slice_gt_and_fail_closed_gate` |
| RT-14 | MEDIUM | `mining/acquisition.py`, `core/splits.py` | Missing `train_pool` allowlist and strip checks / unseeded `chosen_by_seq` | FIXED | covered by `test_mining.py` |
| RT-15 | MEDIUM | `data/{round_builder,yolo_export}.py` | Stale output files, missing-image label emission, `delta_k` before replay purge | FIXED (cleans split output dirs, skips labels if PNG missing, tracks `shortfall_frames`) | `test_rt08_cumulative_override_and_rejected_replay_purge` |
| RT-16 | MEDIUM | `src/autoloop/mining/stage1_filter.py` | Redundant per-box `velo_to_image` projection + non-finite score handling | FIXED (projects once per frame via `compute_lidar_depth_consistency_from_uv`) | covered by `test_mining.py` |
| RT-17 | MEDIUM | `src/autoloop/offboard/track4d.py` | Unbounded `velo_cache`, index-window sweep drift across track gaps, duplicate track entries | FIXED (`OrderedDict` LRU max 24, `abs(fid - target_fid) <= window_radius`, `_dedup_track_objects`) | `test_rt11_rt17_rts_validation_and_gap_aware_multisweep` |
| RT-18 | MEDIUM | `src/autoloop/data/download_kitti.py` | Missing HTTP 416 handling and zip member/size limits | FIXED | covered by `test_downloader.py` |
| RT-19 | MEDIUM | `src/autoloop/ui/server.py` | Unbounded log reads and missing `OSError` guards | FIXED (`deque(maxlen=limit)`, `OSError` catches) | `test_rt04_rt05_rt06_server_security_guards` |
| RT-20 | MEDIUM | `src/autoloop/qc/rules.py`, `core/geometry.py` | Velo-frame X cull dropped valid near points; duplicate `(frame_id, track_id)` unflagged; fixed `dt=1` teleport check | FIXED (camera-frame cull, `QC_DUPLICATE_TRACK_ID`, gap-scaled jump `dt <= 3`) | `test_rt20_rt21_rt24_qc_duplicate_sea_validation_and_corrupt_velo` |
| RT-21 | MEDIUM | `src/autoloop/data/sea_motorbike.py` | Weak HF `repo_id` validation and YOLO dir audit edge cases (`classes.txt`, `NaN`, path escape) | FIXED | `test_rt20_rt21_rt24_qc_duplicate_sea_validation_and_corrupt_velo` |
| RT-22 | LOW | `src/autoloop/review/store.py`, `server.py` | Regex `$` trailing-newline match, Unicode digits, unvalidated `boxes_override` / unbounded `notes` | FIXED (`\Z`, `isascii() and isdigit()`, `BoxOverrideItem`, `max_length=2000`, per-ledger lock) | `test_rt04_rt05_rt06_server_security_guards` |
| RT-23 | LOW | `src/autoloop/mining/vlm_critic.py` | Preamble `[` broke JSON extraction; `NaN` confidence passed through | FIXED (`JSONDecoder.raw_decode` scan, `_safe_confidence`) | `test_rt09_rt23_vlm_prompt_raw_decode_and_nan_conf` |
| RT-24 | LOW | `src/autoloop/data/kitti_tracking.py` | Unchecked Velodyne byte alignment and negative `frame_id` | FIXED (`raw.size % 4 != 0`, reject `frame_id < 0`) | `test_rt20_rt21_rt24_qc_duplicate_sea_validation_and_corrupt_velo` |
| RT-25 | LOW | `src/autoloop/config.py` | Missing positive `image_size` validation | FIXED | covered by config tests |

## Calibration Findings (Non-Defect Data Insights)

- On real KITTI Tracking (`8,008` frames / `44,009` objects), `QC_DEPTH_NOISY` flagged `20,007` boxes (`45.5%`). This confirms `max_depth_iqr_m: 6.0` computed on unsegmented 2D bounding boxes captures background clutter — flagged as a Stage 1.1 calibration tuning item (e.g. central-crop or 3D-frustum IQR).
- `ignored_classes` contains `Person: 676` (now explicitly ignored in `configs/dataset.yaml` with eval-time ignore masking in `slice_eval.py` per `ADR-007`).

---

## Round 2 Red-Team Audit — Decision Agent & Calibration (`R2-01`..`R2-15`)

Follow-up adversarial audit covering `src/autoloop/decision/`, `configs/decision_policy.yaml`, `geometry.py` (`core_crop_ratio`), `eda.py` skew checks, `slice_eval.py` (`ignore_eval_map`), `store.py` (`actor`/`policy_sha256`), `server.py` (`/api/decision/*`), `cli.py` (`decide`), and `.agents/skills/autoloop-decider/`.

| Severity | Total | Fixed |
|---|---:|---:|
| CRITICAL | 1 | 1 |
| HIGH | 5 | 5 |
| MEDIUM | 6 | 6 |
| LOW | 3 | 3 |
| **Total** | **15** | **15** |

| ID | Severity | Summary | Status |
|---|---|---|---|
| R2-01 | CRITICAL | `_infer_vlm_status` failed open to `"evaluated"` on gated frames missing VLM output | FIXED (explicit `vlm_status` emitted in `acquisition.py`; fail-closed to `"error"` -> `escalate_human`) |
| R2-02 | HIGH | `_build_review_queue_payload` failed open on config error (`allowed_pool = set()`) | FIXED (fails closed HTTP 500 on empty/unloaded `train_pool`) |
| R2-03 | HIGH | `/api/kitti/image/` lacked `train_pool` allowlist; client could spoof `actor="auto_policy"` on review POST | FIXED (allowlist on image route; server forces `actor="human"`, `policy_sha256=None`) |
| R2-04 | HIGH | Dead `dataset_config_sha256` check & silent missing `per_class` skip in release gate | FIXED (`cli.py:evaluate` emits `dataset_config_sha256`; missing baseline class -> `ROLLBACK`) |
| R2-05 | HIGH | Single degenerate 2D box auto-rejected multi-object frame; missing `calib` passed silently | FIXED (multi-object -> `escalate_human`; missing `calib` -> `CALIB_MISSING`; real PNG dims passed) |
| R2-06 | HIGH | `_extract_onnx_p95_ms` cherry-picked `min()` across multi-variant ONNX benches | FIXED (ambiguous multi-variant -> `HOLD_FOR_REVIEW`; checks `provider` vs `onnx_profile`) |
| R2-07 | MEDIUM | `mq_count > 4` magic number & unreachable `BUILD_NEXT_AL_ROUND` after Round 1 eval | FIXED (`source` / `round_id` awareness) |
| R2-08 | MEDIUM | `rare_class_boost` pushed pedestrian frames past `0.25`, bypassing `conditional_escalate_min_uncertainty` | FIXED (boost scoped strictly to `always_escalate_classes`) |
| R2-09 | MEDIUM | `DontCare` crowd boxes used `IoU` instead of `IoA` | FIXED (`Box2D.ioa()` + `ioa_ignore_by_key` in `slice_eval.py`) |
| R2-10 | MEDIUM | Double QC on UI refresh & silent missing CLI report flags | FIXED (lightweight `decision_summary` in `/api/state`; strict `typer.BadParameter` on missing flags) |
| R2-11 | MEDIUM | Unvalidated `ignore_eval_map`, `min_gain_metric`, and `onnx_p95_budgets_ms` | FIXED (Pydantic validators + `Literal` typing) |
| R2-12 | MEDIUM | Invisible core-crop fallback in `DepthConsistency` | FIXED (`core_used` & `core_num_points` logged in `QC_DEPTH_NOISY`) |
| R2-13 | LOW | Missing hex `policy_sha256` requirement for `auto_policy`; silent corrupt ledger skip | FIXED (`model_validator` in `store.py`; warning log in `decision/ledger.py`) |
| R2-14 | LOW | Empty `Host` allowed; non-constant-time CSRF comparison | FIXED (strict non-empty `Host`; `hmac.compare_digest`) |
| R2-15 | LOW | `inf×` formatting & duplicate zero-count skew warning in `eda.py` | FIXED (explicit zero-train / zero-eval guards) |
