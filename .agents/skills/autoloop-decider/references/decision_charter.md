# AutoLoop Decision Charter

Reference charter for the `autoloop-decider` skill and `src/autoloop/decision/`.

## Fail-Closed Invariants

1. **Split Integrity:** `configs/dataset.yaml:sequence_split` (`train_pool` / `val` / `golden_test`) is immutable after baseline evaluation begins. Any triage or acquisition candidate outside `train_pool` MUST raise `ValueError("DATA LEAKAGE BLOCKED: ...")`.
2. **Missing/Invalid Signals:** Any `NaN`, `Inf`, missing score, or unreadable metadata MUST fail closed to `escalate_human` (triage) or `HOLD_FOR_REVIEW`/`ROLLBACK` (release gate).
3. **Human Supremacy:** Automated triage MUST skip frames that already have a human decision in `logs/reviews/<round_id>.jsonl`, and MUST cap writes at `max_auto_apply_per_run`.
4. **Public Data & NDA Hygiene:** Only public datasets (`KITTI Tracking`, `nuScenes v1.0-mini`, vetted public SEA motorbike datasets). Zero proprietary assets in Git or logs.
5. **Compute Budget Guardrails:** Local machine is RTX 3050 Laptop (4 GB VRAM); Colab Pro budget is **200 CU/month**. Always run local zero-CU gates (`stage1_filter`, `autoloop decide`, `offboard-4d`) before scheduling cloud GPU jobs.
6. **Remote & Destructive Operations:** Never `git push`, delete raw datasets, or force-overwrite checkpoints without explicit human authorization.

## Release Gate Policy

- `ROLLBACK` if `check_regression_gate` fails (split mismatch, `iou_threshold` mismatch, empty `easy` GT, or `easy` ΔmAP50 `< -max_easy_map_drop`) OR if ONNX `p95_ms > max_onnx_p95_ms`.
- `HOLD_FOR_REVIEW` if required ONNX benchmark is missing OR if `max(overall, hard, far, occluded)` gain `< min_hard_or_overall_gain`.
- `PROMOTE` only when all regression, latency, and minimum-gain checks pass.

## ADR Template

```markdown
## ADR-NNN: <Concise Decision Title>
- **Status:** Accepted | Proposed | Superseded
- **Risk Level:** low | medium | high
- **Evidence:** Exact metrics and file paths inspected.
- **Decision:** Chosen option and exact configuration parameters.
- **Alternatives Rejected:** Briefly why rejected.
- **Fail-Closed Guardrails & Rollback Trigger:** How misuse or regression is detected and reversed.
```
