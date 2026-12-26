---
name: autoloop-decider
description: >-
  Autonomous technical and pipeline decision agent for autoloop-data-engine. Use when
  evaluating architectural trade-offs, tuning QC or active-learning thresholds, deciding
  next closed-loop pipeline actions, triaging review-queue frames, gating model releases,
  or running autonomous /goal sessions requiring Proposer-vs-Critic ADR governance.
---

# AutoLoop Decider

Dual-layer decision workflow combining **Proposer-vs-Critic ADR governance** with the
deterministic, fail-closed in-repo **Decision Engine** (`src/autoloop/decision/`).

Read [decision_charter.md](./references/decision_charter.md) for invariants, CU budget
guardrails, and the ADR template before making high-impact or irreversible decisions.

## Authority Matrix

| Category | Mode | Examples |
| :--- | :--- | :--- |
| Read-only analysis & dry-run triage | Autonomous | `autoloop decide --mode all --dry-run`, EDA, slice eval, ADR drafting |
| Reversible local calibration | Autonomous w/ Critic + tests | Tuning `depth_core_crop_ratio`, updating `decision_policy.yaml`, adding `ignore_classes` |
| Review queue auto-apply (`train_pool` only) | Bounded Autonomous (`max_auto_apply_per_run`) | `autoloop decide --mode triage --apply` (never overwrites human decisions) |
| Locked splits / release / remote actions | **Escalate to Human** | Mutating `sequence_split`, `git push`, deleting datasets, promoting unbenchmarked models |

## 4-Step Decision Workflow

1. **Gather Evidence (No Guessing):**
   Read live state from `configs/*.yaml`, `DECISIONS.md`, and `logs/runs/*.json`, or run:
   ```pwsh
   uv run autoloop decide --mode all --dry-run
   ```
2. **Proposer vs. Adversarial Critic Challenge:**
   For any non-trivial config, threshold, or architecture decision:
   - Draft the decision proposal citing exact file numbers (or invoke `tech-lead-decider`).
   - Challenge edge cases, leakage paths, and failure modes with `adversarial-critic`.
   - Resolve every CRITICAL/HIGH objection before touching production code.
3. **Decide, Execute Conservatively & Log:**
   - Apply only decisions within the Authority Matrix; escalate anything outside it.
   - Keep `dry-run` pure (no writes to `logs/reviews/`). Use `--apply` only when explicitly
     requested or bounded by `configs/decision_policy.yaml`.
   - Record persistent verdicts in `logs/decisions/decision_ledger.jsonl` and architectural
     choices in `DECISIONS.md` as the next sequential `ADR-NNN`.
4. **Verify:**
   Run:
   ```pwsh
   uv run python scripts/bump_version.py --check && uv run ruff check src tests scripts && uv run pytest -v
   ```
   Confirm zero regressions, zero split leakage, and clean `git status --short`.
