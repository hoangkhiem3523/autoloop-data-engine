# Tooling & Local Control Tower

- **Live Control Tower Workbench (`v0.2.0` — Views `01`–`09`):** `src/autoloop/ui/server.py` + `dashboard.html` (strict `DESIGN.md` Industrial Technical Light). Launch with `uv run autoloop ui` (`http://127.0.0.1:8765`).
  - `01 Dataset & Split` · `02 Auto-QC Audit` · `03 Mining Queue` · `04 Run Ledger` · `05 Playbook` (`STEP 01`–`STEP 06`)
  - `06 Review Gate`: 2D image + LiDAR overlay `[L]` + boxes `[B]` + dashed `DontCare`/ignored overlay `[I]` + 1-click note tags + **`#09090B` BEV 3D Geometry Canvas**
  - `07 Eval & Gate`: Stage 1 AL vs Random benchmark + SVG curve, Slice Evaluation, ONNX FP32/INT8, and `nuScenes` OOD Day/Night/Rain
  - `08 Decision Agent`: dry-run/apply auto-triage (`train_pool` only), Next-Action verdict, release gate guardrails & audit trail
  - `09 4D & Domain`: 21-sequence 4D Offboard RTS + Multi-Sweep table & cross-domain two-wheeler gap audit
- **Status: FROZEN (`ADR-014`)** — Views `01`–`09` (including View `06` BEV 3D canvas and `DontCare` overlay) are feature-complete and frozen. Do not add new views or React/Three.js/WebGL frontends.
