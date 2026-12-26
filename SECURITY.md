# Security & Data Governance Policy

## Public Data Only Policy
**AutoLoop Data Engine** strictly uses **publicly licensed research datasets**:
- `KITTI Tracking` (primary dataset for Stage 1 and Stage 2)
- `nuScenes v1.0-mini` (OOD stress-test evaluation only)

Contributors must **never** commit or reference:
- Proprietary company datasets, sensor logs, frames, or internal annotations
- Internal URLs, staging endpoints, tokens, cookies, API keys, or `.env` files
- Model checkpoints/weights (`*.pt`, `*.pth`, `*.onnx`) or raw binary archives (`*.bin`, `*.pcd`, `*.zip`)
- Runtime logs containing local secrets or private host identifiers (`logs/runs/`, `logs/manifests/`)

## Reporting Issues
If you discover a security vulnerability, accidental secret commit, or potential data-leakage bug
(e.g., sequence-split overlap or sensitive data committed to Git):
1. Do **not** disclose credentials or private data in a public issue.
2. Open a private security advisory on GitHub or contact the maintainer directly at
   `hoangsikhiem3523@gmail.com`.
3. Include steps to reproduce and the affected commit/tag SHA.
