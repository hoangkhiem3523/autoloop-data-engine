# AutoLoop Design System — Industrial Technical Light

> **Visual Direction:** Stripe Data Precision × Swiss Spec Sheet × Industrial CAD Workbench.
> Designed for high-density autonomous-perception engineering tools where legibility, auditability,
> and spatial discipline matter more than decorative flair.

---

## 1. Color Tokens (Strict Light Technical Palette)

| Token | Hex | Role |
| :--- | :--- | :--- |
| `--paper` | `#FAFAFA` | Primary drafting-paper canvas |
| `--surface` | `#FFFFFF` | Data tables, left rail, telemetry strips |
| `--surface-subtle` | `#F4F4F2` | Table headers, code/log wells, active nav wash |
| `--ink` | `#111111` | Primary carbon ink (headings, tabular figures) |
| `--ink-2` | `#4B5056` | Secondary prose, cell labels |
| `--ink-3` | `#737880` | Metadata keys, micro-labels, placeholders |
| `--rule` | `#E4E4E0` | Primary `1px` architectural hairline border |
| `--rule-strong` | `#C9C9C3` | Input/button edges, hover emphasis |
| `--accent` | `#0F52BA` | Single functional accent (*Blueprint Cobalt*) |
| `--ok` | `#15803D` | Validated / ready state pigment |
| `--warn` | `#B45309` | Pending / warning state pigment |
| `--err` | `#B91C1C` | Error / critical QC flag pigment |

### Data Visualization Pigments (Class Mix)
- **Car:** `#18181B` (Carbon)
- **Pedestrian:** `#0F52BA` (Blueprint Cobalt)
- **Cyclist:** `#C2410C` (Drafting Terracotta)

---

## 2. Typography

- **UI Prose:** `"IBM Plex Sans", "Segoe UI", system-ui, -apple-system, sans-serif`
- **Data / IDs / Headers:** `"IBM Plex Mono", "Cascadia Mono", "Consolas", ui-monospace, monospace`
- **Mandatory Rules:**
  - All numeric columns, KPI counters, SHAs, frame indices, and percentages MUST use
    `font-variant-numeric: tabular-nums`.
  - Section headers follow Swiss technical indexing: `01.1 / SPLIT INTEGRITY`.
  - Micro-labels use uppercase monospace `10px–11px` with `0.06em` letter-spacing.

---

## 3. Layout & Surface Geometry

- **Shell:** Fixed `224px` Left Rail (`#FFFFFF`, `1px solid --rule` right divider) + fluid main
  workbench (`#FAFAFA`).
- **Top Context Bar:** `48px` height, bottom hairline `#E4E4E0`, zero drop shadow.
- **Telemetry Strip:** Replaces floating KPI cards with one cohesive `#FFFFFF` horizontal band
  bordered top/bottom by `1px solid --rule` and divided internally by vertical `1px` hairlines.
- **Corner Radius:** `0px` on full-bleed strips/rails; `2px–3px` max on inputs, buttons, and tags.
- **Elevation:** Flat. Separate layers with value contrast and `1px` hairlines — never shadows.

---

## 4. Anti-Slop Ban List (Hard Constraints)

Every UI commit in this repository must strictly reject:
1. Dark navy (`#0b1019`) + cyan/purple neon gradients.
2. Floating rounded KPI cards (`border-radius >= 10px`) repeated in equal 3–5 column grids.
3. Rainbow pill badges (`border-radius: 999px`) cluttering headers and tables.
4. Card-inside-card nesting or glassmorphism (`backdrop-filter: blur(...)`).
5. Decorative emojis inside technical headings or buttons.
6. Placeholder or fabricated metrics — every figure must trace to live JSON or a `RunManifest`.

---

## 5. Applying This System to Future Stages
- **Stage 1 Week 3 (Review-by-Exception 2D + LiDAR):** Keep the same `#FAFAFA` / `#FFFFFF` chrome
  around a pure `#09090B` image/point-cloud viewport (neutral framing improves contrast judgment).
- **Stage 2 Week 7 (3D Multi-Frame Performance Engine):** Same Left Rail + hairline inspector panes
  beside the WebGL scissor canvas; monospace telemetry bar for real-time frame/ID switch latency.
