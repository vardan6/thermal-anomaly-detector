# Design — Pipeline Architecture

> Architecture, boundaries, interfaces, and tradeoffs for the thermal anomaly
> detector. Decided in the 2026-06-23 grill-me. Behavior/constraints live in
> `docs/requirements/thermal-anomaly-detector.md`; method rationale in
> `docs/research/*`; non-obvious decisions in `docs/adr/`. Scope tags per
> `docs/research/scope-and-future-data.md`.

## 1. Pipeline stages (fixed order, all-on)

```
load → profile → preprocess → segment → score → characterize → report
```

Each stage is advisory-and-continuing (ADR-0002): it warns/configures and never
halts; a single undecodable frame is logged-and-skipped, never the batch.

### load `[NOW]`
- Recursive PNG autodiscovery from an images dir; paired RGB picked up when present.
- Behind a **`ThermalSource`/`ThermalFrame` abstraction** carrying `units`
  (`relative_intensity` `[NOW]` | `celsius` `[FUTURE-DATA]`) + `is_radiometric`.
  Relative path implemented; radiometric branch stubbed/documented.
- Format support: PNG/JPG `[NOW]`; 16-bit TIFF + `.npy` value-preserving via
  Pillow/imageio/`tifffile` (build now, low-effort); FLIR/DJI/SIYI radiometric
  **recognized-and-warned, not parsed** `[FUTURE-DATA]`.

### profile `[NOW]`
- Advisory no-reference IQA: sharpness/blur, saturation (percent-maximal),
  contrast/dynamic-range, per-frame size/cost. Metrics per survey §3.3.
- Emits a **structured** quality report + warnings (not just logs). Never gates.

### preprocess `[NOW]`
- Fixed sequence, all steps on, every parameter from per-image robust stats:
  `decode/channelize → polarity-normalize (white/black-hot) → overlay/border mask
  → robust clip (P1–P99) → robust normalize (median/MAD) → denoise → CLAHE`.
- **Two-signal output**: (a) faithful robust-normalized signal — default for
  scoring; (b) CLAHE-enhanced parallel layer — viz + optional detection input.
  The CLAHE layer is what surfaces the faint diffuse patches (ADR-0003).
- **Keyed disk cache**: `hash(source + preprocess-config + code-version)` so
  config/code changes auto-invalidate. Cache entries are written atomically so
  multiple workers hitting the same source bytes cannot leave a partial `.npz`.

### segment `[NOW]`
- `PanelSegmenter` interface. Two classical backends built now: **geometric**
  (edges/lines/contours) + **intensity/texture-band**. SAM deferred `[FUTURE-DATA]`.
- Must mask inter-module gaps/framing as non-panel.
- **Detection never requires segmentation**: low confidence → full-frame
  **degraded mode** (sliding-window `local_context`), reported via a flag.
- **Per-module polygon geometry (planned, ADR-0008).** Panels are ground-oblique
  → **trapezoid/quadrilateral**, not axis-aligned. After mask fusion, fit a
  4-corner quad per component (`minAreaRect`/`approxPolyDP`; ref = min-perimeter
  enclosing quad), accept only `IoU(mask, quad) ≥ 0.9`, and gate scoring on a
  **rasterized polygon mask** instead of bbox. `Module` carries the polygon (bbox
  becomes a derived field). **Border excluded** by insetting the quad a config
  margin; the full-minus-inset band is reserved for a future **edge-anomaly** type.
  **Border-clipped (partial) panels are skipped** — overlapping capture means each
  panel is whole in some frame, so cross-frame recovery is §8's job, not partial
  reconstruction. Classical-first; SAM (zero-shot, box-prompted) is the label-free
  fallback. Optional perspective rectification (`warpPerspective`) sets up a future
  true cell grid. Rationale + libraries: `docs/research/panel-segmentation-geometry.md`.

### score `[NOW]`
- `Scorer` interface (mirrors `PanelSegmenter`). **Default ensemble** = robust
  z-score (MAD, two—no: **upper-tail/hot only**) + white top-hat + per-region
  Otsu, **multi-scale by construction**. **Hot/one-sided** (ADR-0003): no cold
  channel — dark streaks are benign here and a black top-hat would manufacture FPs.
- **Solar-specific optional scorer `[NOW]`**: `cell_grid` tile aggregation inside
  each segmented module bbox. It approximates a cell grid when true cell
  segmentation is unavailable and is aimed at **mild warm cells** and
  **multi-cell warm clusters** that global blob scoring can miss.
- **Panel-gating mandatory**: candidates must lie on segmented panel area; bright
  off-panel / non-panel objects are suppressed. One code path over
  module-or-full-frame `local_context`.
- **Fusion = OR, per-channel scores recorded** (high recall, filter later).
- Dimensionless score works for relative `[NOW]` and radiometric `[FUTURE-DATA]`.
- **Advanced backend `[NOW]`, thin, off-by-default**: PatchCore-style memory bank
  from normal-panel patches (assumption matches positive-scarce data). A
  stronger **research-only anomalib path** now exists as a sibling CLI flow:
  segmented panel/module crops export to anomalib `Folder` layout, anomalib
  PatchCore / PaDiM train and predict there, and the results are converted back
  into this project's `run.json` / `detections.json` contract for comparison.
  Saliency / region-growing = `[FUTURE-DATA]` adapters; autoencoder =
  `[FUTURE-IDEA]`.

### characterize `[NOW]`
- Attach attributes, do **not** hard-classify:
  - `polarity: hot` (single channel).
  - **extent bucket**, geometry-derived from the module mask (fractional area /
    aspect ratio, no literals): `hot-spot` / `multi-hotspot` / `diffuse-patch`;
    `partial-band` / `module-wide` retained if they occur. Degraded mode (no
    module mask) → `hot-spot`/`region`/`large-region` by absolute blob size +
    `low_confidence_taxonomy` flag.
  - **severity** (ADR-0001): continuous score = intensity (z-magnitude, dominant,
    intensity-weighted) × extent (module-area fraction) × persistence(round 2);
    bucketed `low/med/high` via **corpus percentile cut-points + config override**;
    raw score + all three axes always recorded.
  - **RGB tag**: `thermal_only` | `visible_in_both` (discriminator).
  - **`maps_to`** IEC/RaptorMaps class with a loud `heuristic` qualifier (optional).

### report `[NOW]`
- Outputs: overlay PNG + per-detection JSON/CSV + **static self-contained HTML
  report** (Jinja2): run summary (config used, counts, profiler grades/warnings),
  per-frame overlay cards, sortable detection table. Assets folder + relative
  links by default; optional single-file base64 mode.
- Deferred (round 2): variant comparison grid + method scorecard (same template).

### pipeline-demo `[NOW]`
- A sibling CLI mode for **single-image pipeline inspection/debugging**:
  `thermal-anomaly pipeline-demo --input <image> --out <dir>`.
- **Must execute the same stage entry points as `run`** (`profile_frame →
  preprocess_frame → segment_frame → score_frame → characterize_frame`). The
  mode is a thin wrapper around the real pipeline path, not a second demo-only
  implementation.
- **Must honor the same resolved method/variant choices as `run`** for any
  stage where `run` exposes selectable algorithms/options (today that is the
  scoring method / fused-channel surface; future selectable stages inherit the
  same rule). The demo command may restrict only options that have a real,
  unsolved conflict with single-image inspection or static rendering, but it
  must not hardcode a different algorithm path for the chosen execution and it
  must make any exclusions explicit.
- **Observability comes from optional stage-local tracing**, not recomputation.
  Stage modules may emit sub-step trace events and artifacts while executing;
  `run` passes no tracer, `pipeline-demo` passes a real collector.
- **Trace contract**: one record per meaningful sub-step, carrying stage,
  sub-step id/name, human description, rationale, scalar values, and optional
  artifact paths. The HTML page is rendered from this trace artifact, so the
  page cannot drift from the executed pipeline.
- **Storage isolation**: demo outputs live under a separate root from normal
  run outputs. Trace images/JSON/HTML must not collide with `run` artifacts or
  sample-frame debug PNGs.
- **Stage ownership of sub-steps**: the canonical list of sub-steps lives with
  the stage implementation. If Stage 2-4 change, their trace emission changes
  in the same module; do not maintain a second CLI-side list of sub-steps.

## 2. Research-platform / variant model `[NOW]` (co-equal deliverable)

- **Registry + named variants** = `preprocess × segmenter × scorer`. Each method
  self-registers. This *is* the user's "column board" model: column = step,
  checkbox = method, one checked = single, multiple checked = combined/ensemble.
- **One pass, shared upstream work**: preprocess + segment once per frame (keyed
  cache); only scoring fans out. `--methods a,b,c` runs many in one pass; outputs
  land in `outputs/<variant>/` with identical schema.
- **Execution model**: per-frame profile/preprocess/segment/score/characterize
  work may run in multiple local worker processes (`runtime.process_count`).
  Worker results merge back in input order before run-level severity bucketing
  and report generation, so output ordering stays deterministic.
- **Ensemble is just another variant** (OR/voting/weighted).
- Round 1 runs the **default ensemble** only; the registry/interfaces are in place.

## 3. Evaluation (how methods are judged) `[NOW]`

Four pillars — see `docs/research/evaluation-strategy.md`: (1) **FP-rate on normal
data = primary metric** ✓ (`metrics.fp_rate_stats`; `compare` subcommand), (2) **synthetic
anomaly injection** (round 2 harness; must model the faint/diffuse low-ΔT regime),
(3) inter-method agreement + temporal persistence ✓ (`metrics.pairwise_agreement`;
`method_scorecard` — ms/frame + sensitivity columns deferred to injection harness),
(4) **RGB cross-check**. Real labels `[FUTURE-DATA]`.

## 4. Config `[NOW]` (ADR-0005)

- **Canonical = `config.json`** + **`config.schema.json` (JSON Schema)** as the
  single source of truth (validates configs, generates the future web form/board,
  documents params). Loader **also accepts YAML** (parses to same object).
- Mandatory: no magic literals in code; bundled default config enables zero-config
  runs. Supersedes the earlier `config.yaml` decision.
- Runtime controls live in the same config tree; today that includes
  `runtime.process_count` for local per-frame worker-process parallelism.

## 5. Web-readiness contracts `[NOW]` (FastAPI app = `[FUTURE-IDEA]`, ADR-0006)

Built now because each also serves the CLI; the app is *not* built now.

| Contract | Purpose |
|---|---|
| **Capabilities manifest** (`--describe` → JSON: steps/methods/params/defaults) | renders the column board |
| **Config JSON Schema** | validation + form generation |
| **Stable IDs** (`run_id`/`frame_id`/`module_id`/`detection_id`/`variant_id`) | deep-linking, browse |
| **`ProgressReporter` interface** (per-step + per-frame state, timings) | board coloring/timeline; console impl now, SSE/WebSocket deferred |
| **Results manifest** (`run.json`: config used, frame list, artifact paths, counts, `status`, config identity fields) | output-browsing pages, polling |
| **Per-detection records** (JSON/CSV, full schema, normalized bbox, thumbnail/crop) | anomaly browse + overlays |
| **Structured warnings/errors** (profiler advisories, skipped frames as records) | UI surfaces issues |
| **Pipeline trace manifest** (`pipeline-demo`: per-stage/per-sub-step values + artifact refs) | debug/inspection page over the real executed pipeline |

Current contract shape:

- **`run.json`** is the per-variant machine-readable source of truth: top-level
  `run_id`, `variant_id`, `schema_version`, `status`, full effective `config`,
  `config_hash`, optional `config_label`, run-level `counts`, `warnings`, and
  `frames[]` with per-frame artifacts, stage summaries, and characterized
  detections.
- **Per-detection records** are exported both flat (`detections.json`,
  `detections.csv`) and embedded under `frames[].detections` in `run.json`.
  Shared fields include stable ids, `bbox_px`, `bbox_norm`, `polarity`,
  `extent`, `location_scope`, `severity_score`, `severity_bucket`,
  `severity_axes`, `channel_scores`, `rgb_tag`, `maps_to`,
  `maps_to_heuristic`, and optional `low_confidence_taxonomy`.
- **Detection-scope semantics** are part of the contract: `location_scope:
  panel_only` means the hit was constrained to segmented panel area;
  `outside_panel_scope` means segmentation degraded and full-frame fallback was
  used, so downstream tooling must treat it as lower-confidence context.

## 6. Packaging & portability `[NOW]` (ADR-0007)

- Language: **Python 3.12**. Core stack (mature, correct for classical CV; keep):
  `numpy, scipy, scikit-image, opencv-python-headless, Pillow, imageio, tifffile,
  PyYAML, Jinja2, pytest`. (`opencv-headless` avoids GUI/native-dep breakage.)
- **Env: `uv` primary** (locks deps + pins Python 3.12, identical across OSes);
  **`pip` + `venv` + pinned `requirements.txt` fallback**. `pyproject.toml` with a
  console entry point `thermal-anomaly`.
- Disciplines: `pathlib` everywhere, explicit UTF-8, no shelling to OS tools,
  CRLF/LF tolerant. **Cross-OS GitHub Actions CI matrix** (macOS/Windows/Linux).
- **Docker = `[FUTURE-IDEA]`**, primarily for deploying the future web app.
- Modern/better libraries are reserved for future boundaries: `anomalib`
  (PatchCore/PaDiM), `tifffile` (16-bit TIFF), `flirpy` (vendor radiometric),
  `polars` (scorecard tabular) — adopt when those layers land.

## 7. Module layout `[NOW]`

```
thermal_anomaly/  loader  profiler  preprocess  segment  score  characterize
                  report  metrics  registry  cli   (+ config.json, config.schema.json)
outputs/<variant>/...
outputs/comparison.json, comparison.html  (written by `compare` subcommand)
```
CLI: `thermal-anomaly run --input <dir> --out <dir> [--methods ...]`,
`thermal-anomaly compare --runs <dir> [--out <dir>]`,
`thermal-anomaly --describe`.

## 8. Deferred — image-space persistence (round 2, design preserved)

Associate detections across the ~0.2 s moving sequence via ECC/feature homography
on the high-contrast panel grid (no GPS/IMU in corpus), with module-grid-identity
matching as degraded fallback. Output `persistence` count + `track_id`; aggregate
a track to one representative finding; **down-weights severity, never gates**.
Flagged the **riskiest alignment component** (ground-oblique, low-contrast,
moving camera) — validate before relying on it.

## 9. Research-platform UI & preset model `[FUTURE-IDEA]` (decided 2026-06-24 grill)

Vision and prioritised next steps live in `docs/future-plans.md`; the durable
decisions are here. The "column board" of §2 is the UI surface: column = step,
widget = method/option.

- **The board is a renderer; its only output is a preset.** A front-end (web
  later, CLI/config-file now) reads the capabilities manifest (`--describe`,
  built — `registry.describe_capabilities`) and emits a **preset** = a config
  file consumed by `run --config`. The board never executes; this keeps UI fully
  decoupled from the engine. **Config-file + CLI is the mandatory first front-end**
  and is also the backend contract the web app will later talk to.
- **Vocabulary:** *preset* = a saved board state (a named config, may define ≥1
  variant). *variant* = one resolved `preprocess × segmenter × scorer` combo
  (§2). Do not introduce "scenario/workflow".
- **Method state surfaced in `--describe`:** each method carries an
  `implemented: true|false` flag so the board can list research-only methods
  (PatchCore/SAM/saliency/autoencoder/radiometric) and gray them with a "research
  only" badge. **Not yet built** — the registry currently lists only implemented
  schema-enum methods.
- **Constraint model = declarative + minimal, extensible to a full graph.** Rules
  live as data in the manifest/schema (one source of truth; CLI validator and any
  UI enforce identically — never hardcoded in a front-end). Encode only the
  constraints that exist today (the `implemented` flag + selection cardinality);
  the pipeline is otherwise fixed-all-on/OR-fused (ADR-0003), so there are no real
  cross-step `requires`/`conflicts_with` edges yet. Add `requires`/`conflicts_with`/
  `enables` per-option only when a real rule appears (first ones arrive with the
  `[FUTURE-DATA]` radiometric / PatchCore features).
- **Config identity = content hash + optional human label.** Each run/preset gets
  a content hash (reproducibility, dedup) and an optional label (readable dirs);
  `run.json` stores the full config plus `config_hash` and optional `config_label`.
  **Partially built** — labeled runs land under `outputs/<label>/`, but unlabeled
  runs still use the base output dir rather than a hash-derived directory.
- **Report scalability and the anomaly-review UI are separate concerns**, not part
  of the board. The static HTML report does not scale (one DOM of all frames hangs
  the browser at corpus size) — paginate / lazy-load / cap. A dedicated
  anomaly-review/navigation UI (browse, filter, triage detections) is its own
  deliverable.
