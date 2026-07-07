# Design — Pipeline Architecture

> Architecture, boundaries, interfaces, and tradeoffs for the thermal anomaly
> detector. Decided in the 2026-06-23 grill-me. Behavior/constraints live in
> `docs/requirements/thermal-anomaly-detector.md`; method rationale in
> `docs/research/*`; non-obvious decisions in `docs/adr/`. Scope tags per
> `docs/research/scope-and-future-data.md`.

## 1. Pipeline stages (fixed order, all-on)

```
load → profile → preprocess → register → segment → score → characterize → report
```

`register` (RGB↔thermal homography) is the segment-source enabler added by
**ADR-0009**; its validation gate is sharpened by **ADR-0010**. It precedes the
panel-mask transfer in `segment`.

Each stage is advisory-and-continuing (ADR-0002): it warns/configures and never
halts; a single undecodable frame is logged-and-skipped, never the batch.
**Exception (ADR-0009):** a frame where panel segmentation finds nothing is a
**loud skip/flag**, not a silent full-frame pass — silent full-framing is what
produced the false-positive flood the redesign fixes.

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

### register `[NOW]` (ADR-0009, ADR-0010)
- Estimate a **homography `H` mapping RGB→thermal** so an RGB-space panel mask can
  be projected into thermal pixel space. The two sensors share a fixed rig (RGB
  1920×1080, thermal 640×512, different FOV), but the rig is moving and the cameras
  have nonzero baseline, so `H` must be validated on the **panel faces** that will
  be scored. A single global `H` is the first measured rung and can be near-exact
  when panel faces are coplanar; row/depth parallax only forces piecewise models
  when the residual field says it does.
- A **naive resize/paste of the RGB mask onto the thermal is rejected** — the FOVs
  and resolutions differ. `H` is the bridge. When an estimator requires equal-sized
  edge images, preserve RGB aspect ratio by cover-cropping into the thermal canvas;
  never stretch width and height independently.
- **Riskiest component** — validate transfer first (Q2 gate, ADR-0009/ADR-0010):
  capture timing is a precondition; panel-face correspondences provide the error
  budget; residual **direction** plus magnitude routes the fix. If one global `H`
  fails, climb the measured ladder: undistort/refit for radial residuals,
  semantic/piecewise homography for row/depth residuals, and only then per-panel or
  local warps. Do not silently fall back to thermal segmentation.
- **Q2 gate artifact (per frame, machine-readable — the go/no-go input, not overlays):**
  ```json
  {"frame_id": "...", "method": "correspondences", "H": [[...]],
   "timing": {"status": "unknown|bounded|fail", "offset_ms": null, "motion_px": null},
   "correspondence_count": 12, "ransac_inlier_count": 10,
   "mean_reproj_error_px": 1.7, "max_reproj_error_px": 3.9,
   "mean_residual_vector_px": [0.4, -0.2],
   "reproj_error_by_depth_band": {
     "near": {"count": 2, "mean_reproj_error_px": 1.2, "max_reproj_error_px": 1.5,
              "mean_residual_vector_px": [0.1, 0.2]},
     "mid": null,
     "far": {"count": 2, "mean_reproj_error_px": 3.1, "max_reproj_error_px": 3.9,
             "mean_residual_vector_px": [0.9, -0.4]}
   },
   "edge_overlap": 0.42, "converged": true}
  ```
  Pass criteria live in ADR-0009/ADR-0010: timing bounded; enough correspondences
  on panel faces; RANSAC inliers recorded; error **stratified by depth band** (one
  global `H` must hold across all rows present); residual vectors show no systematic
  timing/distortion/parallax pattern; and `max_reproj_error_px < inset_margin_px`
  since transfer warps only the inset interior. Compare `H` across frames by
  projecting the *same* RGB panel corners through each candidate and measuring
  thermal-pixel spread — never by comparing raw matrix coefficients.
- **`run` vs `pipeline-demo` input/emission contract:** `run --input` accepts an
  images directory and recursively discovers thermal frames; `pipeline-demo --input`
  accepts one thermal image. Demo always emits the `register_homography` trace and gate
  JSON so Q2 can be reviewed per frame. `run` emits per-frame `register` /
  `register_gate` records and writes `register/*_gate.json` only when
  `segment.backend = "sam_rgb"`; classical/default runs keep the pre-register order.
- **Automatic estimator direction (proposal, gated):** once SAM masks are available,
  use their module polygons/corners/grid structure as the preferred image-only
  correspondence proposal source. A SAM-guided semantic multi-homography is the
  preferred fallback when residuals stratify by row/depth; hard-coded near/mid/far
  `H` is the simpler special case.

### segment `[NOW]` (primary path = SAM-on-RGB, ADR-0009)
- **Primary backend: SAM on the RGB image.** SAM (SAM 3 concept/exemplar prompt
  preferred for per-module masks; SAM 2.1 box-prompted permissive-license fallback)
  segments panels in RGB, where the cell grid is crisp; the classical backends are
  demoted to an optional **no-GPU fallback**. SAM is trained on natural RGB and
  degrades on thermal, so RGB is the correct segmentation source. Variant/prompt
  tradeoffs + citations: `docs/research/sam-rgb-segmentation.md`.
- Flow: **SAM per-module masks (RGB) → strip frame/mullion to the panel interior →
  warp interior into thermal via `H` (register) → gate scoring on the thermal-space
  interior.** The frame-strip reuses the `inset_polygon` / `rasterize_polygon`
  primitives retained from ADR-0008. A `"solar cell"` SAM prompt can yield interiors
  directly.
- **Isolating the panel inner area is the primary task; off-panel anomalies are a
  secondary task** (requirements §Problem).
- Must mask inter-module gaps/framing as non-panel.
- **Degraded mode is a loud skip/flag, not a silent full-frame pass** (ADR-0009
  amends ADR-0002): a frame with no panels found is flagged, not full-framed. Because
  SAM emits per-instance masks (not a fused mask with a `confidence` scalar), the
  degrade trigger is redefined to **"zero accepted instances"** rather than a confidence
  threshold. Old full-frame fallback survives only under an explicit
  `classical_fallback_allowed` (no-GPU/debug) flag.
- **SAM is a single primary backend, not an OR-fused entry.** OR-fusing a failed
  classical mask with SAM re-admits grass/background. Config surface (schema-validated
  before the backend slice): `segment.backend = "sam_rgb"` and a `segment.sam` block —
  `model` (`checkpoints/*.pt`, so runs switch base/large/SAM 3 without code edits),
  `device`, `prompt_mode`, `text_prompts`, `confidence_threshold`,
  `min/max_mask_area_frac`, and a failure policy. SAM 2.1 takes points/boxes
  (image-exemplar); only SAM 3 takes the text concept.
- **Prompt A/B uses one normalized output contract:** input = RGB + optional prompt
  spec; output = list of per-module masks (RGB px) + scores; post-filter = area /
  quad-plausibility / sky-grass-post exclusion; transfer only after the Q2 gate passes.
  For SAM 2.1, plan how one exemplar box becomes *all* modules (repeated prompting,
  box/grid proposals, or automatic mask generation + panel-shaped filtering). Rank the
  A/B on the Q1 gate artifact (ADR-0009), not on raw per-prompt mask counts.
- **Q1 gate artifact (per frame/prompt, machine-readable):** the normalized SAM
  mask record carries backend, prompt, `mask_count`, an area-fraction distribution,
  percent of masks passing quad plausibility, optional IoU distribution against
  hand-marked panel masks (`null` when labels are unavailable), notes, and an
  optional overlay path. The contract is independent of the SAM runtime so report
  rendering and tests can validate the artifact shape without loading a model.
- **Fallback backends (classical, no-GPU):** the two classical backends
  (**geometric** edges/lines/contours + **intensity/texture-band**) and the ADR-0008
  quad fit remain available but are no longer the primary path. Panels are
  ground-oblique → **trapezoid/quadrilateral**; the ADR-0008 quad fit + `IoU ≥ 0.9`
  accept + inset-face gating + skip-border-clipped rules still describe the
  fallback's per-module geometry. Rationale + libraries:
  `docs/research/panel-segmentation-geometry.md`.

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
  implementation. **One deliberate exception:** demo emits the `register` step for
  Q2 observability even when the selected backend is classical; `run` emits register
  records only when the selected backend consumes `H`.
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

## 2. Research-platform / variant model `[PARKED]` (de-scoped by ADR-0009)

> **De-scoped.** This was framed as a co-equal deliverable, but the core task was
> never solved. Under ADR-0009 the variant/registry/`compare`/`inject`/`bakeoff`
> surface is **parked legacy** and a cleanup candidate — not part of the working
> target. The description below is retained for history; do not build on it before
> the SAM detection path works end-to-end.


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

## 5. Web-readiness contracts `[PARKED]` (de-scoped by ADR-0009, ADR-0006)

> **De-scoped.** Only the contracts that serve the CLI outputs stay in force —
> **stable IDs** and the **`run.json` / per-detection records**. The rest
> (capabilities manifest / `--describe`, `ProgressReporter`, the column-board framing)
> is **parked legacy** pending the core task working. Table retained for history.

Originally built because each also serves the CLI; the app is *not* built now.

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
  used, so downstream tooling must treat it as lower-confidence context. Under
  ADR-0009 this fallback is reachable only on the classical path with
  `classical_fallback_allowed`; the primary `sam_rgb` path emits no full-frame
  scope and skips/flags such frames instead.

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

### GPU / SAM stack `[NOW]` (ADR-0009)
- **SAM segmentation runs on a CUDA GPU** (`torch` + a SAM implementation +
  checkpoint). Target device = RTX 3070, 8 GB (per-model fit in the hardware table
  below). CPU inference works but is slow; GPU is the intended path.
- **WSL2 rule: never install a Linux GPU driver.** The Windows NVIDIA driver is
  projected in via `/usr/lib/wsl/lib/libcuda.so`. GPU access is a function of
  (1) the Windows driver version and (2) a `torch` build whose CUDA major matches
  it. **Vulkan is not the route** — PyTorch/SAM target CUDA.
- Keep `torch`'s CUDA build aligned with the driver's reported `CUDA Version`
  (`nvidia-smi`): either update the Windows driver to match a newer `torch` (cuXXX)
  build, or install the `torch` cuXXX build matching the current driver. A mismatch
  surfaces as `torch.cuda.is_available() == False` with a "driver too old" warning.
- SAM checkpoints/licenses: SAM 3 ships under Meta's custom SAM license (broad
  research + commercial use, some restrictions), and its `sam3.pt` checkpoint is
  **gated on Hugging Face** (`facebook/sam3`, request access) — it does *not*
  auto-download. SAM 2.1 is permissive (Apache-2.0) and auto-downloads. Verify
  before any productionisation.

#### Hardware requirements (SAM 2.1 vs SAM 3)

Sizes/params are from Ultralytics; VRAM figures are single-image fp16 inference
estimates (Ultralytics publishes a figure only for SAM 3). Choose the model per
the target device — a heavier model does not fit every deployment.

> † SAM 3 param count differs by source/counting scope: Ultralytics' benchmark table
> lists 473.6M, Meta's official repo describes the detector/tracker as 848M. Treat the
> **checkpoint size (3.45 GB) and measured local VRAM** as the operational facts, not
> the param count.

| | SAM 2.1 (fallback) | SAM 3 (preferred) |
|---|---|---|
| Params | 38.9M (t) · 80.8M (base) · 224.4M (large) | 473.6M (Ultralytics) / 848M (Meta) † |
| Checkpoint | 78 MB (t) · 162 MB (base) · ~900 MB (large) | 3.45 GB |
| Est. inference VRAM | ~1–2 GB (base) · ~3–5 GB (large) | ~8–12 GB (Ultralytics) |
| Prompts | points / boxes / masks **only** — no text | **text/concept** + image exemplar + points/boxes |
| Checkpoint access | auto-downloads | manual, HF-gated |

- **Prompt-interface consequence:** SAM 2.1 cannot take the `"solar panel"` text
  concept the segmenter A/B assumes (see `docs/research/sam-rgb-segmentation.md`);
  on SAM 2.1 the panel is prompted by **image-exemplar** (box/click) instead.
- **Desktop target (RTX 3070, 8 GB):** verified environment = `torch 2.12.1+cu130`,
  `ultralytics 8.4.85`, CUDA available on the RTX 3070. SAM 2.1 (base/large) runs
  comfortably; SAM 3 is tight-but-viable at fp16 for single-image inference.
  These pins are the `gpu` optional-dependency group in `pyproject.toml`; install
  with the PyTorch CUDA-13.0 index, otherwise pip cannot fetch the `+cu130` wheels:
  `pip install -e '.[gpu]' --extra-index-url https://download.pytorch.org/whl/cu130`.
- **Jetson / edge (unified memory — usable RAM is board RAM minus OS):** Orin Nano
  or any 8 GB board → SAM 2.1 only (SAM 3 likely OOM). Orin NX 16 GB / AGX Orin →
  SAM 3 workable. Jetson needs a JetPack-specific aarch64 `torch` wheel (not the
  PyPI cuXXX build) and benefits materially from a **TensorRT export**; 4 GB boards
  are out for either model at these resolutions.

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

## 9. Research-platform UI & preset model `[PARKED]` (de-scoped by ADR-0009)

> **De-scoped by ADR-0009** along with §2/§5. The "column board" UI/preset model is
> parked legacy until the core SAM detection path works. Retained for history.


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
