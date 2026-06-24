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
  config/code changes auto-invalidate.

### segment `[NOW]`
- `PanelSegmenter` interface. Two classical backends built now: **geometric**
  (edges/lines/contours) + **intensity/texture-band**. SAM deferred `[FUTURE-DATA]`.
- Must mask inter-module gaps/framing as non-panel.
- **Detection never requires segmentation**: low confidence → full-frame
  **degraded mode** (sliding-window `local_context`), reported via a flag.

### score `[NOW]`
- `Scorer` interface (mirrors `PanelSegmenter`). **Default ensemble** = robust
  z-score (MAD, two—no: **upper-tail/hot only**) + white top-hat + per-region
  Otsu, **multi-scale by construction**. **Hot/one-sided** (ADR-0003): no cold
  channel — dark streaks are benign here and a black top-hat would manufacture FPs.
- **Panel-gating mandatory**: candidates must lie on segmented panel area; bright
  off-panel / non-panel objects are suppressed. One code path over
  module-or-full-frame `local_context`.
- **Fusion = OR, per-channel scores recorded** (high recall, filter later).
- Dimensionless score works for relative `[NOW]` and radiometric `[FUTURE-DATA]`.
- **Advanced backend `[NOW]`, thin, off-by-default**: PatchCore-style memory bank
  from normal-panel patches (assumption matches positive-scarce data). Prefer the
  `anomalib` library when this is fleshed out. Saliency / region-growing =
  `[FUTURE-DATA]` adapters; autoencoder = `[FUTURE-IDEA]`.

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

## 2. Research-platform / variant model `[NOW]` (co-equal deliverable)

- **Registry + named variants** = `preprocess × segmenter × scorer`. Each method
  self-registers. This *is* the user's "column board" model: column = step,
  checkbox = method, one checked = single, multiple checked = combined/ensemble.
- **One pass, shared upstream work**: preprocess + segment once per frame (keyed
  cache); only scoring fans out. `--methods a,b,c` runs many in one pass; outputs
  land in `outputs/<variant>/` with identical schema.
- **Ensemble is just another variant** (OR/voting/weighted).
- Round 1 runs the **default ensemble** only; the registry/interfaces are in place.

## 3. Evaluation (how methods are judged) `[NOW]`

Four pillars — see `docs/research/evaluation-strategy.md`: (1) **FP-rate on normal
data = primary metric**, (2) **synthetic anomaly injection** (round 2 harness;
must model the faint/diffuse low-ΔT regime), (3) inter-method agreement +
temporal persistence (round 2), (4) **RGB cross-check**. Real labels `[FUTURE-DATA]`.

## 4. Config `[NOW]` (ADR-0005)

- **Canonical = `config.json`** + **`config.schema.json` (JSON Schema)** as the
  single source of truth (validates configs, generates the future web form/board,
  documents params). Loader **also accepts YAML** (parses to same object).
- Mandatory: no magic literals in code; bundled default config enables zero-config
  runs. Supersedes the earlier `config.yaml` decision.

## 5. Web-readiness contracts `[NOW]` (FastAPI app = `[FUTURE-IDEA]`, ADR-0006)

Built now because each also serves the CLI; the app is *not* built now.

| Contract | Purpose |
|---|---|
| **Capabilities manifest** (`--describe` → JSON: steps/methods/params/defaults) | renders the column board |
| **Config JSON Schema** | validation + form generation |
| **Stable IDs** (`run_id`/`frame_id`/`module_id`/`detection_id`/`variant_id`) | deep-linking, browse |
| **`ProgressReporter` interface** (per-step + per-frame state, timings) | board coloring/timeline; console impl now, SSE/WebSocket deferred |
| **Results manifest** (`run.json`: config used, frame list, artifact paths, counts, `status`) | output-browsing pages, polling |
| **Per-detection records** (JSON/CSV, full schema, normalized bbox, thumbnail/crop) | anomaly browse + overlays |
| **Structured warnings/errors** (profiler advisories, skipped frames as records) | UI surfaces issues |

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
                  report  registry  cli   (+ config.json, config.schema.json)
outputs/<variant>/...
```
CLI: `thermal-anomaly run --input <dir> --out <dir> [--methods ...]`,
`thermal-anomaly --describe`.

## 8. Deferred — image-space persistence (round 2, design preserved)

Associate detections across the ~0.2 s moving sequence via ECC/feature homography
on the high-contrast panel grid (no GPS/IMU in corpus), with module-grid-identity
matching as degraded fallback. Output `persistence` count + `track_id`; aggregate
a track to one representative finding; **down-weights severity, never gates**.
Flagged the **riskiest alignment component** (ground-oblique, low-contrast,
moving camera) — validate before relying on it.
