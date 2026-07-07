# Requirements — Thermal Anomaly Detector

> Agreed finished behavior, constraints, acceptance criteria, non-goals. Decided
> in the 2026-06-23 grill-me. Rationale lives in `docs/research/*`; architecture
> in `docs/design/pipeline-architecture.md`; decisions in `docs/adr/`. Scope tags
> `[NOW]`/`[FUTURE-DATA]`/`[FUTURE-IDEA]` per `docs/research/scope-and-future-data.md`.

## Problem

Detect thermal anomalies on solar panels from a thermal-camera image corpus
(paired RGB available). The provided corpus is ~357 paired frames,
track `92`, **non-radiometric 8-bit grayscale**, ground-oblique, evening capture.

**Task priority (ADR-0009).** The **primary task is isolating the panel inner area**
(module face, frame/mullion excluded) and finding anomalies **on that panel area**.
Detecting anomalies **outside the panel** is a **secondary task**, addressed only
after the primary path works. Correct panel segmentation is the binding constraint —
paired RGB is treated as a **required** segmentation input, not optional.

## What an anomaly is here (confirmed against user-marked frames)

- **Target = HOT, on-cell features**: faint diffuse warm patches → small distinct
  bright spots on the cell face. One-sided (hot) in relative intensity.
- **Bright relative to its own module's neighbours**, on a panel, and *modest in
  absolute level* — the brightest things in frame (warm bodies/figures, sunlit
  grass, posts) are **not** anomalies. Global/brightest-pixel detection is wrong.
- **Explicitly NOT anomalies** in this corpus: structural/misaligned panels,
  dark inter-module gaps/framing/shadows, off-panel warm objects.
- The corpus is **positive-scarce** (≈no confirmed faults) → framed as
  **novelty/outlier detection, not classification** (see ADR-0001).
- Full tier-classified taxonomy (Confirmed / Likely / Theoretical): `docs/research/anomaly-taxonomy.md`.

## Functional requirements `[NOW]`

1. **Ingest** an images directory (recursive PNG autodiscovery); run with bundled
   defaults and **zero required config**. Paired RGB is **required for the SAM
   primary segmentation path** (ADR-0009); the classical no-GPU fallback runs
   thermal-only when RGB is absent.
2. **Profile** input quality and emit an **advisory** report (sharpness/blur,
   saturation, contrast/dynamic-range, per-frame size/cost). Never gates.
3. **Preprocess** every frame through a fixed, all-on, config-driven chain;
   parameters derived from per-image robust stats (no magic literals).
4. **Segment** panels/modules. **Primary path (ADR-0009): SAM on the paired RGB
   image → per-module masks → frame/border stripped → warped into thermal space via
   a calibrated RGB↔thermal homography.** Each panel is processed **separately** on
   the **panel face only with the frame/border excluded**. Panels **clipped by the
   image border are skipped** (overlapping capture means each panel is whole in some
   frame); recovering edge panels is a multi-frame concern, not mandatory. Panel
   **edges** are a separate anomaly type for later, not a face hit. If
   segmentation returns **zero accepted panel/module instances** after backend
   filtering and border/face exclusions, the frame is **flagged/skipped** and
   produces no scoring candidates. Scoring must **never run full-frame by
   default** when segmentation finds no acceptable panels. The only path that may
   preserve the old degraded full-frame behavior is an explicit
   `classical_fallback_allowed` / no-GPU debug fallback selection; it must not be
   used silently by the primary path. The classical geometric + intensity-band
   backends (with the ADR-0008 quad geometry) remain as that explicit fallback.
   See ADR-0009/ADR-0008 +
   `docs/research/panel-segmentation-geometry.md`.
5. **Score** candidates with the default **hot ensemble** (local robust z-score +
   white top-hat + per-region Otsu), **gated to panel area**, fused OR with
   per-channel scores recorded.
6. **Characterize** each candidate (do not hard-classify): extent bucket
   (`hot-spot`/`multi-hotspot`/`diffuse-patch`, plus `partial-band`/`module-wide`),
   `polarity: hot`, relative `severity` (continuous + `low/med/high`), RGB tag
   (`thermal_only`/`visible_in_both`), heuristic `maps_to` (IEC/RaptorMaps).
7. **Output**: overlay PNG + per-detection JSON/CSV + a **static HTML report**
   (run summary, per-frame overlays, sortable detection table). Stable IDs
   (`run_id`/`frame_id`/`module_id`/`detection_id`/`variant_id`).
8. **Pipeline demo / debug mode**: a single-image command must run the same
   pipeline stages/sub-steps as `run` and emit an isolated static HTML page plus
   per-substep artifacts that show what each stage/sub-step produced and the key
   values used, so one image can be inspected for debugging and understanding.
   `run --input` accepts an images directory; `pipeline-demo --input` accepts one
   thermal image. The demo must emit the RGB→thermal register gate artifact for
   review; `run` must emit the same register contract only when the selected
   segmentation backend consumes `H`.
   When `run` supports method/algorithm/option selection, `pipeline-demo` must
   support the same selectable surface for the executed path wherever the option
   is compatible with single-image inspection; only genuinely unsolved conflicts
   may be excluded, and those exclusions must be explicit.
9. **Portable clone-and-run** on macOS, Windows, Linux/WSL.

## Constraints

- Scores must be **relative/dimensionless** (`[NOW]`); a radiometric °C / IEC ΔT
  path is interface-only (`[FUTURE-DATA]`).
- **No magic literals** in code — every parameter has a `config.json` default.
- The pipeline is **advisory and never halts**: a bad frame is logged-and-skipped
  (not the batch); unavoidable facts *configure* the next step and continue.
- Detections must lie on **segmented panel area** (panel-gating mandatory).
- Build **all low-hanging fruit and everything essential now, regardless of tag**;
  deferred items are kept and marked, never dropped.

## Acceptance criteria

- A clone → install → `thermal-anomaly run --input <dir>` produces overlays +
  JSON/CSV + HTML report with **no config editing required**, on all three OSes.
- `thermal-anomaly pipeline-demo --input <image>` writes a separate output tree
  and an HTML page that shows the same executed pipeline path, with per-stage /
  per-substep outputs and values for that image, while honoring the same
  method/algorithm/option selection behavior as `run` except for explicit
  unsolved conflicts.
- Registration/Q2 artifacts are machine-readable per-frame records with RGB→thermal
  `H`, timing-precondition status when available, convergence state, edge overlap,
  correspondence/inlier counts, mean/max reprojection error, residual-vector
  summaries, depth-band reprojection metrics, and inset-margin threshold comparison.
  SAM/Q1 artifacts compare prompts through normalized
  per-module mask metrics: mask count, area-fraction distribution, quad-plausibility
  pass rate, and optional IoU to hand-marked panels.
- On the user-marked frames, the marked hot patches/spots are surfaced as
  candidates; the bright warm figure and dark streaks are **not** flagged.
- Primary quality metric = **low false-positives per frame** on normal data
  (most frames should stay quiet). See `docs/research/evaluation-strategy.md`.
- Every parameter is read from config; running without a custom config uses
  bundled defaults.

## Non-goals / deferred (kept, marked — see scope doc + roadmap)

- **Classification into asserted fault classes** / full 12-class RaptorMaps labels — `[FUTURE-IDEA]`.
- **Radiometric °C, absolute IEC ΔT severity, vendor radiometric parsing** — `[FUTURE-DATA]`.
- **Temporal/multi-frame persistence** (round 2; design recorded) — `[FUTURE-DATA]`.
- **Variant comparison report + method scorecard, synthetic-injection harness,
  automated RGB cross-check, PatchCore backend** — interfaces now, build round 2.
- **FastAPI web application** (GUI board + browse pages) — `[FUTURE-IDEA]`;
  round-1 pipeline emits the contracts that make it smooth (design §Web-readiness).
- **Structural/misalignment detection, two-sided (cold) detection** — out; the
  marked corpus shows neither is the target (ADR-0003).
