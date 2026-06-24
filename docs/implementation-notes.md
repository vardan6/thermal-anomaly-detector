# Implementation Notes

> Durable invariants / contracts future code must honor. Sparse by design.
> Architecture is in `docs/design/pipeline-architecture.md`.

## Invariants

- **No magic literals.** Every tunable reads from `config.json`; `config.schema.json`
  is the source of truth. Bundled default config must allow a zero-config run.
- **Advisory never halts.** No stage halts the run; bad frame → log-and-skip that
  frame only. Issues surface as **structured** warning/error records, not bare logs.
- **Panel-gating.** A detection must lie on segmented panel area (or be flagged
  `low_confidence_taxonomy` in degraded full-frame mode). Never report off-panel.
- **Detection is hot/one-sided and local-relative.** No cold channel; no global
  thresholding (ADR-0003).
- **Two preprocess signals.** Faithful robust-normalized signal = default for
  scoring; CLAHE layer = viz + optional detection input. Scoring on the CLAHE
  layer must not corrupt the faithful score.

## Contracts (also back the future web app — ADR-0006)

- **Stable IDs**: `run_id`, `frame_id`, `module_id`, `detection_id`, `variant_id`.
- **Preprocess cache key** = `hash(source + preprocess-config + code-version)` so
  config/code changes auto-invalidate.
- **Per-detection record schema** (JSON/CSV, identical across variants):
  `detection_id, frame_id, module_id, variant_id, bbox` (normalized),
  `polarity` (=`hot`), `extent_bucket`, `severity_score` (continuous),
  `severity_grade` (low/med/high), `severity_axes` {intensity, extent, persistence},
  `channel_scores`, `rgb_tag` (thermal_only|visible_in_both), `maps_to`
  (+`maps_to_heuristic: true`), `thumbnail`, `low_confidence_taxonomy?`.
- **Results manifest** `run.json`: `run_id`, `status` (pending/running/done/failed),
  `config_used`, `frames[]` → per-frame artifact paths (overlay, masks, detections),
  counts, profiler grades/warnings.
- **Capabilities manifest** (`--describe`): steps (columns) × methods × params ×
  defaults — the registry exports this; backs the column-board UI.
- **`ProgressReporter`** interface: per-step + per-frame state + timings. Console
  impl now; SSE/WebSocket impl deferred.

## Gotchas

- Inter-module gaps / framing / shadows are **dark, high-contrast, benign** — must
  be masked out; a naive dark-blob detector would flag them.
- The brightest frame content (warm bodies, sunlit grass, posts) is **not**
  anomalous — never rank by absolute brightness.
