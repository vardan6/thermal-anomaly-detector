# Implementation Notes

> Agent-facing crumbs only: rare invariants and gotchas worth loading at session
> start. Full contracts live in `docs/design/pipeline-architecture.md` §5 and
> output shapes in `docs/user-guide.md` §4.

## Keep In Mind

- **Advisory pipeline.** Never halt the batch for one bad frame; log structured
  warnings/errors and skip only the undecodable frame.
- **Hot, local-relative, panel-gated.** Do not introduce cold/global scoring.
  `location_scope` must distinguish `panel_only` from degraded
  `outside_panel_scope`.
- **Faithful signal stays canonical.** CLAHE is for visualization and optional
  extra scoring input; it must not replace or corrupt the faithful
  robust-normalized signal.
- **Parallel work must stay deterministic.** Worker fan-out is allowed, but the
  parent merge order must remain aligned to input-frame order before run-level
  aggregation and manifest/report writing.
- **The pipeline-demo HTML is trace-driven — never hardcode steps in the
  template.** Each step's explainer (canonical index, deep-dive prose, code-path
  table, parameter table) lives in `thermal_anomaly/trace_explain.py`, keyed by
  `step_id`, and is merged into each trace entry by `DemoTraceCollector.emit`
  (`cli.py`). `demo.html.j2` is a dumb renderer over `demo.trace`; adding a step =
  register one explainer (it then appears only when that step executes).
  `tests/test_trace_explain.py` fails if an executed step has no explainer or a
  registered key is unreachable — keep that green when adding/renaming steps.
- **Loud skip, not full-frame (ADR-0009).** The primary `sam_rgb` path is a
  single backend (no OR-fusion); its degrade trigger is **zero accepted
  instances**, not a confidence scalar. A frame with no accepted panels (missing
  RGB, non-converged `H`, SAM failure, all masks rejected) must skip/flag with no
  scoring candidates — never score full-frame. The old full-frame fallback is
  reachable *only* under an explicit `segment.classical_fallback_allowed`. Do not
  wire SAM output into the fused-mask/`min_confidence` shape.
- **Registration acceptance is geometric, not visual.** `ecc_edges` convergence and
  overlays are review aids only. For SAM mask transfer, trust Q2 gate JSON:
  bounded timing, panel-face correspondences, residual magnitude plus direction by
  depth band, and `max_reproj_error_px < face_inset_px`.

## Corpus Gotchas

- Inter-module gaps, framing, and shadows are dark, high-contrast, and benign.
- The brightest objects in frame (people, grass, posts) are not anomalies; never
  rank by absolute brightness.
