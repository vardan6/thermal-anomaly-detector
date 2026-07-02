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

## Corpus Gotchas

- Inter-module gaps, framing, and shadows are dark, high-contrast, and benign.
- The brightest objects in frame (people, grass, posts) are not anomalies; never
  rank by absolute brightness.
