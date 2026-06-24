# Thermal Anomaly Detector

Detect **hot, on-cell** thermal anomalies on solar panels from a non-radiometric
(8-bit) image corpus, with optional paired RGB. Clone-and-run produces overlays,
per-detection JSON/CSV, and a static HTML report. Behaviour is **advisory and
never halts** — a bad frame is logged-and-skipped, not the batch.

See `docs/requirements/`, `docs/design/`, and `docs/adr/` for the full spec.

## Quickstart

```bash
uv run thermal-anomaly run --input input/task_images/92
```

This discovers thermal frames (recursive), pairs RGB when present, and writes a
results manifest to `outputs/run.json`. No config editing is required; bundled
defaults live in `thermal_anomaly/config.json` (schema:
`thermal_anomaly/config.schema.json`).

Pass a custom config (JSON or YAML, merged over defaults) with `--config`, and
choose an output directory with `--out`.

## Status

Full pipeline implemented (Phase 1 complete): load → profile → preprocess →
segment → score → characterize → report. Outputs: per-frame overlay PNGs,
`detections.json`, `detections.csv`, `run.json` manifest, and `report.html`.
