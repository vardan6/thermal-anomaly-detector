# Thermal Anomaly Detector

Detect **hot, on-cell** thermal anomalies on solar panels from a non-radiometric
(8-bit) image corpus, with optional paired RGB. Clone-and-run produces overlays,
per-detection JSON/CSV, and a static HTML report. Behaviour is **advisory and
never halts** — a bad frame is logged-and-skipped, not the batch.

Start with the [user guide](docs/user-guide.md). Durable behavior/design
decisions live in `docs/requirements/`, `docs/design/`, and `docs/adr/`.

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

## Command Map

Use the README as the index and the user guide as the operator document.

- `run` — process one corpus and write `run.json`, `detections.json/csv`, and
  `report.html`. See [Basic run](docs/user-guide.md#3-basic-run) and
  [CLI reference: `run`](docs/user-guide.md#thermal-anomaly-run).
- `compare` — summarize several method variants from one comparison directory
  into `comparison.json` and `comparison.html`. See
  [Method comparison](docs/user-guide.md#8-method-comparison-compare) and
  [CLI reference: `compare`](docs/user-guide.md#thermal-anomaly-compare).
- `inject` — synthetic sensitivity sweep: add controlled fake hotspots to
  mostly normal frames and measure whether a method detects them. See
  [Synthetic sensitivity testing](docs/user-guide.md#9-synthetic-sensitivity-testing-inject)
  and the deeper rationale in
  [Evaluation Strategy §3, Pillar 2](docs/research/evaluation-strategy.md#pillar-2--synthetic-anomaly-injection-the-only-real-recall-signal).
- `bakeoff` — run the locked Phase 3 evaluation cycle: multi-variant `run`,
  then `compare`, then one `inject` sweep per preset. See
  [Bakeoff workflow](docs/user-guide.md#10-bakeoff-workflow-bakeoff) and the
  detailed artifact contract in
  [Algorithm Bakeoff Runbook](docs/research/algorithm-bakeoff-runbook.md).
- `pipeline-demo` — inspect one thermal image through the real pipeline path
  when a batch report is not enough to explain a detection or a miss. It writes
  `trace.json`, `pipeline-demo.html`, and per-step `trace_assets/`. See
  [Pipeline demo](docs/user-guide.md#11-pipeline-demo-pipeline-demo) and
  [CLI reference: `pipeline-demo`](docs/user-guide.md#thermal-anomaly-pipeline-demo).
- `patchcore-build` — build the thin in-tree PatchCore memory bank from normal
  frames. See [CLI reference](docs/user-guide.md#5-cli-reference).
- `anomalib-export` — export segmented panel crops in anomalib Folder layout
  for external training. See
  [CLI reference](docs/user-guide.md#5-cli-reference).
- `anomalib-run` — research-only anomalib train/predict path that writes normal
  project artifacts so the results can be compared with the in-tree methods.
  See [CLI reference: `anomalib-run`](docs/user-guide.md#thermal-anomaly-anomalib-run).
- `--describe` — print the capabilities manifest of methods and parameters. See
  [Capabilities manifest](docs/user-guide.md#11-capabilities-manifest---describe).
- `--version` — print the installed tool version. See
  [CLI reference](docs/user-guide.md#5-cli-reference).

## Workflow Guide

- Basic inspection / triage: run `thermal-anomaly run`, then open
  `report.html`. See [Basic run](docs/user-guide.md#3-basic-run) and
  [Reading the outputs](docs/user-guide.md#4-reading-the-outputs).
- Method comparison on the same corpus: use `run --methods ...`, then
  `compare`. See
  [Method comparison](docs/user-guide.md#8-method-comparison-compare).
- Sensitivity testing on a normal-heavy corpus: use `inject` when false-positive
  counts alone are not enough. See
  [Synthetic sensitivity testing](docs/user-guide.md#9-synthetic-sensitivity-testing-inject).
- Full top-method evaluation: use `bakeoff` to execute the current locked
  evaluation plan. See
  [Bakeoff workflow](docs/user-guide.md#10-bakeoff-workflow-bakeoff).
- Single-image pipeline debugging: use `pipeline-demo` to see the executed
  profile → preprocess → segment → score path, with per-step values and image
  artifacts. Example:
  `uv run thermal-anomaly pipeline-demo --input input/task_images/92/thermal/tt/20260618_182627_567.png`
  → `outputs/pipeline-demo/trace.json`,
  `outputs/pipeline-demo/pipeline-demo.html`,
  `outputs/pipeline-demo/trace_assets/`.
- Debugging and config authoring: see
  [Common scenarios](docs/user-guide.md#12-common-scenarios) for single-process
  runs, saving effective config, and controlling debug PNG output.

## Status

Full pipeline implemented (Phase 1 complete): load → profile → preprocess →
segment → score → characterize → report. Outputs: per-frame overlay PNGs,
`detections.json`, `detections.csv`, `run.json` manifest, and `report.html`.
