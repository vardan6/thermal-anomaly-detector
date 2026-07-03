# Thermal Anomaly Detector

Detect **hot, on-cell** thermal anomalies on solar panels from a non-radiometric
(8-bit) image corpus with paired RGB.

> **⚠️ Redesign in progress (ADR-0009).** The original classical segmentation flow
> **does not solve the task** on the real ground-oblique corpus — panels are
> perspective trapezoids, adjacent modules merge, and the pipeline silently degrades
> to full-frame scoring (~22 false positives/frame). The project is being rebuilt
> around **SAM-on-RGB panel segmentation + an RGB↔thermal homography transfer**
> (GPU). See `docs/adr/0002-decision-log.md` (ADR-0009),
> `docs/design/pipeline-architecture.md`, and `docs/research/sam-rgb-segmentation.md`.
> The command surface below (`compare`, `inject`, `bakeoff`, `patchcore-build`,
> `anomalib-*`, `--describe`) is **legacy research-platform scaffolding**, parked and
> slated for cleanup once the SAM path is validated — not the working solution.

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

## Inspect one frame (`pipeline-demo`)

To see how a single thermal frame moves through the pipeline — useful for
eyeballing the RGB↔thermal registration and debugging a detection or a miss —
run `pipeline-demo` on one thermal image:

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png \
  --out outputs/pipeline-demo
```

It executes the real path — profile → preprocess → **register** → segment →
score → geometry → characterize — and writes a self-contained trace you open in
a browser:

- `outputs/pipeline-demo/pipeline-demo.html` — the readable page: every step's
  values, parameters, and image artifacts in order.
- `outputs/pipeline-demo/trace.json` — the machine-readable trace behind it.
- `outputs/pipeline-demo/trace_assets/` — the per-step images (e.g. the
  `register` step's warped-RGB-vs-thermal edge overlay with the homography/ECC
  metrics).

`--out` is optional (defaults to `<config output.dir>/pipeline-demo`). Point
`--input` at any thermal frame under `input/task_images/`.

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
  profile → preprocess → register → segment → score → geometry → characterize
  path, with per-step values and image artifacts. See
  [Inspect one frame](#inspect-one-frame-pipeline-demo) above for the command and
  outputs.
- Debugging and config authoring: see
  [Common scenarios](docs/user-guide.md#12-common-scenarios) for single-process
  runs, saving effective config, and controlling debug PNG output.

## Status

**Not working end-to-end.** The classical pipeline (load → profile → preprocess →
segment → score → characterize → report) runs and emits artifacts, but its
**segmentation does not isolate panels** on the real corpus, so detections are
dominated by false positives. Active work = the ADR-0009 SAM-on-RGB redesign, tracked
in `roadmap.md` and `activeContext.md`; validate on 5 frames via `pipeline-demo`
before any full run. Everything outside the core `run` path (research-platform
commands) is legacy pending cleanup.
