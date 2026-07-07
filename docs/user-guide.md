# User Guide — Thermal Anomaly Detector

> **⚠️ Mid-redesign (ADR-0009/ADR-0010).** The SAM-on-RGB backend and registration
> guard exist, but the default operator path remains gated by Q2/Q1 validation.
> Classical segmentation does not solve the real corpus; treat classical run
> instructions as legacy/no-GPU reference until the roadmap validation slices pass.
> Current plan: `roadmap.md`, `activeContext.md`, ADR-0009, ADR-0010.

Detect hot, on-cell thermal anomalies in solar panel imagery from a directory
of 8-bit thermal PNGs, with paired RGB. The tool produces detection
overlays, a per-detection CSV/JSON, and a self-contained HTML report.

---

## Contents

1. [Installation](#1-installation)
2. [Input layout](#2-input-layout)
3. [Basic run](#3-basic-run)
4. [Reading the outputs](#4-reading-the-outputs)
5. [CLI reference](#5-cli-reference)
6. [Configuration](#6-configuration)
7. [Presets](#7-presets)
8. [Method comparison (`compare`)](#8-method-comparison-compare)
9. [Synthetic sensitivity testing (`inject`)](#9-synthetic-sensitivity-testing-inject)
10. [Bakeoff workflow (`bakeoff`)](#10-bakeoff-workflow-bakeoff)
11. [Pipeline demo (`pipeline-demo`)](#11-pipeline-demo-pipeline-demo)
12. [Capabilities manifest (`--describe`)](#12-capabilities-manifest---describe)
13. [Common scenarios](#13-common-scenarios)
14. [Troubleshooting](#14-troubleshooting)

---

## 1. Installation

Requires Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
git clone <repo>
cd thermal-anomaly-detector
uv sync
```

Verify:

```bash
uv run thermal-anomaly --version
```

---

## 2. Input layout

Point `--input` at any directory. The tool recurses into it and picks up every
`.png` as a thermal frame. RGB visible images (`.jpg` / `.jpeg`) are paired
automatically when they share a stem with the thermal file and live under a
directory named `rgb`, `visible`, or `rgb_images`.

```
input/
  site-A/
    frame001.png          # thermal
    frame002.png
    rgb/
      frame001.jpg        # paired RGB (same stem)
      frame002.jpg
  site-B/
    thermal/
      panel_01.png
    visible/
      panel_01.jpg
```

RGB pairing is best-effort. A thermal frame without a matching RGB still runs
through the full pipeline; its detection record carries `rgb_paired: false`.

**Supported thermal format:** 8-bit grayscale PNG (white-hot polarity by
default — bright pixels are hot). Radiometric (16-bit / CSV temperature) is
not yet supported.

---

## 3. Basic run

```bash
uv run thermal-anomaly run --input input/site-A
```

This discovers all `.png` files under `input/site-A`, processes them, and
writes results to `outputs/` (the default output directory).

```
outputs/
  run.json          # full results manifest
  detections.json   # flat list of every detection
  detections.csv    # same, as spreadsheet-ready CSV
  report.html       # self-contained HTML report (open in any browser)
  report_assets/    # copied sample RGBs used by report.html when present
  preprocess/       # debug signal PNGs for the first 6 frames
  segment/          # segmentation overlay PNGs
  score/            # detection overlay PNGs
```

Open `outputs/report.html` directly in a browser — no server needed.

### Specify an output directory

```bash
uv run thermal-anomaly run --input input/site-A --out results/run-01
```

### Label a run

A label is a human-readable name that scopes the output into a subdirectory
and is recorded in `run.json` alongside the config hash. Useful for comparing
runs later.

```bash
uv run thermal-anomaly run --input input/site-A --out results --label baseline
# → results/baseline/run.json, results/baseline/report.html, …
```

---

## 4. Reading the outputs

### `run.json` — results manifest

The machine-readable source of truth for the entire run. Key fields:

```json
{
  "run_id":       "run_20240615_143022_a1b2c3",
  "tool_version": "0.4.0",
  "config_hash":  "sha256 of the effective merged config",
  "config_label": "baseline",
  "counts": {
    "frames":               42,
    "rgb_paired":           38,
    "skipped":               1,
    "degraded_segmentation": 2,
    "quality_flagged":       3,
    "detections":           17,
    "frames_with_detections": 9
  },
  "warnings": [ ... ],
  "frames":   [ ... ]
}
```

Each entry in `frames` carries:

| Field | Meaning |
|-------|---------|
| `frame_id` | Stable id (path relative to input root, no extension) |
| `status` | `"ok"` or `"skipped"` (undecodable frame) |
| `profile` | Image-quality grades: sharpness / saturation / contrast |
| `preprocess` | Polarity resolved, valid-pixel fraction, robust stats |
| `segment` | Module count, confidence, whether degraded mode fired |
| `score` | Candidate count, peak z-score, channels fused |
| `detections` | List of characterized detections (see below) |
| `artifacts` | Relative paths to debug PNGs (first N frames only) |

### `detections.json` / `detections.csv`

Flat list of every detection across all frames — the primary export for
downstream analysis. One row per detection.

**Key detection fields:**

| Field | Type | Meaning |
|-------|------|---------|
| `detection_id` | string | `frame_id/module_id/dNN` — stable, unique |
| `frame_id` | string | Source frame |
| `module_id` | string | Panel module the detection belongs to |
| `location_scope` | string | `panel_only` or `outside_panel_scope` |
| `extent` | string | Geometry-derived type (see table below) |
| `severity_bucket` | string | `low` / `med` / `high` — corpus-relative |
| `severity_score` | float | Continuous score (`intensity^1.0 × extent^0.25`) |
| `bbox_px` | `[x,y,w,h]` | Pixel bounding box |
| `bbox_norm` | `[x,y,w,h]` | Normalized to `[0,1]` |
| `maps_to` | string | Heuristic IEC / RaptorMaps label |
| `rgb_paired` | bool | Whether a visible frame was available |
| `channel_hits` | object | Which scoring channels fired |

**Extent buckets:**

| `extent` | Meaning |
|----------|---------|
| `hot-spot` | Compact anomaly, ≤2% of module area |
| `diffuse-patch` | Warm diffuse area, 2–25% of module |
| `partial-band` | Elongated band (bypass diode pattern) |
| `module-wide` | Anomaly covering >25% of module |
| `region` | Degraded mode — no module mask, small area |
| `large-region` | Degraded mode — large area |

`location_scope: panel_only` means the detection was constrained to segmented
panel area. `location_scope: outside_panel_scope` means segmentation degraded
and the detector fell back to full-frame context, so the hit is not safely
restricted to panel area. These degraded detections also carry
`low_confidence_taxonomy: true`. Under ADR-0009 this full-frame fallback only
occurs on the classical path with `segment.classical_fallback_allowed = true`;
the primary `sam_rgb` path skips/flags such frames instead.

### `report.html` — static HTML report

Open it in any browser. It shows:
- Run summary (frame counts, detection totals, warnings)
- Per-frame overlay cards (preprocess signal + detection boxes) for the
  first N sample frames
- Detection table sorted by descending severity
- A `Location scope` filter for `panel_only` vs `outside_panel_scope`

The report links to the debug PNGs by relative path, so it must stay alongside
the `preprocess/`, `segment/`, and `score/` subdirectories. When sampled RGB
images exist, the report copies them under `report_assets/rgb/` so opening
`report.html` from disk does not need to reach back into the input tree.

### Debug PNGs (first N frames)

Written for the first `output.sample_count` frames (default: 6):

| Path | Contents |
|------|----------|
| `preprocess/<stem>_faithful.png` | Robust-normalized signal |
| `preprocess/<stem>_clahe.png` | CLAHE-enhanced parallel layer |
| `segment/<stem>_modules.png` | Module bounding boxes (green = ok, yellow = degraded) |
| `score/<stem>_detections.png` | Module boxes + red candidate boxes |

---

## 5. CLI reference

### `thermal-anomaly run`

```
thermal-anomaly run --input DIR [options]

Required:
  --input DIR         Images directory (recursive thermal autodiscovery)

Options:
  --out DIR           Output directory (default: outputs/)
  --config FILE       User config (JSON or YAML), merged over bundled defaults
  --methods LIST      Comma-separated scorer methods to compare as variants
                      (e.g. "zscore,white_tophat"); see --describe
  --label NAME        Human-readable run label; outputs go to <out>/<label>/
  --save-config PATH  Write the effective merged config (JSON) to PATH before
                      running — useful for authoring preset files
```

### `thermal-anomaly compare`

```
thermal-anomaly compare --runs DIR [--out DIR]

  --runs DIR   Directory holding per-variant subdirs (each with run.json)
  --out  DIR   Output dir for comparison.json + comparison.html
               (default: same as --runs)
```

### `thermal-anomaly compare-q1`

Compare normalized SAM-on-RGB **Q1** prompt runs. Point it at a directory of
per-prompt run dirs (each with a `run.json` carrying the normalized Q1 mask
artifact) — e.g. `"solar panel"` vs `"photovoltaic module"` vs image-exemplar —
and it aggregates mask count, area-fraction distribution, quad-plausibility pass
rate, and optional hand-label IoU into `q1-comparison.json` + HTML. This is the
objective ranking surface for the Q1 SAM-isolation gate (ADR-0009); it does not
itself decide Q1.

```
thermal-anomaly compare-q1 --runs DIR [--out DIR]

  --runs DIR   Directory of per-prompt run dirs (each with run.json),
               or a single run output dir
  --out  DIR   Output dir for q1-comparison.json + HTML
               (default: same as --runs)
```

### `thermal-anomaly inject`

Synthetic sensitivity sweep. The command preprocesses and segments the input
frames, adds one artificial hotspot per frame at a panel-valid location, reruns
scoring, and writes a `sensitivity_curve.json` summary. Use it when your corpus
is normal-heavy and `compare` alone cannot tell you how weak an anomaly a method
can still detect. For the deeper rationale, see
[`docs/research/evaluation-strategy.md`](docs/research/evaluation-strategy.md#pillar-2--synthetic-anomaly-injection-the-only-real-recall-signal).

```text
thermal-anomaly inject --input DIR [--out DIR] [options]

Required:
  --input DIR         Images directory (same as `run --input`)

Options:
  --out DIR           Output dir for `sensitivity_curve.json`
                      (default: config output.dir)
  --config FILE       User config (JSON or YAML), merged over bundled defaults
  --deltas LIST       Comma-separated injection amplitudes to sweep
```

### `thermal-anomaly bakeoff`

Runs the current locked evaluation cycle in one command: multi-variant `run`,
then `compare`, then one `inject` sweep per preset. This is the operator-facing
entry point for the current top-method comparison work, not a generic workflow
builder. It resumes by skipping expected artifacts that already exist unless
`--force` is supplied. The artifact contract lives in
[`docs/research/algorithm-bakeoff-runbook.md`](docs/research/algorithm-bakeoff-runbook.md).

```text
thermal-anomaly bakeoff --input DIR [--out DIR] [--force]

Required:
  --input DIR         Images directory for the bakeoff corpus

Options:
  --out DIR           Bakeoff output root
                      (default: outputs/phase3-bakeoff)
  --force             Rerun all bakeoff phases even if outputs already exist
```

### `thermal-anomaly patchcore-build`

Builds the thin in-tree PatchCore memory bank from mostly normal frames so the
`patchcore` scorer can be run later with `score.patchcore.bank_path`.

```text
thermal-anomaly patchcore-build --input DIR --out FILE [options]
```

Typical workflow:

```bash
uv run thermal-anomaly patchcore-build \
  --input input/normal-frames \
  --out artifacts/patchcore-normal-bank.npz

uv run thermal-anomaly run \
  --input input/inspection-frames \
  --config patchcore-config.json
```

### `thermal-anomaly anomalib-export`

Exports segmented panel crops into anomalib Folder layout (`dataset/`,
`data.yaml`, and `export.json`) for external anomalib training or inspection.

```text
thermal-anomaly anomalib-export --input DIR --out DIR [options]
```

### `thermal-anomaly anomalib-run`

Research-only anomalib PatchCore / PaDiM flow. This command exports segmented
panel crops, runs anomalib train/predict, and writes normal project artifacts
(`run.json`, `detections.json`, `report.html`) so `compare` can read them.

```bash
uv run --extra research thermal-anomaly anomalib-run \
  --input input/site-A \
  --out results/anomalib-patchcore \
  --model patchcore
```

```text
thermal-anomaly anomalib-run --input DIR --out DIR [options]

Required:
  --input DIR         Images directory of mostly-normal frames
  --out DIR           Output dir for export/, workspace/, and run artifacts

Options:
  --model NAME        patchcore | padim   (default: patchcore)
  --device DEVICE     cpu | auto          (default: cpu)
  --config FILE       User config (JSON or YAML), merged over bundled defaults
```

### `thermal-anomaly pipeline-demo`

Single-image pipeline inspection. Use this when a batch `report.html` tells you
that something fired or got missed, but you need to see the real executed
pipeline path for one frame instead of guessing from the summary artifacts.
Unlike `run`, this is a debug/understanding surface: it writes a step-by-step
trace page and the intermediate images behind it.

Representative command:

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png
```

Outputs:

```
outputs/pipeline-demo/
  trace.json           # machine-readable stage/sub-step trace
  pipeline-demo.html   # static page over the executed trace
  trace_assets/        # per-step images linked by the HTML page
```

The page is useful because it shows, for one real frame:
- which stages ran (`profile`, `preprocess`, `segment`, `geometry`, `score`,
  `characterize`)
- the scalar values each traced sub-step recorded
- the actual masks/maps/overlays produced during execution
- a per-step explainer (what/why/how, code path, and parameters) for every
  executed sub-step

The quad/polygon panel-geometry steps (3.5–3.7: component reopen → quad fit/IoU →
perspective rectification) run **by default**; pass `--no-geometry` to skip them.

This makes it the fastest way to answer “why did this frame detect something?”
or “why did segmentation/scoring behave like that?” without running a full
corpus again.

```text
thermal-anomaly pipeline-demo --input FILE [options]

Required:
  --input FILE        One thermal image file to inspect

Options:
  --out DIR           Output root (default: <config output.dir>/pipeline-demo)
  --config FILE       User config (JSON or YAML), merged over bundled defaults
  --methods LIST      Comma-separated scorer methods to fan out as single-image
                      variants, matching `run --methods`
  --no-geometry       Skip the quad/polygon panel-geometry steps (3.5–3.7),
                      which otherwise run by default
```

With `--methods`, the command writes one demo per requested scorer variant plus
the default fused variant:

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png \
  --methods zscore,white_tophat
```

```
outputs/pipeline-demo/
  zscore/pipeline-demo.html
  white_tophat/pipeline-demo.html
  default/pipeline-demo.html
```

### `thermal-anomaly --describe`

Prints the capabilities manifest (steps × methods × parameters × defaults) as
JSON to stdout. Useful for discovering valid method names and all tunable
parameters.

```bash
uv run thermal-anomaly --describe | python -m json.tool | less
```

### `thermal-anomaly --version`

Prints the tool version.

---

## 6. Configuration

All parameters have working defaults in `thermal_anomaly/config.json`. You only
need a config file when you want to override something.

### Config file format

JSON or YAML. Only the keys you supply are merged over the defaults — you do
not need to repeat the full config.

```json
{
  "preprocess": {
    "polarity": "black_hot"
  },
  "score": {
    "zscore": { "z_thresh": 4.0 }
  }
}
```

```bash
uv run thermal-anomaly run --input input/site-A --config my-config.json
```

### Discovering the effective config

Use `--save-config` to dump the fully-merged config before a run, so you can
inspect every parameter and use the file as a starting point for a preset:

```bash
uv run thermal-anomaly run --input input/site-A \
  --config my-config.json \
  --save-config effective.json
```

### Important parameters

**Segmentation backend** (`segment.backend`, default `classical_thermal`)

The primary redesign switch (ADR-0009). One backend is selected, not an OR-fused
list.

| Value | Behavior |
|-------|----------|
| `classical_thermal` | (default) thermal-only classical segmenters (intensity-band + geometric) with the ADR-0008 quad geometry. Clone-and-run, no GPU/checkpoint. The explicit **no-GPU fallback**, not the target path. |
| `sam_rgb` | SAM on the paired RGB image → per-module masks → frame/border stripped → warped into thermal via the RGB→thermal homography (`register`). Requires a GPU checkpoint and a paired RGB image. The **primary target path**. |

Under `sam_rgb`, a frame with **zero accepted panel instances** (missing RGB,
failed/non-converged registration, SAM unavailable, or all masks rejected) is a
**loud skip/flag** with no scoring candidates — it is never scored full-frame.
The only way to keep the old full-frame degraded behavior is to opt in
explicitly:

```json
{ "segment": { "classical_fallback_allowed": true } }
```

**SAM options** (`segment.sam.*`, used when `backend = "sam_rgb"`)

```json
{
  "segment": {
    "backend": "sam_rgb",
    "sam": {
      "model": "checkpoints/sam2_b.pt",
      "device": "cuda",
      "prompt_mode": "box_exemplar",
      "text_prompts": ["solar panel", "photovoltaic module"],
      "confidence_threshold": 0.25,
      "min_mask_area_frac": 0.001,
      "max_mask_area_frac": 0.25,
      "failure_policy": "skip_frame"
    }
  }
}
```

**Registration** (`register.*`)

Bridges RGB→thermal so an RGB-space mask can be warped into thermal pixels. Only
consumed when `segment.backend = "sam_rgb"`; classical runs skip it. `method` is
`ecc_edges` (cross-modal edge alignment, seeded by scale) or `correspondences`
(hand-clicked RGB↔thermal panel-face pairs). A non-converged estimate returns a
flagged scale-only `H` that mask transfer **refuses** — it never warps on a bad
`H`. The per-frame Q2 gate JSON (reprojection error, depth-band stratification,
residual vectors, timing status, inset-margin comparison) is written under the
run output for review.

**Polarity** (`preprocess.polarity`)

| Value | Use when |
|-------|----------|
| `white_hot` | (default) bright pixels are hot — most uncalibrated cameras |
| `black_hot` | dark pixels are hot — inverted palette |
| `auto` | heuristic from distribution skew; unreliable if the scene is mostly warm |

**Z-score threshold** (`score.zscore.z_thresh`, default `3.5`)

Controls how many MADs above the per-module median a pixel must be to count as
hot. Raise it to reduce false positives; lower it to increase sensitivity.

```json
{ "score": { "zscore": { "z_thresh": 4.5 } } }
```

**Fusion channels** (`score.fuse_channels`, default `["zscore", "white_tophat"]`)

Channels are OR-fused. Valid choices: `zscore`, `white_tophat`, `otsu`,
`cell_grid`, `patchcore`.
`otsu` is recorded on every candidate but excluded from default fusion because
it is unreliable at low contrast.

```json
{ "score": { "fuse_channels": ["zscore"] } }
```

**PatchCore memory bank** (`score.patchcore.bank_path`)

The in-tree `patchcore` scorer only works against a prebuilt normal-memory bank.
Build it once from mostly normal frames, then point the scorer at that `.npz`
file. If `bank_path` is null or missing, the scorer warns and skips PatchCore
instead of trying to build a bank from the frame being scored.

```json
{
  "score": {
    "fuse_channels": ["patchcore"],
    "patchcore": {
      "bank_path": "artifacts/patchcore-normal-bank.npz",
      "patch_size": 8,
      "anomaly_thresh": 0.4
    }
  }
}
```

**Severity cut-points** (`characterize.severity.cut_points`)

By default severity buckets (`low` / `med` / `high`) are assigned by corpus
percentiles (50th and 80th). Override with fixed absolute thresholds to get
consistent bucketing across independent runs:

```json
{ "characterize": { "severity": { "cut_points": [2.0, 8.0] } } }
```

**Parallelism** (`runtime.process_count`, default `4`)

Number of worker processes. Set to `1` to disable multiprocessing (useful for
debugging or single-frame runs):

```json
{ "runtime": { "process_count": 1 } }
```

**Debug sample count** (`output.sample_count`, default `6`)

Number of leading frames for which debug PNGs are written. Set to `0` to skip
PNGs entirely, or to a large number to get PNGs for all frames:

```json
{ "output": { "sample_count": 0 } }
```

---

## 7. Presets

The `presets/` directory contains ready-made config snippets for common
configurations:

| File | What it does |
|------|-------------|
| `presets/default-ensemble.json` | Explicit default: `zscore + white_tophat` on the `faithful` signal |
| `presets/zscore-only.json` | Single-channel z-score — fastest, fewest false positives |
| `presets/zscore-plus-otsu.json` | Fuse z-score + Otsu — higher recall, noisier |
| `presets/clahe-signal.json` | Drive all channels off the CLAHE layer instead of faithful signal |
| `presets/sam-q1-solar-panel.json` | SAM-on-RGB with the `"solar panel"` text prompt (Q1 prompt A/B) |
| `presets/sam-q1-photovoltaic-module.json` | SAM-on-RGB with the `"photovoltaic module"` text prompt (Q1 prompt A/B) |
| `presets/sam-q1-image-exemplar.json` | SAM-on-RGB image-exemplar prompt mode (Q1 prompt A/B) |

Use a preset with `--config`:

```bash
# Tightest, fastest: z-score only
uv run thermal-anomaly run --input input/site-A \
  --config presets/zscore-only.json \
  --out results/zscore-only

# Higher recall: z-score + Otsu
uv run thermal-anomaly run --input input/site-A \
  --config presets/zscore-plus-otsu.json \
  --out results/zscore-otsu
```

You can layer a preset with a further override:

```bash
# z-score only, but raise the threshold to 4.5
uv run thermal-anomaly run --input input/site-A \
  --config presets/zscore-only.json \
  --config overrides.json          # not yet supported — merge manually for now
```

> Currently only one `--config` file is accepted. To combine a preset with an
> override, copy the preset and add your keys to it.

---

## 8. Method comparison (`compare`)

Use `--methods` to run multiple scorer variants in one pass (preprocess and
segment run once; only scoring fans out). Each variant gets its own
subdirectory.

```bash
uv run thermal-anomaly run \
  --input input/site-A \
  --out results/comparison \
  --methods zscore,white_tophat,otsu
```

Output layout:

```
results/comparison/
  zscore/          # single-channel z-score variant
    run.json
    report.html
    detections.csv
  white_tophat/    # single-channel top-hat variant
    run.json
    ...
  otsu/            # single-channel Otsu variant
    run.json
    ...
  default/         # full default ensemble (zscore + white_tophat)
    run.json
    ...
```

Then generate the comparison scorecard:

```bash
uv run thermal-anomaly compare --runs results/comparison
```

This writes `comparison.json` and `comparison.html` into `results/comparison/`
and prints a table:

```
Method          FP/frame mean  FP/frame p95  Detections  Agree/default
zscore                  0.312            2.0         312          0.841
white_tophat            0.489            3.0         489          0.703
otsu                    1.204            7.0        1204          0.521
default                 0.401            2.0         401            N/A
```

**Columns:**
- `FP/frame mean` — mean detections per ok frame (on a normal-heavy corpus,
  most are likely false positives)
- `FP/frame p95` — 95th-percentile spike detector
- `Detections` — total across the run
- `Agree/default` — Jaccard agreement with the default ensemble (fraction of
  frames where both fired or both were silent)

---

## 9. Synthetic sensitivity testing (`inject`)

`inject` is the controlled sensitivity side of evaluation. Instead of waiting
for a rare real anomaly to appear in the corpus, it modifies a copy of each
mostly normal frame by inserting a synthetic hotspot, reruns scoring, and
records how often the method detects that injected region.

Use it to answer questions that `compare` cannot answer by itself:

- How faint can an anomaly be before a method stops detecting it?
- Does `cell_grid` pick up weak warm-cell patterns earlier than `zscore`?
- Does `patchcore` buy enough extra sensitivity to justify its runtime cost?

This is not a substitute for reviewing the real-corpus outputs from `run` and
`compare`. It is a second axis. In practice:

- `compare` tells you how noisy a method is on the corpus you actually have.
- `inject` tells you how sensitive that method is under controlled perturbation.

Example:

```bash
uv run thermal-anomaly inject \
  --input input/task_images \
  --config presets/zscore-only.json \
  --out results/inject-zscore
```

Result:

```
results/inject-zscore/
  sensitivity_curve.json
```

Read `sensitivity_curve.json` as a compact per-method curve. Lower minimum
detectable amplitude generally means better sensitivity, but it does not make a
method "better" on its own if the corresponding `compare` run is too noisy.

For the evaluation rationale, see
[`docs/research/evaluation-strategy.md`](docs/research/evaluation-strategy.md#pillar-2--synthetic-anomaly-injection-the-only-real-recall-signal).

---

## 10. Bakeoff workflow (`bakeoff`)

`bakeoff` is the current one-command evaluation workflow for the Phase 3
top-method comparison. It exists so you do not have to manually run the locked
sequence from the runbook step by step.

What it does:

1. Runs a multi-variant `run` for `zscore`, `white_tophat`, `otsu`,
   `cell_grid`, `patchcore`, plus `default`.
2. Runs `compare` over the generated variant directories.
3. Runs one `inject` sweep per single-method preset plus the default ensemble.

Because of step 3, `bakeoff` appears to "run things several times". That is
expected: those later runs are the synthetic sensitivity sweeps, not repeated
full-corpus comparison passes.

Example:

```bash
uv run thermal-anomaly bakeoff --input input/task_images
```

Output layout:

```
outputs/phase3-bakeoff/
  core/
    zscore/
    white_tophat/
    otsu/
    cell_grid/
    patchcore/
    default/
    comparison.json
    comparison.html
  inject/
    default/sensitivity_curve.json
    zscore/sensitivity_curve.json
    white_tophat/sensitivity_curve.json
    otsu/sensitivity_curve.json
    cell_grid/sensitivity_curve.json
    patchcore/sensitivity_curve.json
```

Resume behavior:

- rerunning the same command skips phases whose expected artifacts already exist
- pass `--force` to rerun all phases from scratch

For the locked method set, artifact expectations, and review questions, see
[`docs/research/algorithm-bakeoff-runbook.md`](docs/research/algorithm-bakeoff-runbook.md).

---

## 11. Pipeline demo (`pipeline-demo`)

If you need to understand one specific frame, use `pipeline-demo` instead of a
full corpus run. This command executes the same pipeline stages as `run` for a
single image and writes a static HTML explainer over the real trace output.

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png
```

You should expect:

- `outputs/pipeline-demo/trace.json` — one record per traced stage/sub-step
- `outputs/pipeline-demo/pipeline-demo.html` — readable static inspection page
- `outputs/pipeline-demo/trace_assets/` — linked masks, maps, and overlays
- `outputs/pipeline-demo/quad-prototype.json` + `geometry/` — quad/polygon
  panel-geometry review artifacts (default; omitted with `--no-geometry`)

Use it when:
- a detection in `report.html` looks surprising and you want the exact path
- segmentation quality is in doubt on one frame
- you are tuning config and need quick feedback on one representative image

This is intentionally narrower than `run`: one image, but much deeper
visibility into what happened.

## 12. Capabilities manifest (`--describe`)

```bash
uv run thermal-anomaly --describe
```

Returns a JSON document listing every pipeline step, its selectable methods,
and every tunable parameter with its type, default, and constraints. Use it to:

- Discover valid method names for `--methods`
- See all parameters and their allowed ranges before writing a config file

Example (excerpt):

```json
{
  "steps": [
    {
      "name": "score",
      "methods": [
        { "name": "zscore",       "enabled_by_default": true,  "implemented": true },
        { "name": "white_tophat", "enabled_by_default": true,  "implemented": true },
        { "name": "otsu",         "enabled_by_default": false, "implemented": true },
        { "name": "cell_grid",    "enabled_by_default": false, "implemented": true },
        { "name": "patchcore",    "enabled_by_default": false, "implemented": true },
        { "name": "anomalib_patchcore", "enabled_by_default": false, "implemented": false },
        { "name": "padim",        "enabled_by_default": false, "implemented": false }
      ],
      "params": [
        { "path": "zscore.z_thresh", "type": "number", "default": 3.5,
          "exclusiveMinimum": 0 },
        ...
      ]
    }
  ]
}
```

Methods with `implemented: false` are research stubs — they appear in the
manifest but cannot be selected via `--methods`.

---

## 13. Common scenarios

### Black-hot camera

```json
{ "preprocess": { "polarity": "black_hot" } }
```

```bash
uv run thermal-anomaly run --input input/ --config black-hot.json
```

### Reduce false positives (noisy site)

Raise the z-score threshold and restrict to a single reliable channel:

```json
{
  "score": {
    "fuse_channels": ["zscore"],
    "zscore": { "z_thresh": 4.5 }
  }
}
```

### Fix severity thresholds across runs

By default buckets are assigned relative to the current run's corpus. Use
fixed cut-points to make `low`/`med`/`high` consistent across independent
runs:

```json
{ "characterize": { "severity": { "cut_points": [2.0, 8.0] } } }
```

### Skip debug PNGs for a large batch

```json
{ "output": { "sample_count": 0 } }
```

### Single-process mode (debugging)

```json
{ "runtime": { "process_count": 1 } }
```

```bash
uv run thermal-anomaly run --input input/single --config single-proc.json
```

Single-process mode is the best first debugging move when you want stable
stdout/stderr ordering or are stepping through one failing frame. Pair it with
`--out` and a tiny corpus or single-frame directory.

### Quickly author a config from the effective defaults

```bash
uv run thermal-anomaly run --input input/site-A --save-config my-preset.json
# Now edit my-preset.json and strip out lines you don't need to change
```

This is the safest way to start a custom preset because it shows the exact
effective config the code is using, not a hand-copied subset from the docs.

### Label + fixed severity for reproducible archiving

```bash
uv run thermal-anomaly run \
  --input input/site-A \
  --out archive/2024-Q3 \
  --label site-A-q3 \
  --config presets/default-ensemble.json
```

### Compare a few scorer methods on the same corpus

Use this when you want a quick false-positive and agreement read without
running the full bakeoff:

```bash
uv run thermal-anomaly run \
  --input input/task_images \
  --out results/comparison \
  --methods zscore,white_tophat,cell_grid

uv run thermal-anomaly compare --runs results/comparison
```

This is the smallest useful evaluation loop when you are deciding whether a new
scorer is worth keeping. See
[Method comparison](#8-method-comparison-compare) for the scorecard columns.

### Run one sensitivity test for a single preset

Use this when a method looks promising in `compare` and you want to understand
how weak an injected anomaly it can still detect:

```bash
uv run thermal-anomaly inject \
  --input input/task_images \
  --config presets/cell-grid-only.json \
  --out results/inject-cell-grid
```

This is usually the right scope for debugging `inject` itself or checking a
single method before committing to the full bakeoff. See
[Synthetic sensitivity testing](#9-synthetic-sensitivity-testing-inject).

### Run the full locked evaluation cycle

```bash
uv run thermal-anomaly bakeoff --input input/task_images
```

Use this when you want the current project-standard evaluation bundle rather
than an ad hoc experiment. It produces both the real-corpus comparison report
and the per-method sensitivity curves. See
[Bakeoff workflow](#10-bakeoff-workflow-bakeoff) and the detailed
[runbook](docs/research/algorithm-bakeoff-runbook.md).

---

## 14. Troubleshooting

**No frames discovered**

The tool looks for `.png` files. Check that your thermal images are PNGs and
that the path passed to `--input` is correct. You can extend the list of
extensions via config:

```json
{ "loader": { "thermal_extensions": [".png", ".tiff"] } }
```

**All frames skipped**

A frame is skipped (not the batch) when it cannot be decoded. Check that the
files are valid images. The warning message in `run.json` / `warnings` lists
the bad frames.

**`error: unknown scorer method(s): ...`**

Run `--describe` to see the list of valid method names for `--methods`. Only
`implemented: true` methods are selectable.

**`error: not a directory: ...` from `compare`**

The `--runs` path must point to a directory that contains per-variant
subdirectories (each holding a `run.json`), or directly to a single run output
dir containing `run.json`.

**Too many detections / high FP rate**

- Raise `score.zscore.z_thresh` (try 4.0–5.0).
- Drop `white_tophat` from `fuse_channels` if small bright artefacts outside
  panels are triggering it.
- Run `compare` with `--methods zscore,white_tophat,otsu` and check which
  channel is responsible.

**Segmentation degraded / skipped on most frames**

Behavior depends on the backend (ADR-0009):

- `segment.backend = "sam_rgb"` (primary path): a frame with zero accepted panel
  instances is a **loud skip/flag** with no scoring candidates — never full-frame
  scored. If most frames skip, inspect the register Q2 gate JSON and the
  normalized Q1 mask artifact via `pipeline-demo` rather than loosening a
  threshold. Full-frame fallback happens only if you set
  `segment.classical_fallback_allowed = true`.
- `segment.backend = "classical_thermal"` (fallback): degraded mode fires when
  the classical segmenter's confidence is below `segment.min_confidence`
  (default 0.3). Such detections carry `low_confidence_taxonomy: true` and use
  absolute frame-area buckets instead of module-relative ones. On this path you
  can lower the threshold to be more permissive:

```json
{ "segment": { "min_confidence": 0.15 } }
```

**Severity all `low` / all `high`**

Severity buckets are corpus-percentile-relative by default, so they always
spread across the run. If you expect a single-detection run to report `high`,
use explicit `cut_points`:

```json
{ "characterize": { "severity": { "cut_points": [1.0, 5.0] } } }
```

**`quality_flagged` count is high**

`quality_flagged` means the IQA profiler graded the frame `poor` on at least
one axis (sharpness, saturation, or contrast). These frames still run through
the pipeline — flagging is advisory only. Warnings appear in `run.json` under
`warnings` with `stage: "profile"`.
