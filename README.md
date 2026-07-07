# Thermal Anomaly Detector

Detect hot, on-panel thermal anomalies in a paired thermal/RGB solar-panel image
corpus.

This project exists because the obvious approach does not work on the supplied
data. The thermal frames are non-radiometric 8-bit images captured from a
ground-oblique angle. Hot grass, people, posts, panel frames, and perspective
merged modules can look brighter than the real targets. A useful detector must
first isolate the panel inner area, then look for relative hot spots inside that
area.

## Current Status

The project is mid-redesign under ADR-0009.

- The original thermal-only classical segmentation path runs, but it does not
  reliably isolate panels on the real corpus. It is kept as an explicit fallback
  and research baseline.
- The new target path is **SAM-on-RGB segmentation**: segment panels in the paired
  RGB image, strip the panel frame/border, warp the accepted masks into thermal
  coordinates with an RGB-to-thermal homography, then score only the thermal panel
  interior.
- The SAM backend, registration artifacts, loud skip contract, and report/demo
  observability are implemented, but the approach still needs the Q2/Q1 human
  validation gates in `roadmap.md`.
- The bundled default config currently uses `segment.backend =
  "classical_thermal"` so a clone-and-run works without a GPU checkpoint. Use an
  override config to exercise `sam_rgb`.

Durable decisions live in:

- [requirements](docs/requirements/thermal-anomaly-detector.md)
- [pipeline design](docs/design/pipeline-architecture.md)
- [ADR-0009](docs/adr/0002-decision-log.md)
- [operator guide](docs/user-guide.md)

## Installation

Python 3.12 is required.

```bash
uv sync
uv run thermal-anomaly --version
```

For the SAM/GPU path, install the optional GPU dependencies and place the chosen
checkpoint under `checkpoints/`:

```bash
uv pip install -e '.[gpu]' --extra-index-url https://download.pytorch.org/whl/cu130
```

The verified development target is WSL2 with CUDA and an RTX 3070. CPU execution
is fine for the classical path; SAM inference is intended for CUDA.

## Generic Batch Run

Use `run` for normal corpus processing. It recursively discovers thermal frames,
pairs RGB images when present, profiles quality, preprocesses, segments, scores,
characterizes detections, and writes browser-readable and machine-readable
outputs.

```bash
uv run thermal-anomaly run --input input/task_images/92
```

Typical output:

```text
outputs/
  run.json              # run manifest: config, counts, per-frame records
  detections.json       # flat machine-readable detection list
  detections.csv        # spreadsheet-friendly detection table
  report.html           # static report; open directly in a browser
  report_assets/        # copied RGB/overlay assets used by the report
  cache/                # keyed preprocessing cache
```

Use `--out` to keep runs separate:

```bash
uv run thermal-anomaly run \
  --input input/task_images/92 \
  --out outputs/baseline-classical
```

Use `--label` when several runs share one parent directory:

```bash
uv run thermal-anomaly run \
  --input input/task_images/92 \
  --out outputs/experiments \
  --label baseline

# writes outputs/experiments/baseline/run.json,
# outputs/experiments/baseline/report.html, etc.
```

What the batch run gives you:

- A static `report.html` for quick inspection of frame overlays and detections.
- `run.json` for exact reproducibility and downstream tooling.
- `detections.json` / `detections.csv` for review, sorting, and later comparison.
- Per-frame warnings for skipped or degraded frames instead of silently trusting
  bad inputs.

## SAM-on-RGB Run Example

The SAM path needs a config override because the default config intentionally
stays clone-and-run friendly. Create a small override such as:

```json
{
  "segment": {
    "backend": "sam_rgb",
    "sam": {
      "model": "checkpoints/sam2_b.pt",
      "device": "cuda",
      "prompt_mode": "box_exemplar",
      "failure_policy": "skip_frame"
    }
  }
}
```

Then run:

```bash
uv run thermal-anomaly run \
  --input input/task_images/92 \
  --config sam-rgb.json \
  --out outputs/sam-rgb-validation
```

With `sam_rgb`, `run` also emits registration records and per-frame register gate
JSON artifacts because segmentation consumes the RGB-to-thermal homography. Frames
with missing RGB, failed registration, unavailable SAM, or zero accepted masks are
flagged/skipped instead of being scored full-frame.

## Pipeline Demo Run

Use `pipeline-demo` when one frame needs explanation. It runs the same pipeline
entry points as `run`, but writes a trace page with stage-by-stage values and
artifacts. This is the main tool for the ADR-0009 validation gates.

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png \
  --out outputs/pipeline-demo
```

Typical output:

```text
outputs/pipeline-demo/
  pipeline-demo.html    # static inspection page for this frame
  trace.json            # machine-readable trace behind the page
  trace_assets/         # preprocess, register, segment, score, overlay artifacts
```

What the demo gives you:

- The actual executed path: profile -> preprocess -> register -> segment -> score
  -> characterize.
- A `register` trace with the RGB-to-thermal homography, convergence state, edge
  overlay, and Q2 gate JSON.
- Segment artifacts showing module masks and, for `sam_rgb`, the normalized Q1
  mask contract used to compare prompts/backends.
- A compact way to answer "why did this frame detect something?" or "why was it
  skipped?" without reading the whole batch report.

Run the demo with the SAM override to inspect the redesign path on one validation
frame:

```bash
uv run thermal-anomaly pipeline-demo \
  --input input/task_images/92/thermal/tt/20260618_182627_567.png \
  --config sam-rgb.json \
  --out outputs/pipeline-demo-sam
```

## Main Commands

- `run` — batch process an image directory and write `run.json`,
  `detections.json`, `detections.csv`, and `report.html`.
- `pipeline-demo` — inspect one thermal frame through the real pipeline with
  trace artifacts.
- `compare` — compare several method outputs from a comparison directory.
- `compare-q1` — compare normalized SAM-on-RGB Q1 prompt runs (mask count,
  area-fraction, quad-plausibility, optional hand-label IoU) for the Q1 gate.
- `inject` — synthetic hotspot sensitivity sweep.
- `bakeoff` — locked research evaluation workflow.
- `patchcore-build`, `anomalib-export`, `anomalib-run` — research paths retained
  until the SAM rollout has accepted metrics.
- `--describe` — print the method/config capability manifest.

The research-platform commands are useful for measuring before/after quality, but
the main product path is `run` plus `pipeline-demo`.

## Technical Decisions

- **Panel gating first.** The detector is designed around suppressing off-panel
  heat. Scoring a whole frame creates false positives on this corpus.
- **RGB is the segmentation source.** The cell grid and panel boundaries are much
  clearer in RGB than in non-radiometric thermal frames.
- **Homography, not resize.** RGB and thermal have different resolution and field
  of view, so RGB masks must be transferred through a calibrated RGB-to-thermal
  transform.
- **Loud failure over silent fallback.** If the primary path cannot find accepted
  panel instances, the frame is skipped/flagged. Full-frame fallback is allowed
  only as an explicit classical/no-GPU debug choice.
- **Dimensionless scoring.** The corpus is 8-bit relative intensity, not calibrated
  Celsius, so scores are local, robust, and relative.
- **Static artifacts.** Reports and demos are plain files so results can be opened,
  shared, and reviewed without a web server.

## Development

Run the test suite:

```bash
uv run pytest
```

Useful focused checks while working on the redesign:

```bash
uv run pytest -q tests/test_register.py tests/test_segment.py tests/test_trace_explain.py
```

See `activeContext.md` for the current next step and `roadmap.md` for the active
validation sequence.
