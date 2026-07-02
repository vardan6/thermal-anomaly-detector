# Algorithm Bakeoff Runbook — Phase 3

> Concrete execution slice for the current corpus. This file owns the exact
> method set, anomaly scope, temporal policy, configs, commands, and expected
> artifacts for one comparison cycle.

## Goal

Run one repeatable comparison cycle for the current normal-heavy corpus so the
project can narrow methods before resuming UI work.

## Scope locked for this cycle

- In scope anomaly groups:
  - Confirmed: irregular surface object, small fuzzy hot spot, mild warm cell
  - Likely: multi-cell warm cluster, larger diffuse warm patch
  - False-positive pressure case: hardware / connector blobs on rail
- Out of scope for this cycle:
  - Theoretical taxonomy rows (`partial-band`, `module-wide`, string/system)
  - `anomalib_patchcore` and `padim` until the anomalib integration slice exists
  - Temporal persistence as a ranking axis during the first pass

## Method set

Use the currently implemented methods only:

- `zscore`
- `white_tophat`
- `otsu`
- `cell_grid`
- `patchcore`
- `default` ensemble (`zscore + white_tophat`) as the reference variant

## Temporal policy

- Primary bakeoff pass: `temporal.enabled = false`
- Reason: first rank raw per-frame detector behavior, false-positive rate, and
  anomaly coverage before adding a confidence/post-processing layer
- Follow-up after narrowing: temporal may be turned on for the top 2-3 methods,
  but that is a separate slice and not part of this runbook

## Config / preset mapping

These presets are the authoritative single-method configs for this cycle:

| Variant | Preset | Notes |
|---|---|---|
| `default` | `presets/default-ensemble.json` | reference ensemble |
| `zscore` | `presets/zscore-only.json` | strongest current general baseline |
| `white_tophat` | `presets/white-tophat-only.json` | sharp local bright blobs |
| `otsu` | `presets/otsu-only.json` | adaptive threshold cross-check |
| `cell_grid` | `presets/cell-grid-only.json` | weak warm cells / multi-cell clusters |
| `patchcore` | `presets/patchcore-only.json` | thin in-tree ML baseline |

All of them inherit bundled defaults, including `temporal.enabled = false`.

## One comparison cycle

Assume the current corpus lives at `<corpus_dir>`.

### 1. Multi-variant run for FP/agreement review

```bash
uv run thermal-anomaly run \
  --input <corpus_dir> \
  --out outputs/phase3-bakeoff \
  --label core \
  --methods zscore,white_tophat,otsu,cell_grid,patchcore
```

This produces:

- `outputs/phase3-bakeoff/core/zscore/`
- `outputs/phase3-bakeoff/core/white_tophat/`
- `outputs/phase3-bakeoff/core/otsu/`
- `outputs/phase3-bakeoff/core/cell_grid/`
- `outputs/phase3-bakeoff/core/patchcore/`
- `outputs/phase3-bakeoff/core/default/`

Each variant directory must contain:

- `run.json`
- `report.html`
- `detections.csv`
- `detections.json`

### 2. Comparison report

```bash
uv run thermal-anomaly compare --runs outputs/phase3-bakeoff/core
```

This must write:

- `outputs/phase3-bakeoff/core/comparison.json`
- `outputs/phase3-bakeoff/core/comparison.html`

Primary review fields:

- `fp_rate.mean`
- `fp_rate.p95`
- `detections_total`
- `agreement` vs `default`
- `rgb_tag_stats`
- `persistence_stats` should stay low-signal here because temporal is off

### 3. Synthetic sensitivity sweeps

Run one sweep per single-method preset plus the reference ensemble:

```bash
uv run thermal-anomaly inject --input <corpus_dir> --config presets/default-ensemble.json --out outputs/phase3-bakeoff/inject/default
uv run thermal-anomaly inject --input <corpus_dir> --config presets/zscore-only.json --out outputs/phase3-bakeoff/inject/zscore
uv run thermal-anomaly inject --input <corpus_dir> --config presets/white-tophat-only.json --out outputs/phase3-bakeoff/inject/white_tophat
uv run thermal-anomaly inject --input <corpus_dir> --config presets/otsu-only.json --out outputs/phase3-bakeoff/inject/otsu
uv run thermal-anomaly inject --input <corpus_dir> --config presets/cell-grid-only.json --out outputs/phase3-bakeoff/inject/cell_grid
uv run thermal-anomaly inject --input <corpus_dir> --config presets/patchcore-only.json --out outputs/phase3-bakeoff/inject/patchcore
```

Each run must write:

- `outputs/phase3-bakeoff/inject/<variant>/sensitivity_curve.json`

### 4. Decision output

At the end of the cycle, produce one short review note answering:

- Keep / drop / investigate for each of `zscore`, `white_tophat`, `otsu`,
  `cell_grid`, `patchcore`
- Whether `cell_grid` meaningfully improves mild warm cell / multi-cell cluster
  coverage over `zscore`
- Whether `patchcore` earns its runtime cost before anomalib integration
- Whether anomalib integration is still justified immediately, or should wait
  until after narrowing with the in-tree methods

## Expected interpretation

- `zscore` should remain the anchor baseline for subtle warm anomalies
- `white_tophat` should primarily justify itself on irregular bright local blobs
- `otsu` is allowed to be noisier; it stays only if it adds useful diffuse-cell
  coverage that the others miss
- `cell_grid` is the slice-specific method under strongest scrutiny for mild warm
  cells and adjacent-cell groups
- `patchcore` is a baseline, not a presumed winner; it must justify extra cost

## Resume point

If interrupted, resume from the first missing artifact in:

1. `outputs/phase3-bakeoff/core/comparison.json`
2. `outputs/phase3-bakeoff/inject/*/sensitivity_curve.json`
3. The keep/drop review note
