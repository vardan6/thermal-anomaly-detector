# Pipeline Steps — research workflow map

> Every stage and sub-step an image passes through, with its source
> (code / design / requirements / research), implementation status, and how to
> invoke it. Built as the index for method/config experiments — the "column
> board" each column is a step, each checkbox a method.
>
> Status truth: code (`thermal_anomaly/*.py`). Decision truth:
> `docs/design/pipeline-architecture.md`, `docs/adr/`, `docs/research/*`,
> `docs/requirements/`. When this doc and the code disagree, the code wins —
> fix this doc.

## Canonical order (design §1)

```
load → profile → preprocess → segment → score → characterize → report
```

Every stage is *advisory-and-continuing* (ADR-0002): it warns / skips a bad
frame, never halts the batch. Entry point: `thermal-anomaly run --input <dir>`
(`thermal_anomaly/cli.py`).

### Status legend

- **Implemented** — present in `thermal_anomaly/*.py` (S1–S7 + S-review, all ✓).
- **Stub / abstraction** — code scaffolding exists, logic deferred.
- **Documented only** — in design / requirements / ADR / research, not yet coded.

---

## Stage 0 — `load` (discovery / listing / pairing / sorting)

| Sub-step | What it does | How to call | Status & source |
|---|---|---|---|
| Recursive thermal discovery | `rglob` input dir for thermal extensions (`.png`) | `ThermalSource(input_dir, cfg["loader"]).frames()` — `loader.py:88` | **Implemented.** Design §1 `load [NOW]`; roadmap S1 ✓ |
| RGB pairing | Index RGB candidates by stem; prefer files under an RGB dir (`rgb`/`visible`/`rgb_images`) | `_index_rgb_candidates()` — `loader.py:62` | **Implemented.** Design §1. Weakness: pairs by bare stem across whole tree (roadmap Future #F) |
| Sorting | Frames sorted by stable `frame_id` (deterministic). **No quality/time sort exists or is designed.** | `frames()` sort — `loader.py:107` | **Implemented** (id-sort only) |
| Stable IDs | `frame_id` = path relative to root, suffix dropped | `_frame_id()` — `loader.py:56` | **Implemented.** Design §5; ADR-0006 |
| Units / radiometric abstraction | `ThermalFrame` carries `units` + `is_radiometric` so a °C branch slots in | `Units` enum — `loader.py:18` | **Stub/abstraction.** Design §1 (`relative_intensity [NOW]` / `celsius [FUTURE-DATA]`) |
| 16-bit TIFF / `.npy` / vendor (FLIR/DJI/SIYI) decode | value-preserving + radiometric parse | — | **Documented only.** Design §1, §6; roadmap Future #6; `scope-and-future-data.md` |

---

## Stage 1 — `profile` (initial measurement / IQA / observation)

The "initial measurements / observation" stage. **Advisory — never gates.**
Entry: `profile_frame(frame, config)` — `profiler.py:91`.

| Sub-step | Measure | Status & source |
|---|---|---|
| Sharpness | variance of Laplacian | **Implemented.** Design §1 `profile`; survey §3.3; roadmap S7 ✓ |
| Saturation | fraction ≥ `saturation_level` (clipping) | **Implemented** |
| Contrast | std-dev (dynamic-range proxy) | **Implemented** |
| Size | `min(w,h)` vs `min_dimension` | **Implemented** |
| Grading + structured warnings | each metric → `good/fair/poor`; poor → warning record | `_grade()` — `profiler.py:74`; `ProfileResult.worst_grade` — **Implemented** |

**Decisions possible here:** flag a frame `quality_flagged` (poor IQA) for human
distrust — but it still flows through. No gating/dropping is designed.

---

## Stage 2 — `preprocess` (fixed all-on chain, two-signal)

Fixed sequence, every param from per-image robust stats (ADR-0003).
Entry: `preprocess_frame(frame, config, cache_dir)` — `preprocess.py:221`.

| Sub-step | How to call | Status & source |
|---|---|---|
| decode / channelize → gray float32 | `_decode_gray()` — `preprocess.py:69` | **Implemented.** Design §1; roadmap S2 ✓ |
| polarity normalize (white/black-hot, `auto` via skew) | `_resolve_polarity()` / `_polarity_normalize()` — `:83` / `:99` | **Implemented** |
| overlay/border mask | `_mask()` — `:104` | **Implemented** |
| robust clip (P1–P99) | `_robust_clip()` — `:126` | **Implemented** |
| robust normalize (median/MAD) | `_robust_normalize()` — `:135` | **Implemented** |
| denoise (edge-preserving bilateral) | `_denoise()` — `:146` | **Implemented** |
| CLAHE parallel layer | `_clahe()` — `:157` | **Implemented** |
| Two-signal output (`faithful` + `clahe`) | `PreprocessedFrame` — `:42` | **Implemented.** ADR-0003 |
| Keyed disk cache (`hash(bytes+cfg+version)`) | `_cache_key()` — `:175` | **Implemented.** Design §1 |

---

## Stage 3 — `segment` (panel finding + degraded fallback)

Entry: `segment_frame(pre, config)` — `segment.py:146`.
**Detection never requires segmentation.**

| Sub-step | How to call | Status & source |
|---|---|---|
| `intensity_band` backend (Otsu + morphology) | `IntensityBandSegmenter` — `segment.py:84` | **Implemented.** Design §1; roadmap S3 ✓ |
| `geometric` backend (Canny + closing) | `GeometricSegmenter` — `segment.py:103` | **Implemented** |
| OR-fusion + module extraction (area/aspect filter) | `_extract_modules()` — `segment.py:125` | **Implemented** |
| Confidence + degraded full-frame mode | low-confidence branch — `segment.py:171` | **Implemented.** ADR-0002 |
| `PanelSegmenter` interface (self-registering) | `segment.py:69`; `_BACKENDS` `:117` | **Implemented** (registry hook for board) |
| SAM backend | — | **Documented only.** Design §1 `[FUTURE-DATA]` |

---

## Stage 4 — `score` (hot ensemble, panel-gated)

Entry: `score_frame(pre, seg, config)` — `score.py:170`. Hot/one-sided,
local-relative, OR-fused, panel-gating mandatory.

| Channel / sub-step | How to call | Status & source |
|---|---|---|
| `zscore` (per-module robust upper-tail z) — workhorse | `ZScoreScorer` — `score.py:91` | **Implemented & default-fused.** Design §1; ADR-0003/0004; roadmap S4 ✓ |
| `white_tophat` (CLAHE morphological top-hat) | `WhiteTopHatScorer` — `score.py:113` | **Implemented & default-fused** |
| `otsu` (per-region) | `OtsuScorer` — `score.py:127` | **Implemented, NOT fused by default** (anti-overfit hedge, ADR-0003). Toggle via `score.fuse_channels` |
| OR-fusion + panel gating + candidate extraction | `score_frame()` — `score.py:170` | **Implemented** |
| `Scorer` interface (self-registering) | `score.py:70`; `_BACKENDS` `:150` | **Implemented** |
| PatchCore-style memory-bank scorer (thin, off-by-default; prefer `anomalib`) | — | **Documented only.** Design §1; roadmap Phase 2; survey |
| Saliency / region-growing adapters | — | **Documented only.** Design §1 `[FUTURE-DATA]` |
| Autoencoder path | — | **Documented only.** `[FUTURE-IDEA]`; roadmap |

---

## Stage 5 — `characterize` (attach attributes, no hard-classify)

Entry: `characterize_frame(...)` — `characterize.py:119`. Severity buckets
assigned in a later run-level pass (`cli.py:181`).

| Sub-step | How to call | Status & source |
|---|---|---|
| polarity = `hot` (single channel) | `POLARITY` — `characterize.py:33` | **Implemented.** ADR-0003 |
| extent bucket (geometry-derived; degraded taxonomy) | `_extent_bucket()` — `characterize.py:84` | **Implemented.** Design §1; roadmap S5 ✓ |
| severity score (`intensity^a × extent^b`) | `_severity_score()` — `characterize.py:109` | **Implemented.** ADR-0001 |
| severity buckets (corpus-percentile cut-points) | `severity_cut_points()` / `severity_bucket()` — `:164` / `:179` | **Implemented** |
| RGB tag (`thermal_only` default) | `RGB_TAG_DEFAULT` — `characterize.py:34` | **Round-1 stub.** Automated `visible_in_both` cross-check **documented only** (round 2) |
| `maps_to` IEC/RaptorMaps class (heuristic) | config `characterize.maps_to`; `characterize.py:154` | **Implemented** (heuristic lookup) |
| persistence axis (multi-frame) | hardcoded `1.0` — `characterize.py:116` | **Stub.** Design §8 round-2; roadmap Phase 2 |

---

## Stage 6 — `report` / outputs

Entry: `report.write_outputs(manifest, out_dir, config)` — `cli.py:266`.

| Output | How to call | Status & source |
|---|---|---|
| Results manifest `run.json` (schema v4) | `_build_manifest()` — `cli.py:197` | **Implemented.** Design §5; roadmap S6 ✓ |
| Per-detection JSON + CSV | `report.py` (`_iter_detections` / `_flatten_detection` `:42` / `:50`) | **Implemented.** ADR-0006 |
| Static self-contained HTML report (Jinja2) | `report.write_outputs()` | **Implemented** |
| Debug PNGs (faithful/clahe/segment/detection overlays), first `sample_count` | `_write_debug_artifacts()` — `cli.py:70` | **Implemented** |
| Comparison grid + method scorecard | — | **Documented only.** Design §1 round-2; roadmap Phase 2 |

---

## Cross-cutting — research-platform layer (mostly NOT built)

These are the columns of the "column board" research model.
**Round 1 ran the default ensemble only.**

| Capability | Status & source |
|---|---|
| Registry + named variants (`preprocess × segmenter × scorer`) | **Interfaces in place** (`PanelSegmenter`/`Scorer` self-register); variant runner **documented only.** Design §2; roadmap Phase 2 |
| `--methods a,b,c` multi-variant pass, shared upstream, per-variant outputs | **Documented only.** Design §2, §7; roadmap Phase 2 |
| Capabilities manifest (`--describe` → steps/methods/params) | **Documented only — next step, S8.** Design §5; roadmap Phase 2; activeContext |
| Config JSON Schema (`config.schema.json`) | **Implemented** (single source of truth). Design §4; ADR-0005 |
| Evaluation: FP-rate/frame (primary), synthetic injection, inter-method agreement, RGB cross-check | **Documented only.** Design §3; `evaluation-strategy.md`; roadmap Phase 2 |
| Temporal/multi-frame persistence (ECC/homography tracking) | **Documented only** (riskiest component). Design §8; roadmap Phase 2 |
| FastAPI web app / Docker | **`[FUTURE-IDEA]`.** Design §5/§6; roadmap |

---

## Configuration surface (for testing different configurations)

All knobs in `thermal_anomaly/config.json`, validated by `config.schema.json`,
mergeable via `--config user.json|yaml`. Blocks that matter for experiments:

- `preprocess.*` — polarity, border, clip percentiles, `mad_scale`, denoise
  (`sigma_color_norm=1.5` ← **HITL: needs eyeball recall validation on
  user-marked frames**), CLAHE.
- `segment.backends` / `min_confidence` / per-backend kernels.
- `score.fuse_channels` ← **the main method switch** (`["zscore","white_tophat"]`
  default; add `"otsu"`), `score.signal` (`faithful`|`clahe`), per-channel thresholds.
- `characterize.extent.*`, `characterize.severity.*` (weights, percentiles, `cut_points`).
- `profile.*` grade cut-points.

## Open research questions (from `activeContext.md`)

- **~22 detections/frame** — high-recall by design; tune against the FP-rate
  metric, not by hand.
- **Coarse segmentation** (median `module_count` = 1) — fine for now; revisit if
  FP-rate needs tighter regions.
</content>
</invoke>
