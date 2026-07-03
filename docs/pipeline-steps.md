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
Current production (run):  load → profile → preprocess → segment → score → characterize → report
SAM target order:          load → profile → preprocess → register → segment → score → characterize → report
```

`register` (Stage R) runs in `pipeline-demo` today and joins `run` when the SAM backend
consumes `H` (ADR-0009; design §1 register). The pre-register order above is the current
`run` reality, not the end state.

Every stage is *advisory-and-continuing* (ADR-0002): it warns / skips a bad
frame, never halts the batch. Main entry point: `thermal-anomaly run --input <dir>`
(`thermal_anomaly/cli.py`). Phase 2 added sibling subcommands — `compare`,
`inject`, `patchcore-build`, `anomalib-export`, `anomalib-run` — plus a global
`--describe` (capabilities manifest); see the cross-cutting section.

### Index scheme

Each sub-step has a stable `Stage.Substep` index (e.g. `2.6` = Stage 2 preprocess,
6th sub-step). This is the **canonical index**: the `#` column below is the source
of truth, and other surfaces mirror it (the `pipeline-demo.html` deep-dive panels
tag each preprocess step with the same `2.x` number). Append-only — never renumber
an existing sub-step; add new ones at the end of their stage.

### Status legend

- **Implemented** — present in `thermal_anomaly/*.py` (S1–S7 + S-review, all ✓).
- **Stub / abstraction** — code scaffolding exists, logic deferred.
- **Documented only** — in design / requirements / ADR / research, not yet coded.

---

## Stage 0 — `load` (discovery / listing / pairing / sorting)

| # | Sub-step | What it does | How to call | Status & source |
|---|---|---|---|---|
| 0.1 | Recursive thermal discovery | `rglob` input dir for thermal extensions (`.png`) | `ThermalSource(input_dir, cfg["loader"]).frames()` — `loader.py:88` | **Implemented.** Design §1 `load [NOW]`; roadmap S1 ✓ |
| 0.2 | RGB pairing | Match stem *within the thermal frame's track dir* (nearest ancestor holding an RGB-named dir); loose non-RGB-dir files are a fallback bucket, never cross-track; fail loud on ambiguity | `_pair_rgb()` / `_thermal_track_dir()` — `loader.py` | **Implemented + hardened (ADR-0009).** Track-scoped so same-stem frames in different tracks never cross-pair; >1 candidate → `AmbiguousRgbPairingError` instead of a silent guess |
| 0.3 | Sorting | Frames sorted by stable `frame_id` (deterministic). **No quality/time sort exists or is designed.** | `frames()` sort — `loader.py:107` | **Implemented** (id-sort only) |
| 0.4 | Stable IDs | `frame_id` = path relative to root, suffix dropped | `_frame_id()` — `loader.py:56` | **Implemented.** Design §5; ADR-0006 |
| 0.5 | Units / radiometric abstraction | `ThermalFrame` carries `units` + `is_radiometric` so a °C branch slots in | `Units` enum — `loader.py:18` | **Stub/abstraction.** Design §1 (`relative_intensity [NOW]` / `celsius [FUTURE-DATA]`) |
| 0.6 | 16-bit TIFF / `.npy` / vendor (FLIR/DJI/SIYI) decode | value-preserving + radiometric parse | — | **Documented only.** Design §1, §6; roadmap Future #6; `scope-and-future-data.md` |

---

## Stage 1 — `profile` (initial measurement / IQA / observation)

The "initial measurements / observation" stage. **Advisory — never gates.**
Entry: `profile_frame(frame, config)` — `profiler.py:91`.

| # | Sub-step | Measure | Status & source |
|---|---|---|---|
| 1.1 | Sharpness | variance of Laplacian | **Implemented.** Design §1 `profile`; survey §3.3; roadmap S7 ✓ |
| 1.2 | Saturation | fraction ≥ `saturation_level` (clipping) | **Implemented** |
| 1.3 | Contrast | std-dev (dynamic-range proxy) | **Implemented** |
| 1.4 | Size | `min(w,h)` vs `min_dimension` | **Implemented** |
| 1.5 | Grading + structured warnings | each metric → `good/fair/poor`; poor → warning record | `_grade()` — `profiler.py:74`; `ProfileResult.worst_grade` — **Implemented** |

**IQA** - Image Quality Assessment

**Decisions possible here:** flag a frame `quality_flagged` (poor IQA) for human
distrust — but it still flows through. No gating/dropping is designed.

---

## Stage 2 — `preprocess` (fixed all-on chain, two-signal)

Fixed sequence, every param from per-image robust stats (ADR-0003).
Entry: `preprocess_frame(frame, config, cache_dir)` — `preprocess.py:237`.

| # | Sub-step | How to call | Status & source |
|---|---|---|---|
| 2.1 | decode / channelize → gray float32 | `_decode_gray()` — `preprocess.py:69` | **Implemented.** Design §1; roadmap S2 ✓ |
| 2.2 | polarity normalize (white/black-hot, `auto` via skew) | `_resolve_polarity()` / `_polarity_normalize()` — `:83` / `:99` | **Implemented** |
| 2.3 | overlay/border mask | `_mask()` — `:104` | **Implemented** |
| 2.4 | robust clip (P1–P99) | `_robust_clip()` — `:126` | **Implemented** |
| 2.5 | robust normalize (median/MAD) | `_robust_normalize()` — `:135` | **Implemented** |
| 2.6 | denoise (edge-preserving bilateral) | `_denoise()` — `:146` | **Implemented** |
| 2.7 | CLAHE parallel layer | `_clahe()` — `:157` | **Implemented** |
| 2.8 | Two-signal output (`faithful` + `clahe`) | `PreprocessedFrame` — `:42` | **Implemented.** ADR-0003 |
| 2.9 | Keyed disk cache (`hash(bytes+cfg+version)`) | `_cache_key()` — `:175` | **Implemented.** Design §1 |

---

## Stage R — `register` (RGB↔thermal homography, ADR-0009)

Entry: `estimate_homography(rgb, thermal, cfg)` — `register.py`. Runs between
`preprocess` and `segment` (design §1); bridges the paired sensors so an RGB-space
SAM mask can be warped into thermal. Advisory-and-continuing: a failed estimate
returns a flagged scale-only `H`, never raises. **Riskiest new component — Q2 gate.**
Stage lettered `R` (not a `2.x`/`3.x`) pending a canonical human numbering call.

| # | Sub-step | How to call | Status & source |
|---|---|---|---|
| R.1 | Homography `H` (RGB→thermal) + gate overlay | `estimate_homography()`, `registration_overlay()` — `register.py` | **Implemented (AFK build).** `ecc_edges` (ECC on cross-modal edges) + `correspondences` (hand-clicked pairs); `pipeline-demo` `register` step overlays warped-RGB vs thermal edges + reprojection error. HITL Q2 go/no-go pending. ADR-0009 |

---

## Stage 3 — `segment` (panel finding + degraded fallback)

Entry: `segment_frame(pre, config)` — `segment.py:146`.
**"Detection never requires segmentation" is historical (classical path only).** Under
ADR-0009 panel-gating is mandatory and a frame with no panels is a **loud skip**, not a
full-frame score — the classical no-panels→full-frame fallback is being replaced (roadmap
"Loud degraded-mode"; ADR-0009 §5).

> **Redesign underway (ADR-0009).** The primary panel source is moving to
> **SAM-on-RGB + a new `register` (RGB↔thermal homography) stage**; the classical
> backends below (3.1–3.4) and the quad prototype become the **no-GPU fallback**.
> This table still reflects current *code* (status truth); rows update when the SAM
> backend lands. Decision/design/rationale: ADR-0009,
> `docs/design/pipeline-architecture.md` §1, `docs/research/sam-rgb-segmentation.md`.
> Row 3.6 ("SAM backend … Documented only [FUTURE-DATA]") is now the **primary
> [NOW]** target, not deferred.

| # | Sub-step | How to call | Status & source |
|---|---|---|---|
| 3.1 | `intensity_band` backend (Otsu + morphology) | `IntensityBandSegmenter` — `segment.py:84` | **Implemented.** Design §1; roadmap S3 ✓ |
| 3.2 | `geometric` backend (Canny + closing) | `GeometricSegmenter` — `segment.py:103` | **Implemented** |
| 3.3 | OR-fusion + module extraction (area/aspect filter) | `_extract_modules()` — `segment.py:125` | **Implemented** |
| 3.4 | Confidence + degraded full-frame mode | low-confidence branch — `segment.py:171` | **Implemented.** ADR-0002 |
| 3.5 | `PanelSegmenter` interface (self-registering) | `segment.py:69`; `_BACKENDS` `:117` | **Implemented** (registry hook for board) |
| 3.6 | SAM backend | — | **Documented only.** Design §1 `[FUTURE-DATA]` |

**Quad/polygon panel-geometry prototype (ADR-0008).** These now run **by default**
in `thermal-anomaly pipeline-demo` (`--no-geometry` to skip); the `--with-quad-prototype`
flag is a deprecated no-op. They reuse the executed `segment.panel_mask` and never
affect production scoring (`_run_quad_prototype_artifacts()` — `cli.py:570`). The
demo trace and the `quad-prototype` subcommand tag them:

| demo index | Sub-step | How to call | Status & source |
|---|---|---|---|
| 3.5† | Reopen raw components (no production filters) | `extract_module_components(..., apply_filters=False)` — `segment.py` | **Implemented** (demo + `quad-prototype`) |
| 3.6† | Fit quads + IoU (`minAreaRect`, `approxPolyDP`) | `fit_component_quads()` / `best_quad_fit()` — `geometry.py` | **Implemented** |
| 3.7† | Perspective-rectify accepted quads | `warp_quad()` — `geometry.py` | **Implemented** |

> **† Index overlap (open):** the demo-trace display numbers `3.5–3.7` for the
> geometry prototype overlap the structural rows `3.5`/`3.6` above. The index scheme
> is append-only and only *commits* the demo to mirror preprocess `2.x`, so the
> segment display numbers are currently display-local. Unifying these (e.g. moving
> the prototype to `3.7–3.9`) is a standing-decision change — left for a human call.

---

## Stage 4 — `score` (hot ensemble, panel-gated)

Entry: `score_frame(pre, seg, config)` — `score.py:330`. Hot/one-sided,
local-relative, OR-fused, panel-gating mandatory.

| # | Channel / sub-step | How to call | Status & source |
|---|---|---|---|
| 4.1 | `zscore` (per-module robust upper-tail z) — workhorse | `ZScoreScorer` — `score.py:95` | **Implemented & default-fused.** Design §1; ADR-0003/0004; roadmap S4 ✓ |
| 4.2 | `white_tophat` (CLAHE morphological top-hat) | `WhiteTopHatScorer` — `score.py:117` | **Implemented & default-fused** |
| 4.3 | `otsu` (per-region) | `OtsuScorer` — `score.py:131` | **Implemented, executed by default for recording, but NOT fused by default** (anti-overfit hedge, ADR-0003). Toggle inclusion in the fused mask via `score.fuse_channels` |
| 4.4 | `cell_grid` (per-cell grid statistic) | `CellGridScorer` — `score.py:154` | **Implemented, NOT fused by default.** Registered backend; opt in via `score.fuse_channels` or `--methods cell_grid` |
| 4.5 | OR-fusion + panel gating + candidate extraction | `score_frame()` — `score.py:330` | **Implemented** |
| 4.6 | `Scorer` interface (self-registering) | `score.py:74`; `_BACKENDS` `:299` | **Implemented** |
| 4.7 | `patchcore` thin memory-bank scorer (off-by-default; prefer `anomalib`) | `PatchCoreScorer` — `score.py:236`; build a bank via `thermal-anomaly patchcore-build` (`cli.py:885`) | **Implemented** (off by default). Design §1; roadmap Phase 2; survey |
| 4.8 | anomalib export (segmented panel crops → Folder layout) | `thermal-anomaly anomalib-export` | **Implemented** (data-prep escape hatch for external `anomalib` training) |
| 4.9 | anomalib train/predict conversion path | `thermal-anomaly anomalib-run` | **Implemented** (research-only path: export → anomalib train/predict → project `run.json` / `detections.json` artifacts) |
| 4.10 | Saliency / region-growing adapters | — | **Documented only.** Design §1 `[FUTURE-DATA]` |
| 4.11 | Autoencoder path | — | **Documented only.** `[FUTURE-IDEA]`; roadmap |

---

## Stage 5 — `characterize` (attach attributes, no hard-classify)

Entry: `characterize_frame(...)` — `characterize.py:153`. Severity buckets
assigned in a later run-level pass (`severity_cut_points()` — `cli.py:401`).

| # | Sub-step | How to call | Status & source |
|---|---|---|---|
| 5.1 | polarity = `hot` (single channel) | `POLARITY` — `characterize.py:33` | **Implemented.** ADR-0003 |
| 5.2 | extent bucket (geometry-derived; degraded taxonomy) | `_extent_bucket()` — `characterize.py:84` | **Implemented.** Design §1; roadmap S5 ✓ |
| 5.3 | severity score (`intensity^a × extent^b`) | `_severity_score()` — `characterize.py:109` | **Implemented.** ADR-0001 |
| 5.4 | severity buckets (corpus-percentile cut-points) | `severity_cut_points()` / `severity_bucket()` — `:164` / `:179` | **Implemented** |
| 5.5 | RGB tag (`thermal_only` / `visible_in_both`) | `RGB_TAG_DEFAULT` / `_rgb_visibility()` — `characterize.py:34` / `:43` | **Implemented.** When an RGB pair exists, the candidate bbox is checked for visible-structure variance; detections are tagged `visible_in_both` when above `characterize.rgb_cross_check_threshold`, else `thermal_only` |
| 5.6 | `maps_to` IEC/RaptorMaps class (heuristic) | config `characterize.maps_to`; `characterize.py:154` | **Implemented** (heuristic lookup) |
| 5.7 | persistence axis (multi-frame) | per-frame seed `1.0` (`characterize.py:150`), then overwritten run-level by `link_detections()` — `temporal.py:34`, called at `cli.py:492` (gated on `temporal.enabled`) | **Implemented** via IoU tracking. Off by default (`config.temporal.enabled=false`). Design §8; roadmap Phase 2. **Caveat:** ECC/homography alignment (design §8 primary path) still deferred — IoU + `max_gap_frames` is the stand-in |

---

## Stage 6 — `report` / outputs

Entry: `report.write_outputs(manifest, out_dir, config)` — called at `cli.py:502`.

| # | Output | How to call | Status & source |
|---|---|---|---|
| 6.1 | Results manifest `run.json` (schema v5) | `_build_manifest()` — `cli.py:409`; `MANIFEST_SCHEMA_VERSION = 5` — `cli.py:47` | **Implemented.** Design §5; roadmap S6 ✓ |
| 6.2 | Per-detection JSON + CSV | `report.py` (`_iter_detections` / `_flatten_detection` `:42` / `:50`) | **Implemented.** ADR-0006 |
| 6.3 | Static self-contained HTML report (Jinja2) | `report.write_outputs()` | **Implemented** |
| 6.4 | Debug PNGs (faithful/clahe/segment/detection overlays), first `sample_count` | `_write_debug_artifacts()` — `cli.py:70` | **Implemented** |
| 6.5 | Report asset copies (`report_assets/thermal`, `report_assets/rgb`) | `_copy_report_asset()` / `_copy_report_thermal()` / `_copy_report_rgb()` — `report.py:93` / `:133` / `:116` | **Implemented.** For sampled frames shown in the HTML report, source thermal/RGB files are copied under the output dir so report links work via `file://` |
| 6.6 | Method scorecard + comparison HTML (FP-rate, pairwise agreement, RGB-tag stats) | `thermal-anomaly compare --runs <dir>` → `_compare()` (`cli.py:566`); `report.write_comparison_html()` (`report.py:199`); `metrics.method_scorecard()` (`metrics.py:178`). Writes `comparison.json` + `comparison.html` | **Implemented.** Design §1 round-2; roadmap Phase 2 |

---

## Cross-cutting — research-platform layer (mostly built in Phase 2)

These are the columns of the "column board" research model. Phase 2 landed the
variant runner, capabilities manifest, evaluation metrics, comparison report, and
temporal linking; named `presets/*.json` give the column board its rows.

| Capability | Status & source |
|---|---|
| Registry + named variants (`preprocess × segmenter × scorer`) | **Implemented.** Manifest in `registry.py` (`describe_capabilities()` `:120`, `method_choices()` `:98`); `Scorer`/`PanelSegmenter` self-register; 8 named `presets/*.json`. Design §2; roadmap Phase 2 |
| `--methods a,b,c` multi-variant pass, shared upstream, per-variant outputs | **Implemented.** `Variant` (`cli.py:54`) + `_resolve_variants()` (`cli.py:98`); fans out to `<out>/<method>/` + `<out>/default/`. Design §2, §7 |
| Capabilities manifest (`--describe` → steps/methods/params) | **Implemented.** `thermal-anomaly --describe` → `registry.describe_capabilities()` (`cli.py:797`); `DESCRIBE_VERSION = 2`. Design §5 |
| Config JSON Schema (`config.schema.json`) | **Implemented** (single source of truth). Design §4; ADR-0005 |
| Evaluation: FP-rate/frame (primary), synthetic injection, inter-method agreement, RGB cross-check | **Implemented.** `metrics.py` — `fp_rate_stats` `:114`, `pairwise_agreement` `:147`, `method_scorecard` `:178`, `rgb_tag_stats` `:50`; synthetic injection via `inject.py` + `thermal-anomaly inject` (`cli.py:862`). Design §3; `evaluation-strategy.md` |
| Temporal/multi-frame persistence (ECC/homography tracking) | **Implemented via IoU** (`temporal.py` `link_detections` `:34`); off by default. **ECC/homography alignment still deferred** (the riskiest part). Design §8; roadmap Phase 2 |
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
  default; add `"otsu"`, `"cell_grid"`, or `"patchcore"`), `score.signal`
  (`faithful`|`clahe`), per-channel thresholds. `score.patchcore.*` for the bank.
- `temporal.*` — `enabled` (default `false`), `iou_thresh`, `max_gap_frames`,
  `persistence_cap`; drives run-level multi-frame persistence linking.
- `characterize.extent.*`, `characterize.severity.*` (weights, percentiles, `cut_points`).
- `profile.*` grade cut-points.

## Open research questions (from `activeContext.md`)

- **~22 detections/frame** — high-recall by design; tune against the FP-rate
  metric, not by hand.
- **Coarse segmentation** (median `module_count` = 1) — fine for now; revisit if
  FP-rate needs tighter regions.
</content>
</invoke>
