# Decision Log 0001 (ADRs 0001–0007)

> Durable decisions + non-obvious rationale + rejected alternatives. One log per
> batch; each decision is a numbered `ADR-NNNN` section. Later sessions add
> `0002-decision-log.md`, etc.; ADR numbers continue across logs. Behavior in
> `docs/requirements/`, architecture in `docs/design/pipeline-architecture.md`,
> method rationale in `docs/research/*`. This batch accepted in the 2026-06-23 grill-me.

> **Reconciliation with ADR-0009 (2026-07-02 redesign).** The classical-first
> segmentation flow never solved the core task. ADR-0009 makes **SAM-on-RGB +
> RGB↔thermal homography** the primary path and refocuses the project on the core
> detection task, parking the research-platform scope. The rows below are annotated
> where ADR-0009 amends or de-scopes them; the amendment notes at the end of each
> affected section are the current truth.

| # | Decision | Status |
|---|---|---|
| 0001 | Novelty detection with relative scoring, not classification | Accepted (still current) |
| 0002 | Advisory pipeline that never halts | Accepted; **degraded-mode amended by ADR-0009** (loud skip, not silent full-frame) |
| 0003 | Hot-only, local-relative detection with mandatory panel-gating | Accepted (still current; scorers unchanged) |
| 0004 | Classical ensemble default; thin off-by-default PatchCore | Accepted for the scorer ensemble; **PatchCore de-scoped by ADR-0009** (cleanup candidate) |
| 0005 | Config is JSON + JSON Schema (YAML also accepted) | Accepted (supersedes `config.yaml`) |
| 0006 | Emit web-readiness contracts now; FastAPI app deferred | **De-scoped by ADR-0009** — research-platform/web-readiness scope parked until the core task works |
| 0007 | Packaging: uv primary, opencv-headless, cross-OS CI | Accepted; **amended by ADR-0009** — CUDA `torch` + SAM now required (design §6) |

---

## ADR-0001 — Novelty detection with relative scoring, not classification

**Context.** The corpus is positive-scarce (≈no confirmed faults, no labels) and
non-radiometric (8-bit grayscale, no °C). See `docs/research/evaluation-strategy.md` §1.

**Decision.** Frame the task as **novelty/outlier detection**, not classification:
model "normal," flag deviations, and **characterize** candidates (severity, extent,
RGB tag, heuristic `maps_to`) rather than asserting fault classes. Scores are
**relative/dimensionless**; a radiometric °C / IEC ΔT path is interface-only
(`[FUTURE-DATA]`). Severity = continuous (intensity-dominant, intensity-weighted)
× extent × persistence(round 2), bucketed via corpus-percentile cut-points +
config override; raw score + axes always recorded.

**Consequences.** Primary metric = **FP-rate on normal data**, not precision/recall.
Synthetic injection is the only recall signal (round 2). Same dimensionless formula
extends to radiometric data without re-architecting.

**Rejected.** Supervised classification (YOLO/U-Net/Mask R-CNN/SegFormer) — no
labels `[FUTURE-IDEA]`. Asserted 12-class RaptorMaps labels — over-claims `[FUTURE-IDEA]`.
Absolute IEC ΔT thresholds — evening/non-radiometric `[FUTURE-DATA]`.

---

## ADR-0002 — Advisory pipeline that never halts

**Context.** Users rerun often on varied/wider data. A profiler or stage that halts
or silently skips steps would block runs and hide behavior.

**Decision.** Every stage is **advisory and continuing**. The profiler
**reports/warns and always continues**, never gates. Unavoidable facts
(radiometric-vs-relative, white/black-hot polarity, undecodable frame)
**configure the next step** and continue. A single bad frame is
**logged-and-skipped**, never the batch. Segmentation low-confidence → full-frame
**degraded mode**, reported via flag.

**Consequences.** The pipeline always produces output; issues surface as structured
warnings. Full preprocessing always runs (no auto-tuning/skipping) — quality over
speed unless a serious performance overhead is identified.

**Rejected.** Profiler that auto-tunes / skips steps or halts on quality.

**Amended by ADR-0009.** The "segmentation low-confidence → silent full-frame
degraded mode" clause is **withdrawn**: it was the mechanism that produced the
false-positive flood (whole frame incl. hot grass scored as panel). A frame where
segmentation finds no panels is now a **loud skip/flag**, not a silent full-frame
pass. The advisory-never-halt rule still holds for the *batch* (bad frame is skipped,
not the run).

---

## ADR-0003 — Hot-only, local-relative detection with mandatory panel-gating

**Context (informed by user-marked frames).** The user marked the actual anomalies
in three frames. Confirmed: targets are **HOT, on-cell features** (faint diffuse
warm patches → small distinct bright spots), **bright relative to their own
module's neighbours** and *modest in absolute level*. The brightest things in frame
(warm figure/body, sunlit grass, posts), structural/misaligned panels, and dark
inter-module streaks are **NOT** anomalies in this corpus.

**Decision.** Detection is **hot/one-sided** (upper-tail z-score + white top-hat +
per-region Otsu, multi-scale). No cold channel. Scoring is **local-relative** over
module context — never global/brightest-pixel. **Panel-gating is mandatory**:
candidates must lie on segmented panel area; off-panel/non-panel-shaped bright
objects are suppressed (the bright figure is the canonical false positive). The
**CLAHE-enhanced layer** surfaces the faint diffuse patches. **Synthetic injection
must model the faint/diffuse low-ΔT regime** (round 2), or recall is fiction.

**Consequences.** The workhorse is the local z-score; per-region Otsu is recorded
but not relied on at this contrast.

**Rejected (tried during grill, retracted on evidence).** Two-sided / black top-hat
(cold) detection — dark streaks are benign here; would manufacture FPs on
inter-module gaps/framing. Structural / misalignment detector — the displaced panel
is not a target. Global / brightest-pixel thresholding — fires on figure and grass.

---

## ADR-0004 — Classical ensemble default; thin off-by-default PatchCore

**Context.** Need a defensible, label-free default plus a credible modern/wider
story. See `docs/research/anomaly-detection-method-survey.md` §1–3.

**Decision.** **Default scorer = classical ensemble** (z-score MAD + white top-hat +
per-region Otsu), OR-fused, per-channel scores recorded; Otsu is the parameter-free
anti-overfit hedge. **Advanced backend = thin PatchCore-style memory bank, built
now, off-by-default**, from segmented normal-panel patches — its "model normal,
flag the rest" assumption matches the positive-scarce data; prefer `anomalib` when
fleshed out. **Method choice is empirical**, decided via the comparison harness +
four evaluation pillars — not asserted up front.

**Consequences.** `torch`/`timm` (or `anomalib`) only loaded when the backend is
enabled. Saliency / region-growing = `[FUTURE-DATA]` adapters; autoencoder = `[FUTURE-IDEA]`.

**Rejected.** PatchCore as headline detector — domain gap on grayscale,
unvalidatable. Documented stub only — loses the runnable modern story.

**Amended by ADR-0009.** The **classical scorer ensemble stays** (z-score + white
top-hat + Otsu) — the scorers were never the failure; the mask they received was.
The **thin PatchCore backend + the `anomalib` export/train/predict path are
de-scoped** as unused research surface and are cleanup candidates once the SAM path
is validated.

---

## ADR-0005 — Config is JSON + JSON Schema (YAML also accepted)

*Supersedes the earlier `config.yaml` call.*

**Context.** A future FastAPI web app will generate configs and render the pipeline
as an editable "column board." Config must validate, drive a form, and be hand-editable.

**Decision.** **Canonical config = `config.json`**; **`config.schema.json`
(JSON Schema) is the single source of truth** — it validates configs, generates the
future web form/board, and documents every step/method/parameter (no drift). The
loader **also accepts YAML** (parses to the same object) for CLI hand-editing.
Bundled default config enables **zero-config runs**. **No magic literals in code.**

**Consequences.** One schema serves CLI validation and future UI generation. Adding
a method = register it + extend the schema + one config entry.

---

## ADR-0006 — Emit web-readiness contracts now; FastAPI app deferred

**Context.** A FastAPI web app (column-board config editor + run-status timeline +
output browse pages) is desired *later*. The pipeline is the priority now.

**Decision.** Build **seven contracts now** because each also serves the CLI; do
**not** build the app (`[FUTURE-IDEA]`): capabilities manifest (`--describe`), config
JSON Schema, stable IDs (`run_id`/`frame_id`/`module_id`/`detection_id`/`variant_id`),
`ProgressReporter` interface (console impl now; SSE/WebSocket later), results
manifest (`run.json` with `status`), per-detection records (JSON/CSV + normalized
bbox + thumbnail), structured warnings/errors. The registry's `step × method` model
directly backs the future column board.

**Consequences.** The static HTML report consumes the same manifest + records,
seeding the app. The app can later be added without re-architecting.

**Rejected.** Building the FastAPI UI now — premature. No contracts (retrofit later)
— would force a re-architecture.

**De-scoped by ADR-0009.** The core task (isolate the panel interior, detect
on-panel anomalies) was never solved, so the web-readiness/research-platform scope is
**parked**: capabilities manifest (`--describe`), the variant/registry model, and the
`compare`/`inject`/`bakeoff` surface are legacy and are cleanup candidates. Stable
IDs + the `run.json`/detection records stay (they serve the CLI outputs). Revisit
web-readiness only after the SAM detection path works end-to-end.

---

## ADR-0007 — Packaging: uv primary, opencv-headless, cross-OS CI

**Context.** People will clone the repo and run it on macOS, Windows, Linux/WSL.
Portability is a packaging-discipline problem, not a language problem — the
classical CV stack is Python-native, so Python stays.

**Decision.** **`uv` primary** (locks deps + pins Python 3.12, identical across
OSes); **`pip` + `venv` + pinned `requirements.txt` fallback**. `pyproject.toml`
with console entry point `thermal-anomaly`. **`opencv-python-headless`** (no
GUI/Qt/libGL native deps; we write PNGs, never `cv2.imshow`). Disciplines: `pathlib`
everywhere, explicit UTF-8, no shelling to OS tools, CRLF/LF tolerant.
**GitHub Actions CI matrix** (macOS/Windows/Linux) proves it. Pinned deps; all have
3.12 wheels.

**Consequences.** `clone → uv sync (or pip install -e .) → thermal-anomaly run
--input <dir>` is identical on all three OSes, CI-guarded.

**Rejected / deferred.** **Docker** — `[FUTURE-IDEA]`, primarily for deploying the
future web app. Conda — unnecessary; wheels exist.

**Amended by ADR-0009.** The "classical CV stack only, no heavy deps" framing no
longer holds: **CUDA `torch` + a SAM implementation/checkpoint are now required**
(the primary segmentation path). WSL2 GPU rule + torch/driver alignment live in
design §6. `opencv-headless`, `uv`, and the cross-OS discipline still stand, but the
GPU path means the "identical clone-and-run on all three OSes" guarantee now assumes
a CUDA GPU for the primary path (classical fallback remains CPU-only).
