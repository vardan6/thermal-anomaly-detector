# Research — index & reading map

Research and decision records for the thermal anomaly detector. This file is the
map: what each doc owns, how they relate, and where facts are canonical so the
same thing is not re-described in two places.

## Reading order

1. [`scope-and-future-data.md`](scope-and-future-data.md) — the scope-tag
   convention (`[NOW]` / `[FUTURE-DATA]` / `[FUTURE-IDEA]`) used everywhere, plus
   future-data capture recommendations. Read first; it frames the rest.
2. [`evaluation-strategy.md`](evaluation-strategy.md) — *how* methods are judged
   on a positive-scarce corpus (the four pillars). Owns the evaluation approach.
3. [`anomaly-detection-method-survey.md`](anomaly-detection-method-survey.md) —
   *which* label-free methods exist and what they do. Owns the method landscape
   and the external source list (§7) the other docs cite.
4. [`anomaly-taxonomy.md`](anomaly-taxonomy.md) — **preferred, most recent** source
   for the anomaly types (Confirmed / Likely / Theoretical) and their a-priori
   method fit. Also holds the extracted arrow-image evidence.
5. [`panel-segmentation-geometry.md`](panel-segmentation-geometry.md) — research on
   segmenting **individual panels as trapezoids/polygons** (quad fit, IoU filter,
   border exclusion, perspective rectify), edge-panel handling, and library/algorithm
   options (PV-Hawk, SAM, classical Hough). Backs ADR-0008.
6. [`sam-rgb-segmentation.md`](sam-rgb-segmentation.md) — rationale for the
   ADR-0009 primary path: segment PV modules on paired RGB with SAM, strip frames,
   and transfer masks to thermal coordinates.
7. [`rgb-thermal-registration.md`](rgb-thermal-registration.md) — focused research
   on why RGB/thermal overlays can drift in oblique PV imagery and what to do when
   one global homography fails.
8. Bakeoff (one unit of work — a completed comparison cycle):
   - [`algorithm-bakeoff-runbook.md`](algorithm-bakeoff-runbook.md) — the **plan**:
     owns the method set, scope, commands, and expected artifacts for one cycle.
   - [`algorithm-bakeoff-runbook-recommendations.md`](algorithm-bakeoff-runbook-recommendations.md)
     — the **outcome**: keep/drop calls. ⚠️ empirical but not yet manually reviewed.

## Ownership — one source of truth per fact

| Fact | Canonical home |
|---|---|
| Scope tags & future-data capture advice | `scope-and-future-data.md` |
| Evaluation pillars / how methods are compared | `evaluation-strategy.md` |
| Method catalogue + external sources | `anomaly-detection-method-survey.md` §7 |
| Anomaly types, tiers, a-priori method fit, arrow-image evidence | `anomaly-taxonomy.md` |
| Bakeoff plan (method set, commands, artifacts) | `algorithm-bakeoff-runbook.md` |
| Bakeoff keep/drop outcome | `algorithm-bakeoff-runbook-recommendations.md` |
| Panel-shape geometry (quad/polygon, border, edge panels, libs) | `panel-segmentation-geometry.md` |
| SAM-on-RGB segmentation rationale | `sam-rgb-segmentation.md` |
| RGB/thermal registration failure modes and fallback options | `rgb-thermal-registration.md` |
| **Pipeline stages** (status of each step) | `../pipeline-steps.md` (not here) |

## Known tensions / caveats

- **A-priori vs. empirical method ratings.** `anomaly-taxonomy.md` rates
  `white_tophat`, `otsu`, and `patchcore` as useful; the bakeoff recommends
  dropping all three. The bakeoff numbers are **generated but not yet reviewed**,
  and the taxonomy ratings are a-priori — so this is an open double-check, not a
  resolved decision. Both docs carry the caveat and cross-link each other; the
  conflict table lives in the recommendations doc.
- **Corpus size drift.** The 2026-06-23 docs cite "357 frames" (the original
  count); later runs report ~362 frames / ~8305 detections. Both refer to track
  `92`; treat 357 as historical, not a current authoritative number.

## Archived / superseded

- [`../archive/thermal-anomaly-detection-strategy-chatgpt.md`](../archive/thermal-anomaly-detection-strategy-chatgpt.md)
  — the original ChatGPT planning dump that seeded the project. Superseded by the
  docs above (its anomaly tables, method rankings, P1–P12 pipeline scheme, and
  proposed repo structure are all either distilled elsewhere or stale). Kept for
  provenance; its unique arrow-image analysis was extracted into
  `anomaly-taxonomy.md`. Its file timestamp is unreliable.
