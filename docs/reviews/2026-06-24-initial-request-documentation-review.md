# Review: Initial Request Documentation Alignment

Date: 2026-06-24
Status: advisory review for next session; not an accepted ADR by itself.

## Review Scope

This review validates the current project documentation against the initial
request in `docs/real-init.md` and `input/asked.md`.

Primary documents reviewed:

- `input/asked.md`
- `docs/real-init.md`
- `docs/requirements/thermal-anomaly-detector.md`
- `docs/design/pipeline-architecture.md`
- `docs/adr/0001-decision-log.md`
- `docs/implementation-notes.md`
- `docs/research/anomaly-detection-method-survey.md`
- `docs/research/evaluation-strategy.md`
- `docs/research/scope-and-future-data.md`
- `roadmap.md`
- `activeContext.md`
- `docs/reviews/2026-06-24-method-and-evaluation-priority-review.md`
- `docs/init-research/*` as non-canonical seed material

The review also rechecked local image facts and several external research claims
where correctness affects the plan.

## Executive Conclusion

The main technical direction is sound and corresponds to the initial request:
build a clone-and-run thermal anomaly detector for solar panels, using thermal
images as the primary signal and RGB as optional context, with a short README
explaining technical decisions.

The documentation correctly captures the key constraints:

- current thermal files are non-radiometric 8-bit grayscale images,
- absolute Celsius / IEC delta-T severity should not be claimed now,
- detection should be local-relative, hot-only, and panel-gated,
- the pipeline should profile inputs first, warn/adapt, and continue,
- outputs should include overlays plus structured JSON/CSV and a static report,
- wider/future data is planned through interfaces rather than ignored.

The main remaining problem is not algorithm choice. It is documentation
consistency before implementation. Some docs still disagree about what is Phase 1
versus Phase 2, and one invariant needs a clearer degraded-mode exception.

## Validation Performed

### Local Data Recheck

Confirmed from the local files:

- `input/task_images/92` contains 357 thermal PNG files and 357 RGB JPG files.
- All 357 filename stems are paired.
- Thermal samples are `640x512`, RGB mode, 8-bit, with identical R/G/B channels.
- RGB samples are `1920x1080` JPG with zero exposed EXIF tags.
- Marker scans found no `FLIR`, `DJI`, `SIYI`, `Radiometric`, `Temp`, `emissiv`,
  or `Sobot` markers in sampled thermal/RGB files.
- Sample thermal percentiles remain consistent with the existing finding that the
  images are relative intensity, not calibrated temperatures.

The two user-marked images were visually rechecked. They support the documented
definition: hot, local-relative, on-panel spots/patches are the target; bright
off-panel objects, ground/grass, rails/frames, and dark gaps are not anomalies.

### External Claim Recheck

Spot-checked sources:

- RaptorMaps InfraredSolarModules:
  `https://github.com/raptormaps/infraredsolarmodules`
- IEC TS 62446-3 preview:
  `https://standards.iteh.ai/catalog/standards/iec/51880fd1-6c19-4cdf-a887-fe72607000a2/iec-ts-62446-3-2017`
- PatchCore paper:
  `https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf`
- PaDiM/anomalib documentation:
  `https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/padim.html`
- Thermal IQA / no-reference sharpness sources referenced by the research docs.

These sources support the major research claims: RaptorMaps dataset size/classes,
IEC outdoor thermography relevance, non-radiometric limitations and geometric
resolution guidance, PatchCore/PaDiM as label-free normal-set anomaly methods,
and no-reference IQA as a reasonable advisory profiler basis.

## Findings

Must fix now (2): #1, #2

| # | Priority | Risk | Value | Effort |
|---|---|---|---|---|
| 1 | must_fix_now | high | high | low |
| 2 | must_fix_now | high | high | low |
| 3 | should_fix_before_phase_complete | med | high | low |
| 4 | should_fix_before_phase_complete | low | med | low |
| 5 | backlog | low | med | low |

### Finding Details

1. **Scope contradiction.** Design/research marks variant runner, synthetic
   injection, RGB cross-check, and PatchCore as `[NOW]`, while `roadmap.md` and
   `activeContext.md` defer them to Phase 2.
   Reason: broken implementation contract before S1.

2. **Panel-gating versus degraded fallback.** `panel-gating mandatory` conflicts
   with `full-frame degraded fallback` unless the degraded-mode exception is
   explicit in requirements/design, not only implementation notes.
   Reason: implementers can either report off-panel detections or suppress
   fallback.

3. **Phase 1 smoke validation is not canonical.** The smoke validation is only
   in the advisory review, not promoted into roadmap/canonical acceptance with
   explicit positive/negative fixtures.
   Reason: needed to guard the first detector against the clearest user
   feedback.

4. **IEC wind wording needs source precision.** IEC condition wording says
   `wind < 5 m/s`; checked sources support the 600 W/m2 and 5x5-pixels guidance,
   but not that exact wind value.
   Reason: source precision issue in research/future-data docs.

5. **Non-canonical init docs have stale references.** Moved figures/scripts leave
   stale links, and `FINDINGS.md` says `input/asked.md` is empty, but it now
   contains the assignment.
   Reason: not canonical, but weakens the documentation set if used for debrief
   or onboarding.

## Recommended Next-Session Actions

1. Harmonize Phase 1/Phase 2 language before implementation.
   - Phase 1 should be the default classical pipeline, profiler, masks/overlays,
     JSON/CSV/HTML, config/schema, capabilities manifest, and smoke validation.
   - Phase 2 should be the full variant runner, synthetic injection curves,
     method scorecard, automated RGB cross-check, temporal persistence, and
     PatchCore unless explicitly promoted.

2. Clarify the panel-gating invariant.
   - Normal mode: detections must lie on segmented panel area.
   - Degraded mode: full-frame local-context detections may be emitted only with
     explicit low-confidence/degraded flags, and should still suppress obvious
     off-panel artifacts where possible.

3. Promote the Phase 1 smoke validation guardrail.
   - Positive fixtures: the two user-marked screenshots, translated into explicit
     review regions/boxes before automated use.
   - Negative fixtures: the four raw thermal frames previously identified by the
     user as no-anomaly examples.
   - Pass condition: marked hot panel regions surface, while bright off-panel
     objects, grass/road, rails/frames, and dark gaps are not reported.

4. Tighten source language around IEC conditions.
   - Keep irradiance `>= 600 W/m2` and `>= 5x5 pixels per cell`.
   - Replace or qualify the exact `wind < 5 m/s` claim unless a primary source is
     added for that value.

5. Optionally clean non-canonical init docs after the canonical docs are fixed.
   - Either update links to archived figures/scripts or add a note that those
     files are historical and may contain stale paths.

## Docs Impact

Accepted findings will affect:

- `docs/requirements/thermal-anomaly-detector.md`
- `docs/design/pipeline-architecture.md`
- `docs/research/scope-and-future-data.md`
- `docs/research/anomaly-detection-method-survey.md`
- `roadmap.md`
- `activeContext.md`
- optionally `docs/init-research/*` cleanup

## Bottom Line

No better first algorithm was found. The planned classical, explainable,
hot-only, local-relative, panel-gated detector is still the right first
implementation. Before S1, fix the two documentation contract issues so the
implementation slices are unambiguous.
