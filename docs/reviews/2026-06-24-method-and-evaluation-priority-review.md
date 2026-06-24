# Review: Method and Evaluation Priority

Date: 2026-06-24
Status: advisory review for next session; not an accepted ADR by itself.

## Review Scope

This review compares the initial assignment/request, current canonical project
docs, init-research notes, and the six user-referenced images:

- Initial request: `input/asked.md`, summarized by `docs/real-init.md`.
- Current docs: requirements, design, ADR, roadmap, implementation notes, and
  `docs/research/{anomaly-detection-method-survey,evaluation-strategy,scope-and-future-data}.md`.
- Init-research docs:
  `docs/init-research/chatgpt-all.md`,
  `docs/init-research/chatgpt-good.md`,
  `docs/init-research/FINDINGS.md`,
  `docs/init-research/PLAN.md`,
  `docs/init-research/planning_and_research.md`,
  `docs/init-research/README.md`,
  `docs/init-research/SESSION_LOG.md`.
- Image evidence:
  - `input/Screenshot 2026-06-23 231333.png`: user-marked hot on-panel anomalies.
  - `input/Untitled.png`: user-marked hot on-panel anomaly; bright off-panel object
    is not the target.
  - Four raw thermal frames listed by the user as no-anomaly examples.

## Executive Conclusion

The chosen method family is right: the first implementation should remain a
classical, explainable, unsupervised, hot-only, local-relative, panel-gated
pipeline. The current docs do not appear to miss a stronger primary algorithm
from the init-research material.

The main issue is not algorithm choice. It is priority clarity. Some docs say
variant runner, synthetic injection, automated RGB cross-check, and PatchCore are
`[NOW]`, while `roadmap.md` places them in Phase 2. The next session should either
harmonize that scope language or explicitly keep Phase 1 narrow and make Phase 2
the research-platform expansion.

## Evidence From The Images

- The two marked images indicate the target is modest, hot, and on-panel:
  faint diffuse warm patches or small distinct hot spots on cell/module surfaces.
- The four no-anomaly frames still contain strong bright structures: sun-warmed
  ground/road, frame rails, supports, and off-panel objects. These must not be
  reported as anomalies.
- A quick local-contrast sanity check on the four raw frames showed thousands of
  high local-contrast pixels even in no-anomaly frames. This supports the current
  design requirement that segmentation and panel-gating are mandatory before
  reporting detections.

Implication: global brightness thresholding, brightest-pixel ranking, and
ungated local contrast are wrong for this data.

## Method Review

### Keep As Default

1. **Local robust z-score using median/MAD.**
   This should be the workhorse because the target is "hotter than local module
   neighbors", not "brightest in the frame".

2. **White top-hat morphology.**
   This is useful for small local hot spots, but only after panel/gap/frame
   masking. Alone, it is too sensitive to rails and structural edges.

3. **Per-region Otsu.**
   Keep as an adaptive, parameter-light cross-check. It helps the generality goal
   because it does not rely on one fixed global threshold.

4. **CLAHE as a parallel signal.**
   Keep the two-signal design: faithful robust-normalized signal for scoring and
   CLAHE for visualization/optional detection support. The marked faint patches
   justify this.

5. **Panel segmentation and panel-gating before reporting.**
   This is the highest-risk/highest-value pipeline step. Detection quality is
   mostly determined by whether frames, grass, roads, posts, sky, and inter-module
   gaps are excluded.

### Keep, But Not As Phase 1 Default

1. **PatchCore/PaDiM memory bank.**
   Good modern label-free direction because the corpus is mostly normal. It should
   remain off by default until the classical pipeline, normal-frame FP rate, and
   synthetic sensitivity are measured.

2. **Temporal persistence.**
   Valuable for reducing single-frame transients, but ground-oblique moving-camera
   alignment is risky. Phase 1 should only expose neighboring frames in the report;
   true persistence tracking belongs later.

3. **RGB cross-check.**
   Useful as a candidate characterization signal (`thermal_only` vs
   `visible_in_both`). It should not become a hard gate until RGB/thermal alignment
   is validated.

4. **Saliency and region-growing.**
   Region-growing is better as mask refinement after a seeded candidate, not as
   the primary detector. Saliency can remain an adapter or later comparison method.

### Do Not Promote Now

1. **Supervised YOLO/U-Net/Mask R-CNN/SegFormer.**
   No labels, no masks, and no confirmed positive set. These are future options
   after annotation or external labeled data.

2. **Absolute Celsius / IEC Delta-T thresholds.**
   Current data is non-radiometric 8-bit grayscale and evening capture. Absolute
   thresholds would overclaim.

3. **Cold/two-sided anomaly detection.**
   The user-marked target is hot-only. Dark streaks and inter-module gaps are
   explicitly not anomalies and would cause false positives.

4. **Structural/misalignment detection.**
   Not part of the confirmed anomaly definition.

## Evaluation Review

The evaluation strategy is directionally correct:

1. False positives per normal frame should be the primary metric.
2. Synthetic hot-blob injection should provide the recall/sensitivity proxy.
3. Inter-method agreement and temporal persistence are useful later confidence
   signals.
4. RGB cross-check should characterize candidates for human review.

Recommended Phase 1 change: add a small review smoke test before the full
research-platform harness:

- Positive examples: the two user-marked screenshots, translated into explicit
  review regions/boxes before automated use.
- Negative examples: the four raw thermal frames the user called no-anomaly.
- Pass condition: marked hot panel regions are surfaced as candidates, while
  bright off-panel objects, grass/road, rails/frames, and dark gaps are not
  reported.
- Output artifacts: overlay PNG, panel mask, anomaly mask, JSON/CSV rows, and
  the relevant HTML report cards.

This is not a replacement for synthetic injection. It is a Phase 1 guardrail so
the first runnable detector does not regress against the clearest user feedback.

## Init-Research Delta

The init-research docs do not introduce a better primary algorithm. They add
several practical details worth preserving:

| Init-research item | Review outcome |
|---|---|
| Manual review / validation subset | Promote into Phase 1 smoke test. |
| Binary masks as outputs | Preserve as artifacts alongside overlays. |
| Threshold sensitivity run | Add lightweight Phase 1 count report for conservative/default/permissive settings. |
| Contact sheets / preview utilities | Fold into HTML report/profiler output if cheap. |
| RGB-assisted panel masking | Keep as optional fallback, not default. |
| Temporal aggregation | Keep deferred; expose neighboring-frame context now. |
| Region-growing | Keep as later refinement, not primary detector. |
| Video output | Backlog; HTML report and overlays are more useful for review. |

## Recommended Next-Session Actions

1. Keep the algorithm order:
   `load -> profile -> preprocess -> segment -> score -> characterize -> report`.

2. Preserve the default scorer order:
   local robust z-score + white top-hat + per-region Otsu, hot-only, OR-fused,
   with per-channel scores recorded.

3. Add a Phase 1 validation/smoke-test slice or acceptance note:
   two marked-positive examples plus four explicit no-anomaly frames.

4. Harmonize scope language:
   - Phase 1: default classical pipeline, masks/overlays/JSON/CSV/HTML, profiler,
     config/schema, and smoke tests.
   - Phase 2: full variant runner, synthetic injection curves, scorecard,
     automated RGB cross-check, temporal persistence, and PatchCore.

5. Do not change requirements/design/ADR semantics until the above is accepted.
   This review should be considered first, then routed through a normal doc update
   or ADR if the team wants the recommendations to become standing decisions.

## Bottom Line

No better first algorithm was missed. The missing piece is an early validation
guardrail and clearer Phase 1/Phase 2 priority language.
