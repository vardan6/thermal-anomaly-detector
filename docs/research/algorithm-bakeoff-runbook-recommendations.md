# Algorithm Bakeoff Runbook Recommendations

> **⚠️ Status: empirical but NOT yet manually reviewed — trust pending.** These
> keep/drop calls come from generated `comparison.json` / `sensitivity_curve.json`
> numbers that have not been eyeballed against the actual detections. They should
> be accurate but are not confirmed. Where they **conflict with prior research**
> (the ChatGPT dump + `anomaly-taxonomy.md` rate top-hat / Otsu / PatchCore as
> useful detectors), the conflict is intentional and unresolved — see
> §"Conflicts with prior research" below. Do not delete those methods on the
> strength of this note alone.

## Context

This note records the recommendation outcome from the Phase 3 bakeoff defined in
[`docs/research/algorithm-bakeoff-runbook.md`](./algorithm-bakeoff-runbook.md).
That runbook owns the method set, scope, commands, and expected artifacts for
the comparison cycle, so this document only summarizes the resulting decision.

These recommendations were produced by reviewing the comparison and injection
artifacts written by that run:

- `outputs/phase3-bakeoff/core/comparison.json`
- `outputs/phase3-bakeoff/core/comparison.html`
- `outputs/phase3-bakeoff/inject/*/sensitivity_curve.json`

Interpretation follows the criteria already defined in the runbook: compare
baseline false-positive pressure against synthetic sensitivity, and especially
check whether `cell_grid` and `patchcore` add enough coverage to justify their
cost.

## Per-method recommendation

### `zscore` — KEEP

- Lowest baseline false-positive pressure by a large margin: `fp/frame mean 1.815`, `p95 11`.
- Only method materially different from the noisy default family: `agreement_with_default 0.373`.
- Synthetic sensitivity is strong once the anomaly is moderately visible: `min_detectable_amplitude 2.0`, `AUC 5.2506`, `91.2%+` detection from amplitude `3.5` onward.
- Tradeoff is weak detection for the smallest injections (`18.0%` at `0.5`, `45.6%` at `1.0`), but the baseline precision advantage is large enough that it remains the anchor method.

### `white_tophat` — DROP

- Very high baseline false positives: `fp/frame mean 21.928`, `p95 34`, near the noisy default ensemble.
- No unique firing pattern in this corpus: `agreement_with_default 1.0`.
- Sensitivity curve is flat and mediocre despite the FP cost: `AUC 3.8163`, roughly `56.6%` to `60.5%` across all amplitudes.
- This run does not show the expected payoff on irregular bright local blobs.

### `otsu` — DROP

- Baseline false positives are much higher than `zscore`: `fp/frame mean 11.787`, `p95 24`.
- No distinct coverage signal versus the other noisy methods: `agreement_with_default 1.0`.
- Worst synthetic sensitivity outcome in the set: `AUC 2.8218`; it never reaches the `0.5` detection-rate threshold, so `min_detectable_amplitude` is `null`.
- No evidence here that it adds useful diffuse-cell coverage worth keeping.

### `cell_grid` — INVESTIGATE

- Better sensitivity than `zscore` at low amplitudes: `46.1%` at `0.5`, `66.6%` at `1.0`, `AUC 5.6375`, `min_detectable_amplitude 1.0`.
- Baseline false positives are still much higher than `zscore`: `fp/frame mean 11.652`, `p95 17`.
- Like `otsu`, it fully overlaps the default/noisy family at frame level: `agreement_with_default 1.0`.
- Keep it out of the primary detector set for now, but investigate whether its extra detections correspond to true mild warm-cell / multi-cell cluster cases. If not, it should be dropped next.

### `patchcore` — DROP

- Best synthetic sensitivity in this bakeoff: `AUC 6.1298`, `min_detectable_amplitude 0.5`, `68.2%` detection already at amplitude `0.5`.
- That recall comes with near-worst baseline noise: `fp/frame mean 21.182`, `p95 36`, `agreement_with_default 1.0`.
- As the in-tree ML baseline, it does not justify its cost when it behaves like a more sensitive version of the same always-firing family.
- It fails the runbook question directly: no evidence here that it earns extra runtime/setup before stronger anomalib methods are reconsidered.

## Cross-method conclusions

- `cell_grid` does show meaningfully better synthetic mild-anomaly coverage than `zscore`, especially at amplitudes `0.5` and `1.0`.
- That does not yet prove better real-corpus mild warm-cell coverage, because `cell_grid` also fires on every frame and has about `6.4x` the baseline FP rate of `zscore`.
- `patchcore` does not earn its runtime cost in the current candidate set because its superior synthetic recall is paired with near-maximal baseline noise and zero distinct frame-level selectivity.
- Immediate anomalib follow-up should wait until the in-tree methods are narrowed further. Based on this run, the next evidence-driven follow-up is targeted inspection of `cell_grid` detections versus `zscore`, not expanding the ML family yet.

## Conflicts with prior research (resolve before acting)

These empirical calls directly disagree with the a-priori research. Both sides are
unconfirmed (numbers unreviewed; research is a-priori), so each conflict is a
**double-check item**, not a settled decision.

| Method | Prior research says | This bakeoff says | How to resolve |
|---|---|---|---|
| `white_tophat` | `anomaly-taxonomy.md`: `Strong` for irregular bright blobs / small fuzzy hotspots; ChatGPT dump scores it 5 | **DROP** — FP/frame ~21.9, flat sensitivity | Inspect whether its extra fires are real irregular-object hits (Confirmed tier) before dropping |
| `otsu` | `anomaly-taxonomy.md`: `Strong` adaptive cross-check; survey §1 "parameter-free generality lever" | **DROP** — worst sensitivity (AUC 2.82), never reaches 0.5 | Confirm it adds no diffuse-cell coverage the others miss |
| `patchcore` | survey §3.1 + taxonomy: the runnable modern/ML baseline | **DROP** — best synthetic recall but near-max FP, no frame-level selectivity | Re-check before any anomalib follow-up; its recall may matter once FP is gated |
| `cell_grid` | `anomaly-taxonomy.md`: `Best` for mild warm cell / multi-cell cluster | **INVESTIGATE** — better low-amplitude recall than `zscore` but ~6.4× its FP rate | Manually check whether its extra detections are true mild warm cells |

Agreement: only `zscore` (`Keep`) is uncontested between research and empirics.

## Current shortlist

- Keep: `zscore`
- Investigate: `cell_grid`
- Drop: `white_tophat`, `otsu`, `patchcore` *(disputed — see conflicts above)*
