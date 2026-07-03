# Evaluation Strategy — Label-Scarce Thermal PV Anomaly Detection

> How methods are evaluated and compared when the dataset has **~no confirmed
> anomalies**. Companion to
> [`anomaly-detection-method-survey.md`](anomaly-detection-method-survey.md)
> (which methods exist) — this file owns *how we judge and compare them*.
> Status: research/reference, not agreed design. Date: 2026-06-23.
>
> **Scope tags** (`[NOW]` / `[FUTURE-DATA]` / `[FUTURE-IDEA]`) per
> [`scope-and-future-data.md`](scope-and-future-data.md): all four evaluation
> pillars are `[NOW]`; quantitative precision/recall from real labels is
> `[FUTURE-DATA]` (no positives in the provided corpus).

---

## 1. The data reality that drives everything here

Hands-on observation of the provided corpus (357 paired frames, track `92`):

- The images are **overwhelmingly normal**. Few — possibly none — contain a
  defect of the type thermal inspection is meant to catch.
- The candidate "anomalies" present are **questionable**:
  - **Scratches / dirt / surface damage** appear on multiple frames — but they
    are **visible in RGB too**, and thermal inspection is not the right tool for
    cosmetic surface damage. Likely soiling / mechanical, not an electrical fault.
  - A few **slightly discolored small panel areas** — genuinely ambiguous; could
    be a mild hot region or could be benign.
- Consequence: **we cannot reliably hand-label positives, and there is no
  ground-truth set.** "What is an anomaly here" is itself unresolved.

This is a **real-world, positive-scarce** dataset, not a balanced benchmark.

### Implications

1. **Frame it as novelty / outlier detection, not classification.** Model
   "normal," flag deviations. This is why feature-embedding methods
   (PatchCore / PaDiM) are a *natural fit*, not just an option — their core
   assumption ("a nominal set, flag the rest") matches the data exactly.
2. **Precision/recall cannot be the primary metric** — recall is undefined with
   ~zero positives. Evaluation must pivot (§3).
3. ~~**The research platform is a co-equal deliverable with the detector.**~~
   **De-scoped by ADR-0009.** The research platform (variant/registry/`compare`/
   `inject`/`bakeoff`) was framed co-equal, but the detector never worked. Priority is
   now the working detector (SAM-on-RGB); the platform is parked legacy. The FP-rate
   metric (§3) still stands as the quality measure.

---

## 2. Working definition of "anomaly" for this task

Do **not** pre-label binary classes. Define the *target* and let the pipeline
**characterize** candidates for human adjudication:

> A region significantly hotter than its own module's neighbours, **in thermal**,
> **not fully explained by a visible surface feature in RGB**.

Each surfaced candidate carries attributes instead of a hard label:

| Attribute | Meaning | Use |
|---|---|---|
| `thermal_severity` | relative z / ΔT vs module background | ranking |
| `visible_in_rgb?` | does a co-located feature appear in RGB? | **discriminator** |
| `extent` | cell / hot-spot / 1/3-band / module | taxonomy mapping |
| `persistence` | # consecutive frames it recurs in | real-vs-transient |

**RGB cross-check (from the data observation):** a **thermal-only** warm region
(hot in thermal, unremarkable in RGB) is a candidate *electrical/thermal* fault;
a region **visible in both** is more likely cosmetic / soiling / surface damage —
a lower-priority class. The report tags candidates accordingly rather than
forcing a yes/no.

---

## 3. Evaluation pillars (no large labeled set required)

### Pillar 1 — False-alarm rate on normal data *(primary metric)*
Since nearly every frame is normal, the best detector **stays quiet**: near-zero
detections per frame, lighting up only on genuine candidates. Rank methods by
**false-positives per frame** across the corpus. A method emitting hundreds of
"anomalies" is wrong by construction. This is the metric that matters most here.

### Pillar 2 — Synthetic anomaly injection *(the only real recall signal)*
Paste **controlled synthetic hot blobs** onto known-normal panel regions, varying
**size** and **contrast/ΔT**, then measure each method's detection rate as a
**sensitivity curve** ("detects a hotspot ≥ N px at ≥ X contrast"). Properties:

- Gives a quantitative **recall/sensitivity** proxy with **zero manual labeling**.
- Standard, defensible technique for label-scarce thermal.
- Directly answers "most *valuable* method" via the
  **sensitivity-vs-false-alarm** tradeoff.
- Injection happens on segmented panel area (so blobs land where defects would),
  with recorded ground-truth boxes → precision/recall computable *on the
  synthetic set only*, clearly labeled as such in reports.

### Pillar 3 — Inter-method agreement + temporal persistence
A spot flagged by **multiple methods** *and* **persisting across overlapping
frames** is likely real; a single-method single-frame hit is likely noise.
Produces an agreement matrix + "found-by-all / found-by-one" buckets. Persistence
exploits the dense ~0.2 s cadence of the moving capture.

### Pillar 4 — RGB cross-check characterization
Per §2: tag each candidate thermal-only vs visible-in-both to separate probable
electrical faults from cosmetic/surface features. Adjudication support, not a
metric — but decisive for triaging the handful of real candidates.

**Manual labels:** `[FUTURE-DATA]` — optional and deferred. If the user later
annotates a small review subset, the harness consumes it for additional
precision-like numbers — but no run *requires* it.

---

## 4. The research platform as a first-class deliverable

The comparison harness is a first-class project deliverable, not a throwaway script.

### Convenient swap / combine / compare
- **Registry + named variants:** each segmenter/scorer self-registers; a run is a
  list of `(preprocess × segmenter × scorer)` variants, config-driven. Adding a
  method = register + one config line.
- **One pass, shared upstream work:** preprocessing + segmentation run once per
  frame and are reused across scorer variants (keyed cache). Only scoring fans
  out → running many methods on 357 frames stays cheap.
- **Ensemble is just another variant:** an `ensemble` scorer wraps children and
  fuses (OR / voting / weighted), so "run several *and* their combination in one
  pass" is free and self-comparing.
- **CLI:** `--methods a,b,c` fans out in one run; outputs land in
  `outputs/<variant>/` with an identical schema so they are diffable.

### Comparison artifacts
- **Per-variant outputs** (overlays, masks, CSV/JSON) — identical schema.
- **Side-by-side overlay grid** per frame for eyeball review.
- **Cross-method agreement report** (counts, pairwise IoU/overlap, agreement
  buckets).
- **Method scorecard** *(primary artifact)* — each method scored on
  **speed × sensitivity × false-alarm × explainability**:

  | Axis | Source |
  |---|---|
  | runtime (ms/frame), peak mem, dependency weight | profiling (user wants *fast* methods surfaced) |
  | synthetic sensitivity curve | Pillar 2 |
  | false-alarm / frame | Pillar 1 |
  | explainability / inspectability | qualitative tag |

  Picking the method becomes reading **one table**, not re-running by hand.

---

## 5. Net decisions (confirmed in planning grill-me)

1. Evaluation basis = the **four pillars** (FP-rate primary + synthetic injection
   + agreement/persistence + RGB cross-check), manual labels optional/deferred.
2. **Synthetic anomaly injection** is a built-in harness feature.
3. **Method scorecard with a speed/cost dimension** is the primary comparison
   artifact.
4. **RGB cross-check** is promoted to a candidate-characterization signal
   (thermal-only vs visible-in-both), not just optional context.
5. Detector default stays the recommended classical ensemble; **PatchCore-style
   memory bank** implemented thin behind the interface — its assumption matches
   this data's normal-heavy reality (see survey §3.1).

---

## 6. Sources

Method and metric sources are listed in
[`anomaly-detection-method-survey.md`](anomaly-detection-method-survey.md) §7
(PaDiM/PatchCore, thermal IQA metrics, PV unsupervised methods, IEC/RaptorMaps
taxonomy). This file adds no new external sources — it is the evaluation
*strategy* derived from the data reality above.
