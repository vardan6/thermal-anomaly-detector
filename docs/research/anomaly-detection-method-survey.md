# Anomaly-Detection Method Survey — Thermal PV Inspection

> Research record backing the **core detection-method** decision (and the input
> **profiler** quality metrics). Compiled during the planning grill-me session.
> Status: research/reference. Not an agreed design — feeds the decision in
> `docs/init-research/PLAN.md` and the planning capture.
>
> Date: 2026-06-23 · Scope: label-free / unsupervised scoring on
> non-radiometric thermal PV imagery, plus profiler quality metrics.
>
> **Scope tags** (`[NOW]` / `[FUTURE-DATA]` / `[FUTURE-IDEA]`) follow the
> convention in [`scope-and-future-data.md`](scope-and-future-data.md). They
> communicate scope intent only — what the current milestone *requires* vs. a
> deliberate roadmap for wider data — and **do not constrain what we build**: what
> ships is set by the planning/grill-me decisions, and every low-hanging fruit or
> essential item is built now regardless of tag.

---

## 0. Why this document exists

The core of the project is *how a region is judged anomalous*. Two focused
research passes were run specifically to avoid welding that decision to the one
dataset on hand (357 non-radiometric 8-bit grayscale frames, ground-oblique,
evening capture). This file curates what those passes found, so the chosen
method can be justified in technical review and extended to wider data later.

Constraints that filter every candidate below:

- **No labels, and ~no positives** — the corpus is overwhelmingly normal with at
  most a few *questionable* candidates (see
  [`evaluation-strategy.md`](evaluation-strategy.md) §1). This is a **novelty /
  outlier-detection** regime, not balanced classification. Supervised detectors
  (YOLO/U-Net/Mask R-CNN/SegFormer) are not first-move options.
- **Mostly non-radiometric** — scores must be *relative* (dimensionless), with a
  pluggable radiometric (°C / IEC ΔT) path for future data.
- **Generality first** — methods that need *zero manual thresholds* are preferred
  as hedges against per-dataset overfitting.
- **Explainability** — outputs must be inspectable in review and operation.

> **How methods are *evaluated and compared* lives in
> [`evaluation-strategy.md`](evaluation-strategy.md)** (FP-rate, synthetic
> injection, agreement/persistence, RGB cross-check, method scorecard). This file
> stays focused on *which methods exist and what they do*.

---

## 1. Method landscape (label-free scoring)

| # | Method | Core idea | Tuning needed | Generality | Deps | Role here | Scope |
|---|--------|-----------|---------------|------------|------|-----------|-------|
| 1 | **Robust z-score (median / MAD)** | flag pixels/regions `> k` MADs above local median | yes (`k`) | high, interpretable | numpy | **primary workhorse** | `[NOW]` |
| 2 | **White top-hat morphology** | `signal − morphological_opening` → small high-contrast blobs | kernel size | high | scipy/cv2 | small-hotspot channel | `[NOW]` |
| 3 | **Per-region Otsu** | automatic bimodal threshold *inside each module* | **none (auto)** | high | skimage | parameter-free cross-check | `[NOW]` |
| 4 | **Saliency analysis** | visual-saliency + temperature properties; *no manual threshold, no samples* | **none** | high | cv2/skimage | confirmation channel | `[FUTURE-DATA]` |
| 5 | **Exp-stretch + region-growing** | contrast-stretch, then grow connected hot regions from seeds | seed / ε | medium | custom | mask refinement | `[FUTURE-DATA]` |
| 6 | **Patch + shallow cluster (k-means / SVM / KNN)** | patch features → cluster healthy/hot/faulty | semi | medium | sklearn | optional | `[FUTURE-IDEA]` |
| 7 | **Autoencoder reconstruction-error** | train on "normal" patches, flag high error | needs training | high (with data) | torch | DL path | `[FUTURE-IDEA]` |
| 8 | **Feature-embedding memory bank (PaDiM / PatchCore)** | pretrained-CNN patch embeddings; score by distance to a **normal** set (Mahalanobis / NN) | no training, no labels (needs nominal set) | high | torch/timm | **advanced backend** | `[NOW]` thin, off-by-default |

### Multi-scale note
Anomalies vary widely in spatial extent (single hot cell → whole module). The
HOTSPOT-YOLO line of work stresses **multi-scale feature aggregation**. The
classical ensemble achieves this for free: top-hat (#2) is the small-scale
channel, module-wide z-score (#1) the large-scale channel.

---

## 2. Pass 1 — classical / unsupervised PV-specific methods

**Question driving the pass:** what is the strongest *classical, label-free*
scorer, and which options reduce dependence on a hand-tuned threshold?

Key takeaways:

- **Parameter-free auto-threshold methods are the real generality lever.** The
  saliency approach is explicitly chosen because it "does not require manual
  threshold setting or large numbers of learning samples." Per-region **Otsu**
  gives the same benefit cheaply. Including one of these directly answers the
  "overfits to current data" risk: the score adapts per image with no magic `k`.
- **Exp-stretch + region-growing** (arXiv 2307.05136) reported beating Weka and
  SAM on hotspot/snail-trail segmentation (Dice ≈ 0.82). Concrete recipe:
  non-linear exponential histogram stretch to expand the bright region, then an
  iterative region-growing segmentation seeded from thermal-threshold pixels
  (`T_h = T_mean + 0.2·T_max`, flag module if anomaly area > 0.2% of module).
  Useful as **mask refinement** on already-confirmed detections, not as the
  primary detector.
- **Patch-wise + shallow classifiers** (thermal+chromatic, 2025) reach ~95%
  with SVM/KNN once features are extracted per patch — but that needs a
  feature/label step heavier than the current baseline warrants.

**Decision influence:** default scorer = ensemble of
**z-score (MAD) + white top-hat + per-region Otsu**, fused with **OR + per-channel
scores recorded** (high recall, filter later). Saliency kept behind the interface.

---

## 3. Pass 2 — modern unsupervised SOTA + temporal + profiler metrics

**Question driving the pass:** is there a *modern, still label-free* method that
beats classical thresholding and is actually runnable on this data?

### 3.1 Feature-embedding anomaly detection (PaDiM / PatchCore) — the key find

- **PaDiM:** pretrained CNN produces patch embeddings; a multivariate Gaussian
  models the *normal* class per patch location; test patches scored by
  **Mahalanobis distance** to that distribution.
- **PatchCore:** builds a **coreset memory bank** of nominal patch features and
  scores test patches by **nearest-neighbor** distance ("total recall").
- **Why this is a *natural fit*, not just an option:** both need a **nominal
  (normal) set but no labels and no gradient training**. The corpus is
  overwhelmingly normal panel surface — i.e. the data reality (positive-scarce,
  see [`evaluation-strategy.md`](evaluation-strategy.md) §1) *is* the
  model-normal-flag-deviations assumption. Unlike YOLO/U-Net, this is *actually
  runnable* here.
- **Caveats keeping it off-by-default:** ImageNet-pretrained features on
  **non-radiometric grayscale** is a real domain gap; adds `torch`/`timm`; and
  without positives we cannot *prove* it beats the classical ensemble — only
  compare it via the §evaluation pillars.

**Decision (confirmed):** implement a **thin PatchCore-style memory-bank scorer
behind the `Scorer` interface, off-by-default**, built from segmented
normal-panel patches. It is the strongest *defensible* "label-free but modern /
wider" story and its assumption matches the positive-scarce data. The classical
ensemble remains the validated default; method choice is decided **empirically**
via the comparison harness, not asserted. Alternatives rejected: documented stub
only (loses the runnable modern story) and headline detector (domain gap,
unvalidatable).

### 3.2 Temporal / multi-frame (our data is a moving sequence)

- Aerial/UAV thermal-video pipelines (YOLOv3 multi-stage; PV datasets up to
  50k panels / ~5k hotspots) confirm **module extraction before classification**
  and **multi-scale aggregation** as standard practice.
- No off-the-shelf method specifically solved *moving-camera multi-frame
  registration + persistence* for ground-oblique PV — so our temporal stage
  (persistence across overlapping frames to suppress transients/glints) is a
  reasonable, defensible custom step rather than a reimplementation.

### 3.3 Profiler quality metrics (no-reference IQA) — concrete, literature-backed

Replaces hand-wavy "quality" in the advisory profiler with measurable grades:

| Metric | What it catches | Basis |
|---|---|---|
| **Sharpness / blur** (gradient decay after Gaussian; BEW / MTF50) | defocus + **motion blur** (moving robot) | thermal IQA (CVPRW 2020); no-ref sharpness (arXiv 2410.10488) |
| **Saturation** (Percent-Maximal) | clipped highlights that hide hot regions | high-content-screening QC |
| **Contrast / dynamic-range usage** | low-contrast evening frames → expect weaker signatures | thermal IQA |
| **Per-frame size / cost estimate** | throughput / perf warnings | engineering |

These feed the profiler's **report + quality grade** only — advisory, never a
gate (the pipeline always proceeds).

---

## 4. Domain / standards context (carried from prior research)

- **IEC TS 62446-3** governs outdoor IR thermography of PV: irradiance ≥ 600 W/m²,
  clear sky, wind < 5 m/s, near solar noon; rule-of-thumb **ΔT > ~10 °C** = fault;
  **1/3-module hot band = bypass-diode** conduction. **Does not strictly apply to
  our data** (evening, non-radiometric) → justifies the *relative* method `[NOW]`,
  but the taxonomy and absolute ΔT logic are kept for the radiometric branch
  `[FUTURE-DATA]`.
- **RaptorMaps InfraredSolarModules** — 20k IR images, 12 classes (Cell,
  Cell-Multi, Cracking, Hot-Spot(-Multi), Diode(-Multi), Offline-Module,
  Vegetation, Shadowing, Soiling, No-Anomaly). Used as a **vocabulary to map
  toward** `[NOW]` (detections report the class they *map to*, as heuristic), not
  as asserted labels — adopting the full 12-class set as ground truth is
  `[FUTURE-IDEA]` (over-claims on positive-scarce data). Large domain gap (aerial-nadir
  crops vs ground-oblique full frames) limits direct transfer learning.

---

## 5. Net design implications

1. `[NOW]` **`Scorer` interface** (mirrors the `PanelSegmenter` interface) with an
   **ensemble default**: z-score (MAD) + top-hat + per-region Otsu, multi-scale
   by construction, OR-fused with per-channel scores recorded.
2. `[NOW]` **One code path over module-or-full-frame context** — `local_context`
   is the module mask if segmentation succeeded, else a sliding window in
   degraded mode.
3. **Dimensionless score** works for relative intensity `[NOW]` *and* radiometric
   °C `[FUTURE-DATA]`; the radiometric branch feeds real temperatures into the
   same formula and additionally records absolute ΔT.
4. `[NOW]` **Advanced backend:** thin PatchCore-style memory bank, off-by-default,
   built from normal-panel patches — the runnable "wider/modern" story.
5. `[FUTURE-DATA]` **Deferred by current decision** (revisit if they prove
   low-hanging fruit): saliency, region-growing (mask refinement);
   `[FUTURE-IDEA]` autoencoder — documented adapters for now.
6. `[NOW]` **Profiler** uses the §3.3 no-reference IQA metrics for an advisory
   quality grade; never gates the pipeline.

> Full scope classification table: [`scope-and-future-data.md`](scope-and-future-data.md) §2.

---

## 6. Resolved decisions

- **PatchCore-style scorer:** option (a) — thin real implementation behind the
  interface, off-by-default (see §3.1). Resolved.
- **Method selection is empirical**, decided through the comparison harness and
  the four evaluation pillars in [`evaluation-strategy.md`](evaluation-strategy.md),
  not asserted up front. The default ensemble is a *starting point*, not a verdict.

---

## 7. Sources

**Unsupervised / classical PV thermal**
- Unveiling the Invisible — unsupervised segmentation + 3D AR (beat SAM/Weka) — https://arxiv.org/html/2307.05136
- Hotspot detection via saliency analysis (IEEE 2023) — https://ieeexplore.ieee.org/document/10033497
- Improved/background-constrained Otsu IR segmentation — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4996814/
- Thermal + chromatic scalable hotspot detection (2025) — https://www.sciencedirect.com/science/article/pii/S0038092X25009909
- Deteriorated-area detection, unsupervised + AR (Heliyon 2024) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10963330/
- Bright-spot detection via image processing (Frontiers 2022) — https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2022.978247/full

**Modern unsupervised SOTA**
- PaDiM (patch distribution modeling) — https://arxiv.org/pdf/2011.08785
- awesome-industrial-anomaly-detection (PatchCore et al.) — https://github.com/m-3lab/awesome-industrial-anomaly-detection

**Supervised / future-direction (need labels)**
- HOTSPOT-YOLO (lightweight, multi-scale) — https://arxiv.org/pdf/2508.18912
- Lightweight Transformer segmentation of hotspots/snail-trails (2025) — https://arxiv.org/pdf/2507.20680
- Multi-stage YOLOv3 IR+visible UAV PV defect detection — https://arxiv.org/pdf/2111.11709
- Multimodal / Photovoltaic-DETR fault detection (Sci. Reports 2025) — https://www.nature.com/articles/s41598-025-28603-4
- PV module dataset for automated fault detection (PMC 2024) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11683254/

**Image-quality / profiler metrics**
- Objective IQA for thermal infrared (CVPRW 2020) — https://openaccess.thecvf.com/content_CVPRW_2020/papers/w6/Teutsch_An_Evaluation_of_Objective_Image_Quality_Assessment_for_Thermal_Infrared_CVPRW_2020_paper.pdf
- No-reference sharpness metric for satellite imagery (2024) — https://arxiv.org/html/2410.10488
- Image-quality QC workflow / metrics (high-content screens) — https://pmc.ncbi.nlm.nih.gov/articles/PMC3593271/

**Standards / taxonomy (prior research)**
- IEC TS 62446-3 methodology — https://aerialaccuracy.com/resources/iec-62446-3-methodology
- RaptorMaps InfraredSolarModules — https://github.com/RaptorMaps/InfraredSolarModules
