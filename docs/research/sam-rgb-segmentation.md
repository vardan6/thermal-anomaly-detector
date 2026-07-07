# Research — SAM-on-RGB panel segmentation + RGB↔thermal transfer

> Method rationale for the ADR-0009 redesign. Decision lives in
> `docs/adr/0002-decision-log.md` (ADR-0009); architecture in
> `docs/design/pipeline-architecture.md` §1 (`register`/`segment`) + §6 (GPU/SAM);
> Q2 registration decision in ADR-0010; behavior in
> `docs/requirements/thermal-anomaly-detector.md` §Problem/§4. Supersedes
> the classical approach in `panel-segmentation-geometry.md` (kept as no-GPU fallback).

## Why the classical path failed (motivation)

On the real corpus (ground-oblique, ground-mounted arrays, evening) the classical
segment stage (`IntensityBandSegmenter` Otsu ∪ `GeometricSegmenter` Canny →
axis-aligned quad fit) does not segment panels:

- **Perspective trapezoids** — panels are keystoned, not axis-aligned rectangles, so
  aspect/bbox filters and `minAreaRect` fits reject them.
- **Merged modules** — adjacent modules touch, so connected components return one
  blob, not per-module regions.
- **Hot foreground** — vegetation is bright in thermal; Otsu grabs it as "panel."

Result: median `module_count = 1`, confidence < `min_confidence`, silent full-frame
degraded mode, ~22 false positives/frame. Segmentation is the binding constraint.

## Why SAM, and why on RGB

- **RGB, not thermal.** SAM is trained on natural RGB; it degrades on thermal /
  non-visible imagery. The corpus is paired (thermal 640×512, RGB 1920×1080) and the
  cell grid is crisp in RGB. So segment on RGB and transfer to thermal.
- **SAM does not natively give the frame-free interior.** It segments whole objects
  (a module, sometimes the whole array, sometimes individual cells). Studies adapting
  SAM to PV modules (PVSAM, SAM-PIE) note raw SAM is suboptimal on PV because panel
  semantics differ from natural images — they add geometric/prompt adaptation. So SAM
  isolates the module; the frame/mullion is stripped afterward with the retained
  `inset_polygon` / `rasterize_polygon` primitives (or via a `"solar cell"` prompt).
- SAM replaces the *hard* part (panel-vs-sky/grass/posts, perspective-robust); the
  existing scorers are unchanged.

## SAM variant tradeoffs

| Variant | Prompting | Notes |
|---|---|---|
| **SAM 3** (Nov 2025) | concept/text (`"solar panel"`) + image exemplar | Best quality, per-instance masks in one shot; custom SAM license (broad research+commercial, some restrictions); heavier — fits 8 GB for single-image inference. **Preferred.** |
| **SAM 2 / 2.1** | point/box | 2.1 notably better in sub-optimal lighting/low-res; permissive license. **Fallback.** |
| **MobileSAM / FastSAM** | grid "segment everything" | CPU-friendly; more glue to select panel-shaped masks. Not needed with GPU. |

**Naming note:** there is no "Segment Anything Tree"; the relevant family is
SAM / SAM 2 / SAM 3 (the only SAM+"tree" work is forestry canopy segmentation).

## Is SAM 3 "good enough"? — measured, not assumed

SAM 3 is the right **default** (promptable, zero-training, per-instance masks, and Meta
demos a `"solar panels"` text prompt returning precise masks on aerial imagery). But
"good enough for our frames" is an **empirical Q1 question, not a safe assumption**, for
three documented reasons:

- **Raw SAM-family precision on PV/remote-sensing is uneven.** Raw SAM on building roofs
  scored **IoU 40.4% vs U-Net 73.6%**; SAM is "susceptible to noise, fragmented objects,
  and resolution variation, with limited semantic context." Individual PV-module
  *delineation* by Mask R-CNN on UAV imagery is only **~70–73% F1**. Precise per-module
  boundaries are not guaranteed out of the box.
- **Domain gap.** The published SAM PV successes are **nadir GIS aerial**; our corpus is
  **ground-oblique, evening, non-radiometric**. The `"solar panel"` text prior skews
  nadir/product shots, so it may underperform on keystoned oblique modules.
- **The winning pattern is SAM + adaptation, not raw SAM.** PVSAM (SAM + geometric/edge
  prompts) reaches **F1/IoU > 90%**, well above raw SAM. Dedicated supervised nets
  (PV Segmenter, Mask2Former, YOLOv11-seg) are competitive-to-better and real-time.

**Consequence for the plan:** keep SAM 3 primary, but treat the Q1 gate as a *measured
bake-off on the 5 oblique validation frames*, with a ranked fallback ladder if boundaries
fail the gate:

1. **Image-exemplar prompt** (box/click one panel) instead of / alongside text — usually
   beats the text prior on oblique domain-specific panels. *(Cheapest; try first.)*
2. **Geometry-conditioned prompting** — YOLO/detector boxes or PVSAM-style geometric &
   edge prompts feeding SAM, to pin panel scale/shape.
3. **Fine-tune a small supervised segmenter** (YOLOv11-seg or Mask2Former) on a handful
   of labeled frames — highest ceiling, needs labels + training.

**Inner-area caveat (applies to every option above).** No segmenter returns the
frame-stripped **cell interior** directly — SAM masks the *module object* (frame +
mullions + cells). The inner area is a **separate deterministic step**: either the
retained `inset_polygon`/`rasterize_polygon` inset, or a `"solar cell"` prompt. And
"inner area **on the thermal image**" is not segmentation-only: it couples this Q1
segmentation gate with the Q2 registration transform (`rgb-thermal-registration.md`).
There is no RGB-segmentation shortcut that lands trusted interiors on thermal by itself.

## Prompt strategy (granularity control)

The concept prompt controls mask granularity — we want **per-module**, not one blob
or 60 cells:
- `"solar panel"` / `"photovoltaic module"` → per-module (target).
- `"solar panel array"` → whole field as one mask (too coarse).
- `"solar cell"` → per-cell (too fine, but could yield frame-free interiors directly).
- **Image-exemplar** (box/click one panel) — often beats the text prior on oblique,
  domain-specific panels, since "solar panel" in SAM's training skews nadir/product.

Small A/B (`"solar panel"` vs `"photovoltaic module"` vs image-exemplar) is part of
the Q1 validation gate.

## RGB↔thermal transfer (homography)

- **Naive resize/paste of the RGB mask onto the thermal is wrong** — different FOV and
  resolution. Bridge with a homography `H` (RGB↔thermal).
- Sensors share a fixed rig → `H` estimated once from a few pairs by **cross-modal
  (edge / mutual-information) matching** and reused; per-frame refine only if unstable.
- **Riskiest component** (Q2 gate, validate first): corner reprojection error within a
  few thermal px and near-constant `H` across frames. If unstable (parallax varies
  with distance) → fall back to segmenting directly on thermal.

## Dependencies / risks

- **RGB pairing is now critical-path.** `loader.py` pairs RGB by bare stem across the
  whole tree (`pipeline-steps.md` 0.2 weakness) — tolerable when RGB was optional, but
  a mis-pair now corrupts the primary segmentation source. Harden pairing (prefer the
  timestamped stem within the matching track dir) as part of the SAM rollout.
- GPU/CUDA stack + SAM checkpoint (design §6). CPU works but is slow.
- Per-model VRAM / checkpoint sizes and desktop-vs-Jetson fit: see the hardware
  requirements table in **design §6**. Summary: SAM 3 wants ~8–12 GB (tight on the
  8 GB RTX 3070, out on ≤8 GB Jetson); SAM 2.1 is far lighter but takes no text
  prompt — image-exemplar prompting instead.

## Validation harness

Both gates run on **5 hand-picked frames via `pipeline-demo`** (near/far row, the
leaning panel, vegetation-heavy foreground, a visible hotspot), each surfaced as a new
demo step: a `register` overlay (warped-RGB edges on thermal) and a SAM mask overlay
(per-module RGB masks + their thermal-warped interiors). Full-corpus run only after
both HITL gates pass. Evaluation metric unchanged: FP-rate/frame on normal data
(`evaluation-strategy.md`).

## Sources

**Primary (prefer these for model capabilities / prompts / license / install):**
- [Meta SAM 3 repo](https://github.com/facebookresearch/sam3) · [SAM 3 arXiv](https://arxiv.org/abs/2511.16719) — text + visual prompts, open-vocabulary all-instance segmentation; HF-gated checkpoints; SAM License.
- [Ultralytics SAM 3 docs](https://docs.ultralytics.com/models/sam-3) — `SAM3SemanticPredictor` (`sam3.pt`) text/exemplar examples; distinguishes concept segmentation from SAM2-style visual prompts.
- [Meta SAM 2 repo](https://github.com/facebookresearch/sam2) — SAM 2.1 checkpoint release + interactive image-prediction API.

**Secondary / domain (context; superseded by the primary docs above for capability claims):**
- [PVSAM — geometric prompts for PV detection](https://www.sciencedirect.com/science/article/abs/pii/S0306261925018677) — SAM + geometric/edge prompts, **F1/IoU > 90%** on PV (raw SAM alone is well below this).
- [SAM 2/2.1 prompt-based solar segmentation across conditions](https://arxiv.org/html/2408.06970)
- [SAM-PIE — PV module enhancement; notes raw-SAM limits on PV](https://www.semanticscholar.org/paper/SAM-PIE:-SAM-Enabled-Photovoltaic-Module-Image-for-Bello-Owolawi/a3db9807efae4a5cd41f1f2ec528510b9c0b4902)
- [SAM 3 — concept prompts ("solar panels")](https://blog.roboflow.com/what-is-sam3/) · [SAM 3 repo/license](https://github.com/facebookresearch/sam3)
- [MobileSAM — lightweight/CPU](https://sh-tsang.medium.com/brief-review-faster-segment-anything-towards-lightweight-sam-for-mobile-applications-c226bd0a3a25) · [SAM 2 speed](https://docs.ultralytics.com/models/sam-2)

**Sufficiency / alternatives evidence (why Q1 must be measured, and the fallback ladder):**
- [SAM vs U-Net on building roofs — SAM IoU 40.4% vs U-Net 73.6%](https://ieeexplore.ieee.org/document/10932868) — raw SAM under-segments in remote sensing; noise/resolution/context sensitivity.
- [Generalized DL model for PV module segmentation (Mask R-CNN, UAV ~70–73% F1)](https://www.sciencedirect.com/science/article/abs/pii/S0038092X24002330)
- [PV Segmenter — frequency-guided edge-aware supervised net for distributed PV](https://www.sciencedirect.com/science/article/abs/pii/S0306261925008670)
- [YOLOv11 + SAM hybrid instance segmentation pipeline](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12189375/) — detector-prompted SAM; YOLO-seg competitive-to-better than Mask R-CNN, real-time.
