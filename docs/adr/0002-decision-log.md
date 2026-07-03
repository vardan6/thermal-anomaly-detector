# Decision Log 0002 (ADRs 0008–…)

> Continues `0001-decision-log.md`. Durable decisions + non-obvious rationale +
> rejected alternatives. Behavior in `docs/requirements/`, architecture in
> `docs/design/pipeline-architecture.md`, method rationale in `docs/research/*`.
> This batch accepted in the 2026-06-26 planning pass.

| # | Decision | Status |
|---|---|---|
| 0008 | Per-module polygon (quad) segmentation + border exclusion; skip border-clipped panels | **Superseded by ADR-0009** (classical-first stance); geometry primitives retained as the frame-inset helper |
| 0009 | Segment on RGB with SAM (GPU), transfer masks to thermal via a calibrated homography | Accepted (2026-07-02 redesign) |

---

## ADR-0008 — Per-module polygon segmentation, border exclusion, skip edge panels

> **Superseded by ADR-0009 for the segmentation *source*.** The trapezoid/face-only/
> skip-clipped *behaviour* still holds; what changed is how the per-module polygon is
> obtained. ADR-0008 assumed a classical mask (Otsu ∪ Canny) fed a `minAreaRect`/
> `approxPolyDP` quad fit. On real ground-oblique frames that classical mask never
> cleared the `IoU ≥ 0.9` bar (`progress.md` 2026-06-26; median `module_count = 1` →
> silent full-frame fallback), so the panel source moves to SAM-on-RGB (ADR-0009).
> The `inset_polygon` / `rasterize_polygon` primitives from this ADR are kept and
> reused to strip the frame from a SAM mask.

**Context.** Panels are viewed ground-oblique, so each panel is a **trapezoid /
convex quadrilateral** in the image, not an axis-aligned rectangle. Today
`segment.py` keeps only `Module.bbox = (x, y, w, h)`, so the quad is discarded and
scoring gates on `panel_mask ∩ bbox`, which leaks neighbouring panels, inter-module
gaps, and background corners into an angled panel's region. The user wants each
panel processed separately on the **panel face only**, with the **frame/border
excluded**, and panel **edges treated as a separate anomaly type later**. Research:
`docs/research/panel-segmentation-geometry.md`.

**Decision.**
1. Add a geometry step after mask fusion that fits a **4-corner quadrilateral** per
   connected component (`cv2.minAreaRect` / `approxPolyDP`, reference =
   minimum-perimeter enclosing quad), replacing per-module bbox gating with a
   **rasterized per-module polygon mask**. `Module` carries the polygon; bbox stays
   as a derived convenience field.
2. **Acceptance filter** `IoU(mask, quad) ≥ 0.9` — validates the trapezoid
   assumption and drops merged/garbage blobs.
3. **Exclude the frame/border** by insetting the quad a configurable margin before
   building the gating mask. The full-minus-inset band is reserved for the future
   **edge-anomaly** type (not scored as a face hit now).
4. **Skip border-clipped (partial) panels**: drop components touching the image
   edge. Overlapping capture means every panel is whole in some frame, so no
   coverage is lost; cross-frame recovery is the multi-frame layer's job (design §8),
   not partial-polygon reconstruction.
5. **Classical-first, label-free**: extend the geometric/Hough path. SAM (zero-shot,
   box-prompted) is the label-free fallback if classical quad quality is poor.
   → **Reversed by ADR-0009**: classical quad quality *was* poor on real frames, so
   SAM becomes the primary source rather than the fallback.

**Consequences.** The `segment` stage contract changes: `Module.bbox` →
`Module` with a polygon + rasterized mask; scorers that loop per module
(`zscore`, `cell_grid`, `otsu`) gate on the polygon mask; `characterize` extent
geometry improves (true module-area fraction). Perspective rectification
(`getPerspectiveTransform` / `warpPerspective`) is an optional follow-on that also
sets up a future true cell grid. No new mandatory heavy deps (OpenCV + shapely);
`segment-anything` only if adopted.

**Rejected / deferred.** Mask R-CNN as the segmentation backend now — needs labels,
conflicts with ADR-0001's label-free stance `[FUTURE-IDEA]`. Reconstructing partial
edge panels from a single clipped frame — breaks the quad assumption; deferred to
multi-frame. Keeping axis-aligned bbox gating — leaks off-panel area on oblique
views, the core problem being fixed.

---

## ADR-0009 — Segment on RGB with SAM, transfer masks to thermal via homography

**Context.** The core task is unsolved: the classical segment stage
(`IntensityBandSegmenter` Otsu ∪ `GeometricSegmenter` Canny → axis-aligned quad
fit) does not actually segment panels on this corpus. On real ground-oblique frames
the panels are perspective **trapezoids**, adjacent modules **merge into one
connected blob**, and hot foreground vegetation is grabbed by Otsu — so
`_extract_modules` yields a median `module_count = 1`, confidence stays under
`min_confidence`, and every frame silently drops to **full-frame degraded mode**
(ADR-0002). Scoring then runs over the whole frame including hot grass → ~22
false-positive detections/frame and no usable output. Segmentation is the binding
constraint (user, 2026-07-02).

Two facts reshape the option space since ADR-0008:
- The corpus is **paired**: every thermal frame (640×512) has an RGB frame
  (1920×1080) at the same timestamp, and the **cell grid is crisp in RGB**.
- A **CUDA GPU is available** (RTX 3070, 8 GB, via WSL2), so a foundation
  segmentation model is affordable at batch time.

**Decision.**
1. **Segment panels on the RGB image, not the thermal**, using a **Segment Anything
   Model** (SAM 3 concept/exemplar prompt preferred for per-module masks; SAM 2.1
   box-prompted as the permissive-license fallback). SAM is trained on natural RGB
   and degrades on thermal, so RGB is the correct segmentation source. This becomes
   the **primary** `PanelSegmenter` backend; the classical backends (3.1–3.3) and
   the classical quad prototype are demoted to an optional no-GPU fallback.
2. **Bridge the two sensors with a calibrated homography `H`** (RGB↔thermal). The
   sensors share a fixed rig, so `H` is estimated once from a few pairs by
   cross-modal (edge / mutual-information) matching and reused; per-frame refinement
   only if `H` proves unstable. A **naive resize/paste of the RGB mask onto the
   thermal is explicitly rejected** — the FOVs and resolutions differ.
3. **Strip the frame/mullion to the panel interior**, then **warp the interior mask
   into thermal space via `H`**, and gate scoring to that interior — reusing the
   `inset_polygon` / `rasterize_polygon` primitives kept from ADR-0008. Optionally a
   `"solar cell"` SAM prompt yields interiors directly.
4. **Isolating the panel inner area is the primary task; off-panel anomalies are a
   separate secondary task** (requirements §Problem).
5. **Make degraded mode a loud failure, not a silent full-frame pass.** ADR-0002's
   "advisory-and-continuing" rule stands for the *batch*, but a frame where SAM
   finds no panels must be **flagged/skipped**, not silently full-framed into a
   flood of false positives. This amends the ADR-0002 fallback behaviour.

**Consequences.**
- New pipeline concern: a **RGB↔thermal registration** step (estimate/apply `H`)
  ahead of segmentation transfer. See design §1.
- New runtime dependency: a SAM implementation + checkpoint, and a working
  **CUDA/torch** stack (design §6). CPU inference is possible but slow; GPU is the
  intended path.
- The scorers, characterize, and report stages are **unchanged** — the fix is the
  mask they receive, not how they score. This localises the redesign to segment +
  a new registration step.
- **The segment *contract* changes, not just its config.** SAM emits a *list of
  per-instance masks with scores*, whereas today's `SegmentationResult` is a single
  fused binary mask whose `confidence = module_mask/valid_px` drives the degraded
  trigger. That scalar is meaningless for SAM and OR-fusion doesn't map onto
  per-instance output, so the SAM backend is a **single primary backend (no fusion)**
  and the degrade trigger is redefined to "zero accepted instances" (design §1
  `segment`). The mask-transfer boundary must also **refuse a non-converged
  `RegistrationResult`** rather than consume the scale-only `H`.
- Much of the existing surface becomes dead weight to remove once SAM lands:
  classical segmenters, the quad prototype, anomalib/PatchCore paths, the
  variant/registry/compare research layer, and temporal linking. Cleanup is
  sequenced **after** the SAM path is validated (roadmap), not before.

**Validation gates (must pass before rollout, HITL via `pipeline-demo`).** Both gates
are decided against a **machine-readable per-frame artifact**, not eyeballed overlays
(formats in design §1 `register` / `segment`).
- **Q2 — homography stability (approach-killer, validate first):** `H` gives
  panel-frame corner reprojection error within a few thermal px and is near-constant
  across frames. Sharpened after the 2026-07-03 plan review
  (`docs/reviews/2026-07-03-sam-redesign-plan-review.md`):
  - A homography is exact only for a **planar scene** or a **zero-baseline** camera
    pair. The rig has two physically separated sensors, so at close ground-oblique
    range parallax scales with baseline/depth. **The gate is therefore whether one
    global `H` holds across all depth bands in a frame**, not just a low global mean
    error — report reprojection error **stratified by panel row / depth band**; a good
    global mean can hide a large far-row error.
  - Tie the pass threshold to the **frame-strip inset margin**, not an absolute pixel
    count: transfer warps the *inset* interior, so the criterion is
    `max_reproj_error_px < inset_margin_px` (with margin), which makes the number
    principled rather than arbitrary.
  - **Confound to rule out first:** confirm RGB/thermal capture is time-synced (or the
    offset is bounded). On a moving drone a small inter-sensor time offset produces
    misalignment indistinguishable from parallax and unfixable by any `H` — check this
    before concluding the geometry is at fault.
  - **Explicit failure branch (decide before running the gate):** if one global `H`
    fails across depth bands, route to (a) per-row / per-depth-band `H`, (b) a coarse
    manual 4-corner click per track via the existing `correspondences` path, or (c) a
    looser interior with a larger inset — *not* silently to "segment on thermal," which
    is the classical path already found unfit (~22 FP/frame).
- **Q1 — SAM isolation quality:** SAM-on-RGB yields clean **per-module** masks on
  oblique frames (correct granularity, sky/grass/posts excluded, stable across
  frames). Includes a small prompt A/B: `"solar panel"` vs `"photovoltaic module"`
  vs an image-exemplar prompt, **compared through one normalized output contract**
  (per-module masks + scores → area/quad-plausibility/exclusion post-filter), so the
  A/B ranks segmentation quality, not prompt-API mask counts. Gate artifact per frame:
  `mask_count`, area-fraction distribution, `%` masks passing quad plausibility, IoU to
  hand-marked panels on the 5 frames.

**Rejected / deferred.**
- **Naive RGB-mask → thermal resize/paste** — ignores the FOV/resolution gap;
  replaced by homography transfer.
- **Segmenting on the thermal image** (classical or SAM) — kept only as the no-GPU /
  registration-failure fallback; thermal lacks the crisp cell-grid RGB has.
- **Vulkan / non-CUDA GPU paths for the model** — PyTorch/SAM target CUDA; Vulkan is
  not the route (design §6).
- **Mask R-CNN / supervised training** — still label-hungry (ADR-0001), unchanged.
