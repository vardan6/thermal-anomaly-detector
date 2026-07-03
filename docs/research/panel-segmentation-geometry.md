# Panel Segmentation Geometry — Per-Module Polygons & Perspective

> **⚠️ Superseded as the primary approach by ADR-0009** (`sam-rgb-segmentation.md`).
> The classical mask this geometry depends on never cleared `IoU ≥ 0.9` on real
> oblique frames, so panel segmentation moved to SAM-on-RGB. The **frame-inset
> primitives** (`inset_polygon` / `rasterize_polygon`) described here are **retained**
> and reused to strip the frame from a SAM mask; the classical quad path survives only
> as the no-GPU fallback. Read this for the retained geometry, not as the current
> primary plan.

> Research/reference. Date: 2026-06-26. Captured from a web research pass on how
> to segment **individual** PV modules with their true (trapezoidal/polygonal)
> shape from ground-oblique thermal imagery, and how to handle partial panels at
> image borders. Decision recorded in `docs/adr/0002-decision-log.md` (ADR-0008);
> behavior in `docs/requirements/thermal-anomaly-detector.md` §Segment; design in
> `docs/design/pipeline-architecture.md` §segment. See also
> `anomaly-detection-method-survey.md` (method ratings) and `anomaly-taxonomy.md`.

## Problem

Each image contains ~10–15 solar panels viewed from an angle, so a panel is **not
axis-aligned and not rectangular in the image — it is a trapezoid/quadrilateral**
(general convex quad under perspective). We want:

- each panel processed **separately**, scored on the panel face only;
- the **panel borders/frame excluded** (anomalies on the cell face, not the frame);
- panel **edges kept as a separate, later anomaly type** (not mixed into face hits);
- partial panels clipped by the image border handled if cheap, else skipped.

## Current implementation gap (`thermal_anomaly/segment.py`)

- Backends (`IntensityBandSegmenter`, `GeometricSegmenter`) already produce a
  **boolean pixel mask** — which can be any shape.
- But `_extract_modules` reduces each connected component to an **axis-aligned
  bounding box** `Module.bbox = (x, y, w, h)`. The trapezoid is **discarded here**.
- Scorers (`zscore`, `cell_grid` in `score.py`) gate on `panel_mask ∩ bbox`, so an
  angled panel's bbox includes neighbouring panels / gaps / background corners.
- No border exclusion (no polygon inset / erosion of the frame).

## Edge / half-captured panels — decision: skip initially

**Not a big deal to skip.** Adjacent images overlap, so every panel is fully
captured in *some* frame → nothing is lost by ignoring border-clipped panels.
Technically, a clipped panel is no longer a clean quad, which breaks quad fitting
and perspective rectification. The reference tool (PV-Hawk) drops modules whose
mask doesn't match a clean fitted quadrilateral for the same reason. Plan: process
fully-captured interior panels; **exclude components touching the image border**
and components whose mask poorly matches their fitted quad. Cross-frame coverage
of edge panels belongs to the multi-frame layer (design §8), not partial-polygon
reconstruction.

## Recommended approach (classical-first, label-free)

Add a geometry step **after** the fused mask, replacing bbox with a per-module quad:

1. `cv2.findContours` per fused connected component.
2. Fit a **quadrilateral**: `cv2.minAreaRect` (rotated rect) or `cv2.approxPolyDP`
   → 4 corners. The reference method is a **minimum-perimeter enclosing
   quadrilateral** fit to the mask (PV-Hawk).
3. **Acceptance filter**: keep only modules where `IoU(mask, fitted_quad) ≥ 0.9`
   (PV-Hawk's threshold). This validates the trapezoid assumption and naturally
   rejects border-clipped / merged blobs.
4. **Border exclusion**: inset the quad by a configurable margin (shapely
   `polygon.buffer(-m)` or erode the rasterized mask). Gate scoring on the inset
   polygon. The band between full and inset polygon = future **edge-anomaly**
   region.
5. **Optional perspective rectification**: `cv2.getPerspectiveTransform` +
   `cv2.warpPerspective` map each quad to a canonical rectangle, so each panel is
   scored undistorted and a future true cell grid lands on a regular lattice.

Libraries: **OpenCV** (`findContours`, `minAreaRect`/`approxPolyDP`, Hough,
`getPerspectiveTransform`, `warpPerspective`) covers the classical path;
**shapely** for polygon inset / IoU; **segment-anything** only if the classical
quad quality is poor on real images.

## Options ranked (for obtaining the panel shape)

| Approach | Training? | Fit | Notes |
|---|---|---|---|
| **Canny + Hough + perpendicularity + quad fit** (classical) | none | **first move** | Pure OpenCV, no labels; extends `GeometricSegmenter`. Module edges are mutually perpendicular → geometric constraint filters spurious lines. |
| **SAM / SAM 2.1, box-prompted, zero-shot** | none | strong, label-free fallback | SAM 2.1 box-prompts beat CNNs even at low res / poor light. Heavy dep. Get mask → fit quad. |
| **Mask R-CNN (PV-Hawk)** | needs labels | best accuracy, highest cost | Reference pipeline; pretrained IR weights exist to fine-tune. Conflicts with ADR-0001 "no labels" until we have annotations. |
| **SegFormer / lightweight transformer** | needs labels | future | Recent PV-thermal segmentation SOTA. |

## Reference: PV-Hawk per-frame extraction (closest prior art)

Bommes et al. 2021 — open-source (MIT, pure Python + OpenCV) tool extracting
individual PV modules from aerial IR drone video, validated on a 13,640-module
plant. Per-frame recipe: **Mask R-CNN mask → minimum-perimeter enclosing
quadrilateral → IoU≥0.9 filter → homography rectification to a rectangle**.
Full plant mapping uses structure-from-motion (OpenSfM) + GPS, which we lack
(no GPS/IMU in corpus) — so only the **per-frame quad+rectify** part transfers.

## Sources

- Bommes et al. 2021, CV tool for detection/mapping/fault classification of PV
  modules in aerial IR videos — https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448
  (preprint: https://arxiv.org/pdf/2106.07314)
- PV-Hawk (open-source) — https://github.com/LukasBommes/PV-Hawk · docs https://lukasbommes.github.io/PV-Hawk/
- Solar Panel Detection within Complex Backgrounds Using Thermal Images (UAV) — https://www.mdpi.com/1424-8220/20/21/6219
- Automatic detection/classification/localization of defects in large PV plants (UAV IR+RGB) — https://www.sciencedirect.com/science/article/abs/pii/S0196890422012730
- Visual Localization via Semantic Structures in Autonomous PV Plant Inspection (Canny+Hough, perpendicularity) — https://arxiv.org/html/2501.14587
- Lightweight Transformer-Driven Segmentation of Hotspots and Snail Trails (SegFormer) — https://arxiv.org/pdf/2507.20680
- Performance Evaluation of SAM with Variational Prompting for Non-Visible Spectrum Imagery — https://arxiv.org/pdf/2404.12285
</content>
</invoke>
