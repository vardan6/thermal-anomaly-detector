# Decision Log 0002 (ADRs 0008–…)

> Continues `0001-decision-log.md`. Durable decisions + non-obvious rationale +
> rejected alternatives. Behavior in `docs/requirements/`, architecture in
> `docs/design/pipeline-architecture.md`, method rationale in `docs/research/*`.
> This batch accepted in the 2026-06-26 planning pass.

| # | Decision | Status |
|---|---|---|
| 0008 | Per-module polygon (quad) segmentation + border exclusion; skip border-clipped panels | Accepted |

---

## ADR-0008 — Per-module polygon segmentation, border exclusion, skip edge panels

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
</content>
