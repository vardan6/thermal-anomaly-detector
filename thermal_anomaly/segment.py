"""Segment stage — classical `PanelSegmenter` with a degraded fallback
(design §1 `segment`, ADR-0002).

Two label-free classical backends run on the preprocessed signal and their panel
masks are OR-fused:

- ``intensity_band`` — panels read as a structured mid/upper intensity band
  against dark sky/ground; Otsu over valid pixels + morphology, with dark
  inter-module gaps falling below threshold so they are masked as non-panel.
- ``geometric`` — Canny edges + morphological closing recover the panel framing
  as filled rectangular structure.

Modules are connected components of the fused mask, filtered by area/aspect from
config (no literals). Confidence is panel-area coverage within a plausible band.
**Detection never requires segmentation** (ADR-0002): when confidence is below
``min_confidence`` the result drops to **degraded full-frame mode** — the whole
valid area becomes one ``local_context`` region, flagged ``degraded=True`` — so
scoring still runs over a sliding-window context downstream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from .geometry import (
    best_quad_fit,
    bbox_polygon,
    fit_component_quads,
    inset_polygon,
    polygon_bbox,
    rasterize_polygon,
)
from .preprocess import PreprocessedFrame


@dataclass(frozen=True)
class Module:
    """One segmented module region (a `local_context` for panel-gated scoring)."""

    module_id: str
    polygon: tuple[tuple[int, int], ...]
    mask: np.ndarray
    face_polygon: tuple[tuple[int, int], ...]
    face_mask: np.ndarray
    area_px: int
    bbox: tuple[int, int, int, int] = field(init=False)  # x, y, w, h in pixels

    def __post_init__(self) -> None:
        polygon = tuple((int(x), int(y)) for x, y in self.polygon)
        mask = np.asarray(self.mask, dtype=bool)
        face_polygon = tuple((int(x), int(y)) for x, y in self.face_polygon)
        face_mask = np.asarray(self.face_mask, dtype=bool)
        object.__setattr__(self, "polygon", polygon)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "face_polygon", face_polygon)
        object.__setattr__(self, "face_mask", face_mask)
        if polygon:
            bbox = polygon_bbox(np.array(polygon, dtype=np.int32))
        else:
            ys, xs = np.where(mask)
            if xs.size:
                bbox = (
                    int(xs.min()),
                    int(ys.min()),
                    int(np.ptp(xs) + 1),
                    int(np.ptp(ys) + 1),
                )
            else:
                bbox = (0, 0, 0, 0)
        object.__setattr__(self, "bbox", bbox)

    @classmethod
    def from_mask(
        cls,
        module_id: str,
        mask: np.ndarray,
        *,
        polygon: tuple[tuple[int, int], ...] | None = None,
        face_mask: np.ndarray | None = None,
        face_polygon: tuple[tuple[int, int], ...] | None = None,
    ) -> "Module":
        mask_bool = np.asarray(mask, dtype=bool)
        if polygon is None:
            ys, xs = np.where(mask_bool)
            if xs.size:
                bbox = (
                    int(xs.min()),
                    int(ys.min()),
                    int(np.ptp(xs) + 1),
                    int(np.ptp(ys) + 1),
                )
                polygon = bbox_polygon(bbox)
            else:
                polygon = tuple()
        if face_mask is None:
            face_mask = mask_bool
        face_mask_bool = np.asarray(face_mask, dtype=bool)
        if face_polygon is None:
            if polygon and face_mask_bool.sum() == mask_bool.sum():
                face_polygon = polygon
            else:
                ys, xs = np.where(face_mask_bool)
                if xs.size:
                    face_polygon = bbox_polygon(
                        (
                            int(xs.min()),
                            int(ys.min()),
                            int(np.ptp(xs) + 1),
                            int(np.ptp(ys) + 1),
                        )
                    )
                else:
                    face_polygon = tuple()
        return cls(
            module_id=module_id,
            polygon=polygon,
            mask=mask_bool,
            face_polygon=face_polygon,
            face_mask=face_mask_bool,
            area_px=int(mask_bool.sum()),
        )


@dataclass(frozen=True)
class ModuleComponent:
    """One filtered connected component before the live `Module` contract."""

    bbox: tuple[int, int, int, int]
    area_px: int
    mask: np.ndarray


@dataclass(frozen=True)
class SegmentationResult:
    """Panel mask + module regions for one frame, with the degraded-mode flag."""

    frame_id: str
    panel_mask: np.ndarray  # bool, True on segmented panel area
    modules: list[Module]
    confidence: float
    degraded: bool
    backend: str
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the run manifest."""
        return {
            "backend": self.backend,
            "confidence": round(self.confidence, 4),
            "degraded": self.degraded,
            "module_count": len(self.modules),
            "panel_fraction": round(float(self.panel_mask.mean()), 4),
            "notes": self.notes,
        }


SegmentTraceFn = Callable[[dict[str, Any]], None]


def _emit_trace(
    tracer: SegmentTraceFn | None,
    *,
    step_id: str,
    name: str,
    description: str,
    rationale: str,
    values: dict[str, Any],
    artifacts: dict[str, np.ndarray] | None = None,
) -> None:
    """Emit one stage-owned trace record when a demo collector is attached."""
    if tracer is None:
        return
    tracer(
        {
            "stage": "segment",
            "step_id": step_id,
            "name": name,
            "description": description,
            "rationale": rationale,
            "values": values,
            "artifacts": artifacts or {},
        }
    )


# --- backends ---------------------------------------------------------------


class PanelSegmenter(ABC):
    """Interface mirrored by `Scorer` (design §1). Backends self-describe via
    ``name`` so the future capabilities manifest/registry can enumerate them."""

    name: str

    @abstractmethod
    def panel_mask(self, pre: PreprocessedFrame, cfg: dict[str, Any]) -> np.ndarray:
        """Return a boolean panel mask for the preprocessed frame."""


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


class IntensityBandSegmenter(PanelSegmenter):
    name = "intensity_band"

    def panel_mask(self, pre: PreprocessedFrame, cfg: dict[str, Any]) -> np.ndarray:
        c = cfg["intensity_band"]
        u8 = (np.clip(pre.clahe, 0.0, 1.0) * 255.0).astype(np.uint8)
        # Otsu over valid pixels only, then apply the threshold to the full frame.
        sample = u8[pre.valid_mask]
        if sample.size == 0:
            return np.zeros(u8.shape, dtype=bool)
        thresh, _ = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # OpenCV's THRESH_BINARY convention: foreground is strictly above thresh.
        mask = (u8 > thresh) & pre.valid_mask
        k = _kernel(int(c["morph_kernel"]))
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)
        return opened.astype(bool)


class GeometricSegmenter(PanelSegmenter):
    name = "geometric"

    def panel_mask(self, pre: PreprocessedFrame, cfg: dict[str, Any]) -> np.ndarray:
        c = cfg["geometric"]
        u8 = (np.clip(pre.clahe, 0.0, 1.0) * 255.0).astype(np.uint8)
        edges = cv2.Canny(u8, int(c["canny_low"]), int(c["canny_high"]))
        k = _kernel(int(c["morph_kernel"]))
        # Close edges into filled rectangular framing, then drop edge debris.
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
        filled = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)
        return (filled.astype(bool)) & pre.valid_mask


_BACKENDS: dict[str, PanelSegmenter] = {
    b.name: b for b in (IntensityBandSegmenter(), GeometricSegmenter())
}


# --- fusion + module extraction ---------------------------------------------


def extract_module_components(
    mask: np.ndarray,
    cfg: dict[str, Any],
    *,
    apply_filters: bool = True,
) -> list[ModuleComponent]:
    """Connected components, with optional reuse of the current module filters."""
    c = cfg["segment"]
    total = mask.size
    min_area = float(c["intensity_band"]["min_module_area_frac"]) * total
    max_area = float(c["intensity_band"]["max_module_area_frac"]) * total
    aspect_max = float(c["module_aspect_max"])

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components: list[ModuleComponent] = []
    for label in range(1, n):  # 0 is background
        x, y, w, h, area = (int(v) for v in stats[label])
        if apply_filters:
            if not (min_area <= area <= max_area):
                continue
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect > aspect_max:
                continue
        component_mask = np.zeros(mask.shape, dtype=bool)
        component_mask[y : y + h, x : x + w] = mask[y : y + h, x : x + w]
        components.append(ModuleComponent(bbox=(x, y, w, h), area_px=area, mask=component_mask))
    return components


def _extract_modules(mask: np.ndarray, cfg: dict[str, Any]) -> list[Module]:
    """Fit and validate one quadrilateral-backed module per filtered component."""
    geometry_cfg = cfg["segment"]["module_geometry"]
    components = extract_module_components(mask, cfg)
    modules: list[Module] = []
    inset_margin_px = float(geometry_cfg.get("face_inset_px", 0.0))
    for component in components:
        if geometry_cfg.get("skip_border_clipped", True) and _touches_image_border(component.bbox, mask.shape):
            continue
        fits = fit_component_quads(
            component.mask,
            approx_epsilon_frac=float(geometry_cfg["approx_epsilon_frac"]),
        )
        best = best_quad_fit(fits)
        if best is None or best.iou is None or best.iou < float(geometry_cfg["accept_iou"]):
            continue
        polygon_arr = np.array(best.polygon, dtype=np.float32)
        poly_mask = rasterize_polygon(mask.shape, polygon_arr)
        face_polygon_arr = inset_polygon(polygon_arr, inset_margin_px)
        if face_polygon_arr is None:
            continue
        face_mask = rasterize_polygon(mask.shape, face_polygon_arr)
        face_mask &= poly_mask
        if not face_mask.any():
            continue
        polygon = tuple((int(x), int(y)) for x, y in np.round(polygon_arr).astype(int))
        face_polygon = tuple((int(x), int(y)) for x, y in np.round(face_polygon_arr).astype(int))
        modules.append(
            Module.from_mask(
                module_id=f"m{len(modules):03d}",
                mask=poly_mask,
                polygon=polygon,
                face_mask=face_mask,
                face_polygon=face_polygon,
            )
        )
    return modules


def segment_frame(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    tracer: SegmentTraceFn | None = None,
) -> SegmentationResult:
    """Run the configured backends, fuse (OR), extract modules, and fall back to
    degraded full-frame mode when confidence is low (ADR-0002)."""
    c = config["segment"]
    notes: list[str] = []

    fused = np.zeros(pre.shape, dtype=bool)
    used: list[str] = []
    for name in c["backends"]:
        backend = _BACKENDS.get(name)
        if backend is None:
            notes.append(f"unknown segmenter backend skipped: {name}")
            continue
        mask = backend.panel_mask(pre, c)
        fused |= mask
        used.append(name)
        _emit_trace(
            tracer,
            step_id=f"backend_{name}",
            name=f"Segment backend: {name}",
            description="Run one configured segmentation backend and record its candidate panel mask.",
            rationale="The demo should show which backend contributed structure before fusion and fallback.",
            values={
                "backend": name,
                "panel_fraction": round(float(mask.mean()), 4),
                "valid_overlap_fraction": round(float((mask & pre.valid_mask).sum()) / max(int(pre.valid_mask.sum()), 1), 4),
            },
            artifacts={"panel_mask": mask},
        )

    modules = _extract_modules(fused, config)
    # Confidence is based on accepted module coverage, while scoring gates on the inset face.
    module_mask = np.zeros(pre.shape, dtype=bool)
    face_mask = np.zeros(pre.shape, dtype=bool)
    for m in modules:
        module_mask |= m.mask
        face_mask |= m.face_mask
    valid_px = max(int(pre.valid_mask.sum()), 1)
    confidence = float(module_mask.sum()) / valid_px

    if not modules or confidence < float(c["min_confidence"]):
        notes.append("low segmentation confidence → degraded full-frame mode")
        full = pre.valid_mask.copy()
        ys, xs = np.where(full)
        if xs.size:
            bbox = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
        else:
            bbox = (0, 0, pre.shape[1], pre.shape[0])
        result = SegmentationResult(
            frame_id=pre.frame_id,
            panel_mask=full,
            modules=[Module.from_mask("full_frame", full, polygon=bbox_polygon(bbox))],
            confidence=confidence,
            degraded=True,
            backend="+".join(used) if used else "none",
            notes=notes,
        )
        _emit_trace(
            tracer,
            step_id="segment_frame",
            name="Fuse panel mask and resolve fallback",
            description="Fuse backend masks, extract accepted module regions, and degrade to full-frame mode when confidence is too low.",
            rationale="Scoring must keep running even when panel segmentation is uncertain, but the trace should expose that fallback.",
            values=result.summary(),
            artifacts={"fused_backend_mask": fused, "panel_mask": result.panel_mask},
        )
        return result

    result = SegmentationResult(
        frame_id=pre.frame_id,
        panel_mask=face_mask,
        modules=modules,
        confidence=confidence,
        degraded=False,
        backend="+".join(used),
        notes=notes,
    )
    _emit_trace(
        tracer,
        step_id="segment_frame",
        name="Fuse panel mask and accept module regions",
        description="Fuse backend masks and keep only accepted module regions for downstream panel-gated scoring.",
        rationale="The final segmentation output is the stage contract used by scoring, not the raw backend union alone.",
        values=result.summary(),
        artifacts={"fused_backend_mask": fused, "panel_mask": result.panel_mask},
    )
    return result


def _touches_image_border(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> bool:
    """True when the bbox reaches any image edge."""
    x, y, w, h = bbox
    height, width = shape
    return x <= 0 or y <= 0 or x + w >= width or y + h >= height
