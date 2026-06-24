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
from typing import Any

import cv2
import numpy as np

from .preprocess import PreprocessedFrame


@dataclass(frozen=True)
class Module:
    """One segmented module region (a `local_context` for panel-gated scoring)."""

    module_id: str
    bbox: tuple[int, int, int, int]  # x, y, w, h in pixels
    area_px: int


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


def _extract_modules(mask: np.ndarray, cfg: dict[str, Any]) -> list[Module]:
    """Connected components filtered by area fraction and aspect ratio."""
    c = cfg["segment"]
    total = mask.size
    min_area = float(c["intensity_band"]["min_module_area_frac"]) * total
    max_area = float(c["intensity_band"]["max_module_area_frac"]) * total
    aspect_max = float(c["module_aspect_max"])

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    modules: list[Module] = []
    for label in range(1, n):  # 0 is background
        x, y, w, h, area = (int(v) for v in stats[label])
        if not (min_area <= area <= max_area):
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > aspect_max:
            continue
        modules.append(Module(module_id=f"m{len(modules):03d}", bbox=(x, y, w, h), area_px=area))
    return modules


def segment_frame(pre: PreprocessedFrame, config: dict[str, Any]) -> SegmentationResult:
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
        fused |= backend.panel_mask(pre, c)
        used.append(name)

    modules = _extract_modules(fused, config)
    # Confidence = fraction of the valid area covered by accepted module regions.
    module_mask = np.zeros(pre.shape, dtype=bool)
    for m in modules:
        x, y, w, h = m.bbox
        module_mask[y : y + h, x : x + w] |= fused[y : y + h, x : x + w]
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
        return SegmentationResult(
            frame_id=pre.frame_id,
            panel_mask=full,
            modules=[Module(module_id="full_frame", bbox=bbox, area_px=int(full.sum()))],
            confidence=confidence,
            degraded=True,
            backend="+".join(used) if used else "none",
            notes=notes,
        )

    return SegmentationResult(
        frame_id=pre.frame_id,
        panel_mask=module_mask,
        modules=modules,
        confidence=confidence,
        degraded=False,
        backend="+".join(used),
        notes=notes,
    )
