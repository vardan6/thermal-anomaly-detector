"""Characterize stage — attach attributes to candidates, do **not** hard-classify
(design §1 `characterize`, ADR-0001).

Each hot candidate becomes a `Detection` carrying:

- ``polarity: hot`` (single channel — ADR-0003).
- **extent bucket**, geometry-derived from the module mask (fractional area +
  aspect, no literals): ``hot-spot`` / ``multi-hotspot`` / ``diffuse-patch`` /
  ``partial-band`` / ``module-wide``. Degraded context (no module mask) →
  ``hot-spot`` / ``region`` / ``large-region`` by absolute frame-area fraction +
  ``low_confidence_taxonomy``.
- **severity** (ADR-0001): continuous ``intensity^a × extent^b`` (intensity =
  peak local z, dominant), bucketed ``low`` / ``med`` / ``high`` via **corpus
  percentile cut-points** (config override) — a run-level pass, since the cut
  points need every detection's score. Raw score + all axes always recorded.
- **RGB tag** ``thermal_only`` | ``visible_in_both``: round-1 heuristic is
  ``thermal_only`` (the automated visible cross-check is a round-2 deliverable);
  ``rgb_paired`` records whether a visible frame is available to cross-check.
- **``maps_to``** IEC/RaptorMaps class via a config lookup, flagged ``heuristic``.

Stable ``detection_id`` (``frame_id/module_id/dNN``) + normalized bbox feed the
web-readiness per-detection record contract (ADR-0006).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .loader import ThermalFrame
from .score import Candidate, ScoredFrame
from .segment import SegmentationResult

POLARITY = "hot"  # single channel (ADR-0003)
RGB_TAG_DEFAULT = "thermal_only"  # fallback when no RGB pair or decode fails
RGB_TAG_VISIBLE = "visible_in_both"
LOCATION_SCOPE_PANEL = "panel_only"
LOCATION_SCOPE_OUTSIDE = "outside_panel_scope"


def _rgb_visibility(rgb_path: Path, bbox_px: tuple[int, int, int, int], threshold: float) -> bool:
    """True when the visible RGB has local structure (std > threshold) in the candidate bbox.

    A thermal-only electrical fault leaves the surface unremarkable in visible;
    a cosmetic/surface feature appears in both (evaluation-strategy.md §Pillar 4).
    Threshold is on 0-255 uint8 grayscale units.
    """
    try:
        data = np.frombuffer(rgb_path.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False
        h_img, w_img = img.shape
        x, y, w, h = bbox_px
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, w_img), min(y + h, h_img)
        if x2 <= x1 or y2 <= y1:
            return False
        return float(img[y1:y2, x1:x2].std()) > threshold
    except OSError:
        return False


@dataclass(frozen=True)
class Detection:
    """One characterized candidate. ``severity_bucket`` is filled by the run-level
    pass (`assign_severity_buckets`); the continuous ``severity_score`` is per-frame."""

    detection_id: str
    frame_id: str
    module_id: str
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    area_px: int
    polarity: str
    extent: str
    severity_score: float
    severity_axes: dict[str, float]
    location_scope: str
    rgb_tag: str
    rgb_paired: bool
    maps_to: str
    maps_to_heuristic: bool
    channel_scores: dict[str, float]
    channel_hits: dict[str, bool]
    low_confidence_taxonomy: bool

    def to_record(self, severity_bucket: str) -> dict[str, Any]:
        """Full per-detection record (JSON/CSV-ready; web contract, ADR-0006)."""
        return {
            "detection_id": self.detection_id,
            "frame_id": self.frame_id,
            "module_id": self.module_id,
            "bbox_px": list(self.bbox_px),
            "bbox_norm": [round(v, 5) for v in self.bbox_norm],
            "area_px": self.area_px,
            "polarity": self.polarity,
            "extent": self.extent,
            "severity_score": round(self.severity_score, 4),
            "severity_bucket": severity_bucket,
            "severity_axes": {k: round(v, 4) for k, v in self.severity_axes.items()},
            "location_scope": self.location_scope,
            "rgb_tag": self.rgb_tag,
            "rgb_paired": self.rgb_paired,
            "maps_to": self.maps_to,
            "maps_to_heuristic": self.maps_to_heuristic,
            "channel_scores": self.channel_scores,
            "channel_hits": self.channel_hits,
            "low_confidence_taxonomy": self.low_confidence_taxonomy,
            "persistence": 1,
            "track_id": None,
        }


def _extent_bucket(
    cand: Candidate, module_area: int, degraded: bool, frame_area: int, cfg: dict[str, Any]
) -> tuple[str, bool]:
    """Geometry-derived extent bucket; returns ``(bucket, low_confidence)``."""
    e = cfg["extent"]
    _, _, w, h = cand.bbox
    if degraded:  # no module mask → absolute frame-area buckets, flagged low-confidence
        frac = cand.area_px / max(frame_area, 1)
        if frac <= float(e["degraded_hotspot_max_frac"]):
            return "hot-spot", True
        if frac <= float(e["degraded_region_max_frac"]):
            return "region", True
        return "large-region", True

    frac = cand.area_px / max(module_area, 1)
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect >= float(e["band_aspect_min"]) and frac <= float(e["diffuse_max_frac"]):
        return "partial-band", False
    if frac <= float(e["hotspot_max_frac"]):
        return "hot-spot", False
    if frac <= float(e["multi_hotspot_max_frac"]):
        return "multi-hotspot", False
    if frac <= float(e["diffuse_max_frac"]):
        return "diffuse-patch", False
    return "module-wide", False


def _severity_score(cand: Candidate, module_area: int, cfg: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Continuous severity = intensity^a × extent^b (intensity-dominant, ADR-0001).
    Persistence axis is 1.0 until round 2."""
    s = cfg["severity"]
    intensity = max(cand.peak_z, 0.0)
    extent = min(cand.area_px / max(module_area, 1), 1.0)
    score = (intensity ** float(s["intensity_weight"])) * (extent ** float(s["extent_weight"]))
    return score, {"intensity": intensity, "extent": extent, "persistence": 1.0}


def characterize_frame(
    scored: ScoredFrame,
    seg: SegmentationResult,
    frame: ThermalFrame,
    frame_shape: tuple[int, int],
    config: dict[str, Any],
) -> list[Detection]:
    """Turn one frame's candidates into characterized `Detection`s (continuous
    severity; buckets assigned later by `assign_severity_buckets`)."""
    cfg = config["characterize"]
    rgb_threshold = float(cfg.get("rgb_cross_check_threshold", 15.0))
    module_area = {m.module_id: m.area_px for m in seg.modules}
    height, width = frame_shape
    frame_area = height * width
    safe_frame = scored.frame_id.replace("/", "__")

    detections: list[Detection] = []
    for index, cand in enumerate(scored.candidates):
        m_area = module_area.get(cand.module_id, frame_area)
        extent, low_conf = _extent_bucket(cand, m_area, scored.degraded, frame_area, cfg)
        score, axes = _severity_score(cand, m_area, cfg)
        x, y, w, h = cand.bbox
        if frame.has_rgb and _rgb_visibility(frame.rgb_path, cand.bbox, rgb_threshold):
            rgb_tag = RGB_TAG_VISIBLE
        else:
            rgb_tag = RGB_TAG_DEFAULT
        location_scope = LOCATION_SCOPE_OUTSIDE if scored.degraded else LOCATION_SCOPE_PANEL
        detections.append(
            Detection(
                detection_id=f"{safe_frame}/{cand.module_id}/d{index:02d}",
                frame_id=scored.frame_id,
                module_id=cand.module_id,
                bbox_px=cand.bbox,
                bbox_norm=(x / width, y / height, w / width, h / height),
                area_px=cand.area_px,
                polarity=POLARITY,
                extent=extent,
                severity_score=score,
                severity_axes=axes,
                location_scope=location_scope,
                rgb_tag=rgb_tag,
                rgb_paired=frame.has_rgb,
                maps_to=cfg["maps_to"].get(extent, extent),
                maps_to_heuristic=True,
                channel_scores=cand.channel_scores,
                channel_hits=cand.channel_hits,
                low_confidence_taxonomy=low_conf,
            )
        )
    return detections


def severity_cut_points(scores: list[float], config: dict[str, Any]) -> tuple[float, float]:
    """Corpus-percentile (or config-override) cut-points for low/med/high (ADR-0001)."""
    s = config["characterize"]["severity"]
    override = s.get("cut_points")
    if override:
        lo, hi = (float(v) for v in override)
        return lo, hi
    if not scores:
        return 0.0, 0.0
    import numpy as np

    lo, hi = (float(v) for v in np.percentile(scores, s["percentiles"]))
    return lo, hi


def severity_bucket(score: float, cuts: tuple[float, float]) -> str:
    """Map a continuous severity score to ``low`` / ``med`` / ``high``."""
    lo, hi = cuts
    if score < lo:
        return "low"
    if score < hi:
        return "med"
    return "high"
