"""No-reference image-quality profiling (S7, design §`profile`).

Advisory-and-continuing (ADR-0002): this stage *grades* each input frame on
no-reference IQA metrics (survey §3.3) and emits structured warnings, but never
gates — a poor-quality frame still flows through the rest of the pipeline. The
grades/warnings surface in the manifest and the HTML report so a human can judge
how much to trust a frame's detections.

Metrics (all computed on the raw decoded 8-bit frame, before preprocess):

- ``sharpness``     variance of the Laplacian (blur ↓ as this ↓).
- ``saturation``    fraction of pixels at/above ``saturation_level`` (clipping).
- ``contrast``      std-dev of pixel values (dynamic-range proxy).
- ``size``          min(width, height) in px (too-small frames are unreliable).

Each metric is graded ``good`` / ``fair`` / ``poor`` against config cut-points;
a ``poor`` grade (or an unreadable frame) raises a structured warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Metrics where a *higher* value is better (graded against fair/poor floors).
_HIGHER_IS_BETTER = {"sharpness", "contrast"}


@dataclass(frozen=True)
class ProfileResult:
    """One frame's IQA profile: metric values, per-metric grades, warnings."""

    frame_id: str
    readable: bool
    metrics: dict[str, float]
    grades: dict[str, str]
    warnings: list[dict[str, Any]]

    @property
    def worst_grade(self) -> str:
        """Coarsest grade across metrics (``poor`` if any metric is poor)."""
        order = {"good": 0, "fair": 1, "poor": 2, "unknown": 3}
        if not self.grades:
            return "unknown"
        return max(self.grades.values(), key=lambda g: order.get(g, 3))

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the run manifest / report."""
        return {
            "readable": self.readable,
            "worst_grade": self.worst_grade,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "grades": dict(self.grades),
        }


def _decode_gray_u8(path: Path) -> np.ndarray | None:
    """Decode a frame to a single-channel uint8 array, or ``None`` if unreadable.

    Decodes from bytes (off OS-specific path handling, ADR-0007), mirroring the
    preprocess decoder but keeping the raw 8-bit values for IQA."""
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return image  # None on undecodable data


def _grade(metric: str, value: float, cuts: dict[str, float]) -> str:
    """Grade a metric value against its ``fair`` / ``poor`` cut-points."""
    fair, poor = float(cuts["fair"]), float(cuts["poor"])
    if metric in _HIGHER_IS_BETTER:
        if value < poor:
            return "poor"
        if value < fair:
            return "fair"
        return "good"
    # lower is better (saturation): poor when value exceeds the ceiling.
    if value > poor:
        return "poor"
    if value > fair:
        return "fair"
    return "good"


def profile_frame(frame: Any, config: dict[str, Any]) -> ProfileResult:
    """Compute the no-reference IQA profile for one ``ThermalFrame``.

    Pure and side-effect-free; never raises on a bad frame — an unreadable image
    yields an ``unreadable`` warning and empty metrics so the caller can carry on
    (preprocess will record the actual skip)."""
    cfg = config["profile"]
    frame_id = frame.frame_id
    image = _decode_gray_u8(frame.thermal_path)

    if image is None or image.size == 0:
        warning = {
            "frame_id": frame_id,
            "stage": "profile",
            "metric": "readability",
            "grade": "poor",
            "message": "frame is unreadable / undecodable for profiling",
        }
        return ProfileResult(frame_id, False, {}, {}, [warning])

    pixels = image.astype(np.float32)
    height, width = image.shape[:2]
    level = float(cfg["saturation_level"])

    metrics: dict[str, float] = {
        "sharpness": float(cv2.Laplacian(image, cv2.CV_64F).var()),
        "saturation": float(np.mean(pixels >= level)),
        "contrast": float(pixels.std()),
        "size": float(min(width, height)),
    }

    grades: dict[str, str] = {}
    warnings: list[dict[str, Any]] = []
    for metric, value in metrics.items():
        if metric == "size":
            grade = "good" if value >= float(cfg["min_dimension"]) else "poor"
        else:
            grade = _grade(metric, value, cfg[metric])
        grades[metric] = grade
        if grade == "poor":
            warnings.append({
                "frame_id": frame_id,
                "stage": "profile",
                "metric": metric,
                "grade": grade,
                "message": f"{metric} graded poor ({round(value, 4)})",
            })

    return ProfileResult(frame_id, True, metrics, grades, warnings)
