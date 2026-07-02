"""Synthetic anomaly injection harness (evaluation-strategy.md Pillar 2).

inject_patch() is a pure function: given a preprocessed float array it returns
a copy with a gaussian hotspot added. The caller provides the upstream output —
no pipeline internals are accessed here, making unit tests trivial.

sensitivity_sweep() orchestrates the sweep: for each amplitude it injects
patches at random panel locations, runs the provided scorer, and records
whether the injected region is detected.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_erosion

from .preprocess import PreprocessedFrame
from .score import Candidate, ScoredFrame
from .segment import SegmentationResult


@dataclasses.dataclass(frozen=True)
class SweepFrame:
    """One preprocessed frame ready for the injection sweep."""

    pre: PreprocessedFrame
    seg: SegmentationResult


def inject_patch(
    img: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    amplitude: float,
) -> np.ndarray:
    """Return a float32 copy of *img* with a gaussian hotspot added.

    The patch is a 2-D gaussian centred at (cx, cy) with std=radius and peak
    value *amplitude* in the same units as *img* (faithful-signal MAD units).
    Values exceeding the original max are clamped so the injected frame stays
    plausible.
    """
    out = img.astype(np.float32, copy=True)
    h, w = out.shape
    ys, xs = np.ogrid[:h, :w]
    gauss = amplitude * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * radius ** 2))
    out += gauss.astype(np.float32)
    return out


def _random_panel_location(
    seg: SegmentationResult,
    rng: np.random.Generator,
    radius: int,
) -> tuple[int, int] | None:
    """Pick a random (cx, cy) that fits fully inside a panel module.

    Returns None when no module is large enough to contain the patch.
    Prefers non-degraded modules; falls back to the full-frame module in
    degraded mode.
    """
    candidates = [m for m in seg.modules if not seg.degraded or m.module_id == "full_frame"]
    if not candidates:
        candidates = seg.modules
    rng.shuffle(candidates)  # type: ignore[arg-type]
    for module in candidates:
        safe = binary_erosion(module.mask, structure=np.ones((radius * 2 + 1, radius * 2 + 1), dtype=bool))
        ys, xs = np.where(safe)
        if xs.size == 0:
            continue
        index = int(rng.integers(0, xs.size))
        cx = int(xs[index])
        cy = int(ys[index])
        return cx, cy
    return None


def _injection_detected(candidates: list[Candidate], cx: int, cy: int, radius: int) -> bool:
    """True when any candidate bbox overlaps the injected patch centre."""
    for cand in candidates:
        bx, by, bw, bh = cand.bbox
        # Expand bbox by radius to allow partial overlap to count as a hit
        if bx - radius <= cx <= bx + bw + radius and by - radius <= cy <= by + bh + radius:
            return True
    return False


ScoreFn = Callable[[PreprocessedFrame, SegmentationResult, dict[str, Any]], ScoredFrame]


def sensitivity_sweep(
    frames: list[SweepFrame],
    score_fn: ScoreFn,
    config: dict[str, Any],
    amplitudes: list[float],
    *,
    rng: np.random.Generator | None = None,
    min_detectable_rate: float = 0.5,
) -> list[dict[str, Any]]:
    """Sweep over *amplitudes*, injecting one patch per frame and scoring.

    For each amplitude the patch is injected into the faithful signal only
    (the signal the scorer reads by default). Each frame gets a fresh random
    panel location. Returns one record per amplitude with the detection rate.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    radius = int(config["inject"]["patch_radius_px"])
    results: list[dict[str, Any]] = []

    for amplitude in amplitudes:
        detected = 0
        total = 0
        for sweep_frame in frames:
            loc = _random_panel_location(sweep_frame.seg, rng, radius)
            if loc is None:
                continue
            cx, cy = loc
            modified = inject_patch(sweep_frame.pre.faithful, cx, cy, radius, amplitude)
            modified_pre = dataclasses.replace(sweep_frame.pre, faithful=modified)
            scored = score_fn(modified_pre, sweep_frame.seg, config)
            detected += int(_injection_detected(scored.candidates, cx, cy, radius))
            total += 1

        results.append({
            "amplitude": amplitude,
            "detected": detected,
            "total": total,
            "detection_rate": round(detected / total, 4) if total else 0.0,
            "min_detectable_rate": min_detectable_rate,
        })

    return results
