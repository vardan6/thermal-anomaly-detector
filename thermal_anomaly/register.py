"""RGB↔thermal registration (design §1 `register`, ADR-0009).

Estimates a homography ``H`` that maps **RGB pixel coordinates → thermal pixel
coordinates** so an RGB-space panel mask (the SAM-on-RGB source) can be warped
into thermal space and used to gate scoring. The two sensors share a fixed rig
(RGB 1920×1080, thermal 640×512, different FOV), so ``H`` is estimated once and
reused; this module owns the single-pair estimate plus the metrics the Q2
validation gate reads.

This is the **riskiest new component** (ADR-0009): cross-modal matching may not
be stable. The stage is advisory-and-continuing — a failed estimate returns a
non-converged result with notes, never raises, so the demo can still render the
overlay and the human can make the go/no-go call. If ``H`` proves unstable the
fallback is to segment directly on thermal.

Two estimators, one contract:
- ``correspondences`` — direct ``findHomography`` over hand-supplied RGB↔thermal
  point pairs (deterministic; the reliable path once a human has clicked a few
  panel corners).
- ``ecc_edges`` — automatic ECC alignment of cross-modal **edge** maps (RGB and
  thermal share panel-frame edges even though intensities are uncorrelated).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class RegistrationResult:
    """Homography estimate for one RGB↔thermal pair plus its gate metrics.

    ``H`` maps homogeneous RGB pixel coordinates to thermal pixel coordinates.
    ``converged`` is False when estimation failed (empty ``H`` falls back to a
    scale-only fit); callers treat a non-converged result as "do not trust".
    """

    H: np.ndarray  # 3×3 float64, RGB coords → thermal coords
    method: str
    converged: bool
    thermal_size: tuple[int, int]  # (w, h)
    rgb_size: tuple[int, int]  # (w, h)
    ecc_score: float | None = None
    edge_overlap: float | None = None  # normalized edge correlation after warp
    max_reproj_error: float | None = None  # thermal px, if correspondences given
    mean_reproj_error: float | None = None  # thermal px, if correspondences given
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the demo trace / run manifest."""
        return {
            "method": self.method,
            "converged": self.converged,
            "H": [round(float(v), 6) for v in self.H.ravel().tolist()],
            "ecc_score": _round_opt(self.ecc_score),
            "edge_overlap": _round_opt(self.edge_overlap),
            "max_reproj_error_px": _round_opt(self.max_reproj_error),
            "mean_reproj_error_px": _round_opt(self.mean_reproj_error),
            "notes": self.notes,
        }


def _round_opt(value: float | None) -> float | None:
    return round(float(value), 4) if value is not None else None


def _to_u8_gray(image: np.ndarray) -> np.ndarray:
    """Coerce any decoded image to a single-channel uint8."""
    array = np.asarray(image)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.dtype != np.uint8:
        array = _to_u8_gray_float(array)
    return array


def _to_u8_gray_float(array: np.ndarray) -> np.ndarray:
    lo, hi = float(array.min()), float(array.max())
    span = hi - lo if hi > lo else 1.0
    return (np.clip((array - lo) / span, 0.0, 1.0) * 255.0).astype(np.uint8)


def _edge_map(gray_u8: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Blurred Canny edge map as float32 in [0, 1] — the cross-modal signal."""
    edge = cfg["edge"]
    edges = cv2.Canny(gray_u8, int(edge["canny_low"]), int(edge["canny_high"]))
    sigma = float(edge.get("blur_sigma", 0.0))
    smoothed = cv2.GaussianBlur(edges, (0, 0), sigma) if sigma > 0 else edges
    return (smoothed.astype(np.float32) / 255.0)


def _scale_matrix(src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    """Homography mapping ``src`` pixel coords to a resized ``dst`` grid."""
    sw, sh = src_size
    dw, dh = dst_size
    return np.array(
        [[dw / sw, 0.0, 0.0], [0.0, dh / sh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def _edge_overlap(warped_rgb_edges: np.ndarray, thermal_edges: np.ndarray) -> float:
    """Zero-normalized cross-correlation of two edge maps (alignment proxy)."""
    a = warped_rgb_edges.ravel().astype(np.float64)
    b = thermal_edges.ravel().astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > 0 else 0.0


def _reprojection_errors(
    H: np.ndarray, correspondences: list[list[float]]
) -> tuple[float, float]:
    """Mean and max reprojection error (thermal px) over RGB↔thermal point pairs."""
    rgb = np.array([[c[0], c[1]] for c in correspondences], dtype=np.float64)
    thermal = np.array([[c[2], c[3]] for c in correspondences], dtype=np.float64)
    projected = cv2.perspectiveTransform(rgb.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - thermal, axis=1)
    return float(errors.mean()), float(errors.max())


def _estimate_from_correspondences(
    correspondences: list[list[float]],
    thermal_size: tuple[int, int],
    rgb_size: tuple[int, int],
) -> RegistrationResult:
    """Direct homography over supplied RGB↔thermal point pairs (≥4 needed)."""
    if len(correspondences) < 4:
        return _degenerate_result(
            "correspondences", thermal_size, rgb_size,
            [f"need ≥4 correspondences, got {len(correspondences)}"],
        )
    rgb = np.array([[c[0], c[1]] for c in correspondences], dtype=np.float64)
    thermal = np.array([[c[2], c[3]] for c in correspondences], dtype=np.float64)
    H, _ = cv2.findHomography(rgb, thermal, cv2.RANSAC, 3.0)
    if H is None:
        return _degenerate_result(
            "correspondences", thermal_size, rgb_size,
            ["findHomography returned no solution"],
        )
    mean_err, max_err = _reprojection_errors(H, correspondences)
    return RegistrationResult(
        H=H, method="correspondences", converged=True,
        thermal_size=thermal_size, rgb_size=rgb_size,
        mean_reproj_error=mean_err, max_reproj_error=max_err,
    )


def _estimate_from_edges(
    rgb_gray: np.ndarray,
    thermal_gray: np.ndarray,
    thermal_size: tuple[int, int],
    rgb_size: tuple[int, int],
    correspondences: list[list[float]],
    cfg: dict[str, Any],
) -> RegistrationResult:
    """ECC homography over cross-modal edge maps, seeded by a scale-only fit.

    RGB is resized to the thermal grid first (ECC needs equal-sized inputs); the
    resize scale is folded back into the returned ``H`` so it maps *original* RGB
    coordinates. ECC estimates ``warp`` (thermal → resized-RGB); the reported
    ``H`` is ``inv(warp) @ scale`` (original-RGB → thermal).
    """
    tw, th = thermal_size
    scale = _scale_matrix(rgb_size, thermal_size)
    rgb_small = cv2.resize(rgb_gray, (tw, th), interpolation=cv2.INTER_AREA)
    rgb_edges = _edge_map(rgb_small, cfg)
    thermal_edges = _edge_map(thermal_gray, cfg)

    ecc = cfg["ecc"]
    warp = np.eye(3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(ecc["max_iterations"]),
        float(ecc["epsilon"]),
    )
    notes: list[str] = []
    try:
        ecc_score, warp = cv2.findTransformECC(
            thermal_edges, rgb_edges, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5
        )
        converged = True
    except cv2.error as exc:  # ECC failed to converge — fall back to scale-only H
        notes.append(f"ECC did not converge ({_first_line(exc)}); using scale-only H")
        ecc_score = None
        converged = False

    if converged:
        H = np.linalg.inv(warp.astype(np.float64)) @ scale
    else:
        H = scale  # naive scale/paste — explicitly the rejected fallback, flagged

    full_rgb_edges = _edge_map(rgb_gray, cfg)
    warped_rgb_edges = cv2.warpPerspective(full_rgb_edges, H, (tw, th))
    overlap = _edge_overlap(warped_rgb_edges, thermal_edges)

    mean_err = max_err = None
    if len(correspondences) >= 1:
        mean_err, max_err = _reprojection_errors(H, correspondences)

    return RegistrationResult(
        H=H, method="ecc_edges", converged=converged,
        thermal_size=thermal_size, rgb_size=rgb_size,
        ecc_score=ecc_score, edge_overlap=overlap,
        mean_reproj_error=mean_err, max_reproj_error=max_err, notes=notes,
    )


def _degenerate_result(
    method: str,
    thermal_size: tuple[int, int],
    rgb_size: tuple[int, int],
    notes: list[str],
) -> RegistrationResult:
    """Non-converged result carrying a scale-only H (naive fallback, flagged)."""
    return RegistrationResult(
        H=_scale_matrix(rgb_size, thermal_size), method=method, converged=False,
        thermal_size=thermal_size, rgb_size=rgb_size, notes=notes,
    )


def _first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__


def estimate_homography(
    rgb_image: np.ndarray,
    thermal_image: np.ndarray,
    cfg: dict[str, Any],
) -> RegistrationResult:
    """Estimate ``H`` (RGB coords → thermal coords) for one paired frame.

    ``cfg`` is the ``register`` config block. ``method`` selects the estimator;
    ``correspondences`` (``[rgb_x, rgb_y, thermal_x, thermal_y]`` rows) both drive
    the ``correspondences`` estimator and, when present, provide the Q2 gate's
    reprojection-error metric for the ``ecc_edges`` estimator.
    """
    rgb_gray = _to_u8_gray(rgb_image)
    thermal_gray = _to_u8_gray(thermal_image)
    rgb_size = (rgb_gray.shape[1], rgb_gray.shape[0])
    thermal_size = (thermal_gray.shape[1], thermal_gray.shape[0])
    correspondences = [list(map(float, c)) for c in (cfg.get("correspondences") or [])]

    method = cfg.get("method", "ecc_edges")
    if method == "correspondences":
        return _estimate_from_correspondences(correspondences, thermal_size, rgb_size)
    if method == "ecc_edges":
        return _estimate_from_edges(
            rgb_gray, thermal_gray, thermal_size, rgb_size, correspondences, cfg
        )
    raise ValueError(f"Unknown register method: {method!r}")


def warp_rgb_to_thermal(
    rgb_image: np.ndarray, H: np.ndarray, thermal_size: tuple[int, int]
) -> np.ndarray:
    """Warp an RGB-space image/mask into thermal pixel space via ``H``."""
    tw, th = thermal_size
    flags = cv2.INTER_NEAREST if rgb_image.dtype == bool else cv2.INTER_LINEAR
    src = rgb_image.astype(np.uint8) if rgb_image.dtype == bool else rgb_image
    warped = cv2.warpPerspective(src, H, (tw, th), flags=flags)
    return warped.astype(bool) if rgb_image.dtype == bool else warped


def registration_overlay(
    rgb_image: np.ndarray,
    thermal_image: np.ndarray,
    result: RegistrationResult,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Gate visual: thermal edges (green) vs warped-RGB edges (magenta) on the
    thermal frame. Tight alignment shows the two edge sets tracing the same panel
    frames; drift is immediately visible. Returns a BGR uint8 image."""
    rgb_gray = _to_u8_gray(rgb_image)
    thermal_gray = _to_u8_gray(thermal_image)
    thermal_edges = _edge_map(thermal_gray, cfg)
    warped_rgb_edges = warp_rgb_to_thermal(
        _edge_map(rgb_gray, cfg), result.H, result.thermal_size
    )

    base = cv2.cvtColor((thermal_gray * 0.4).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    t = (thermal_edges > 0.2)
    r = (warped_rgb_edges > 0.2)
    base[t] = (0, 255, 0)  # thermal edges: green
    base[r] = (255, 0, 255)  # warped-RGB edges: magenta
    base[t & r] = (255, 255, 255)  # coincident edges: white (good alignment)
    return base
