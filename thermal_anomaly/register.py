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


class RegistrationNotConvergedError(RuntimeError):
    """Raised when a mask-transfer caller tries to consume an untrusted H."""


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
    reproj_error_by_depth_band: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    correspondence_count: int = 0
    ransac_inlier_count: int | None = None
    mean_residual_vector: tuple[float, float] | None = None
    timing_status: str = "unknown"
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the demo trace / run manifest."""
        return {
            "method": self.method,
            "converged": self.converged,
            "H": [round(float(v), 6) for v in self.H.ravel().tolist()],
            "ecc_score": _round_opt(self.ecc_score),
            "edge_overlap": _round_opt(self.edge_overlap),
            "timing": _timing_summary(self.timing_status),
            "ransac_inlier_count": self.ransac_inlier_count,
            "max_reproj_error_px": _round_opt(self.max_reproj_error),
            "mean_reproj_error_px": _round_opt(self.mean_reproj_error),
            "mean_residual_vector_px": _round_vector(self.mean_residual_vector),
            "reproj_error_by_depth_band": _round_band_metrics(self.reproj_error_by_depth_band),
            "correspondence_count": self.correspondence_count,
            "notes": self.notes,
        }


def _round_opt(value: float | None) -> float | None:
    return round(float(value), 4) if value is not None else None


def _round_vector(
    vector: tuple[float, float] | list[float] | np.ndarray | None,
) -> list[float] | None:
    if vector is None:
        return None
    return [round(float(v), 4) for v in vector]


def _timing_summary(status: str) -> dict[str, Any]:
    return {"status": status, "offset_ms": None, "motion_px": None}


def _round_band_metrics(
    bands: dict[str, dict[str, Any] | None],
) -> dict[str, dict[str, Any] | None]:
    if not bands:
        return _empty_depth_bands()
    rounded: dict[str, dict[str, Any] | None] = {}
    for name, metrics in bands.items():
        if metrics is None:
            rounded[name] = None
            continue
        rounded[name] = {
            "count": int(metrics["count"]),
            "mean_reproj_error_px": _round_opt(metrics["mean_reproj_error_px"]),
            "max_reproj_error_px": _round_opt(metrics["max_reproj_error_px"]),
            "mean_residual_vector_px": _round_vector(metrics.get("mean_residual_vector_px")),
        }
    return rounded


DEPTH_BANDS = ("near", "mid", "far")


def _empty_depth_bands() -> dict[str, dict[str, Any] | None]:
    return {name: None for name in DEPTH_BANDS}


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


def _cover_crop_matrix(src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    """Homography mapping ``src`` into ``dst`` by cover-scaling and center-cropping."""
    sw, sh = src_size
    dw, dh = dst_size
    scale = max(dw / sw, dh / sh)
    tx = (dw - (sw * scale)) / 2.0
    ty = (dh - (sh * scale)) / 2.0
    return np.array(
        [[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def _resize_cover_crop(
    gray_u8: np.ndarray,
    dst_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Aspect-preserving cover resize into ``dst_size``, cropping overflow."""
    src_size = (gray_u8.shape[1], gray_u8.shape[0])
    dw, dh = dst_size
    crop = _cover_crop_matrix(src_size, dst_size)
    resized = cv2.warpPerspective(
        gray_u8,
        crop,
        (dw, dh),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return resized, crop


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
    errors = _reprojection_error_values(H, correspondences)
    return float(errors.mean()), float(errors.max())


def _reprojection_residual_vectors(H: np.ndarray, correspondences: list[list[float]]) -> np.ndarray:
    """Per-correspondence residual vector (projected thermal - target thermal)."""
    rgb = np.array([[c[0], c[1]] for c in correspondences], dtype=np.float64)
    thermal = np.array([[c[2], c[3]] for c in correspondences], dtype=np.float64)
    projected = cv2.perspectiveTransform(rgb.reshape(-1, 1, 2), H).reshape(-1, 2)
    return projected - thermal


def _reprojection_error_values(H: np.ndarray, correspondences: list[list[float]]) -> np.ndarray:
    """Per-correspondence reprojection error (thermal px)."""
    return np.linalg.norm(_reprojection_residual_vectors(H, correspondences), axis=1)


def _mean_residual_vector(
    H: np.ndarray, correspondences: list[list[float]]
) -> tuple[float, float] | None:
    if not correspondences:
        return None
    mean = _reprojection_residual_vectors(H, correspondences).mean(axis=0)
    return (float(mean[0]), float(mean[1]))


def _reprojection_errors_by_depth_band(
    H: np.ndarray,
    correspondences: list[list[float]],
    thermal_size: tuple[int, int],
) -> dict[str, dict[str, Any] | None]:
    """Stratify reprojection error by thermal-image row as a depth proxy.

    In the rover ground-oblique view, upper image rows are farther away and lower
    rows are nearer. Correspondence targets are already in thermal coordinates,
    so this stays independent of downstream panel segmentation.
    """
    bands: dict[str, list[tuple[float, np.ndarray]]] = {"near": [], "mid": [], "far": []}
    if not correspondences:
        return _empty_depth_bands()

    _, th = thermal_size
    errors = _reprojection_error_values(H, correspondences)
    residuals = _reprojection_residual_vectors(H, correspondences)
    for corr, error, residual in zip(correspondences, errors, residuals, strict=True):
        y = float(corr[3])
        if y < th / 3.0:
            name = "far"
        elif y < (2.0 * th) / 3.0:
            name = "mid"
        else:
            name = "near"
        bands[name].append((float(error), residual))

    result: dict[str, dict[str, Any] | None] = {}
    for name, values in bands.items():
        if not values:
            result[name] = None
            continue
        arr = np.asarray([error for error, _ in values], dtype=np.float64)
        mean_residual = np.asarray(
            [residual for _, residual in values], dtype=np.float64
        ).mean(axis=0)
        result[name] = {
            "count": int(arr.size),
            "mean_reproj_error_px": float(arr.mean()),
            "max_reproj_error_px": float(arr.max()),
            "mean_residual_vector_px": (float(mean_residual[0]), float(mean_residual[1])),
        }
    return result


def _threshold_comparison(
    max_reproj_error: float | None,
    inset_margin_px: float | None,
) -> dict[str, Any]:
    comparison = {
        "metric": "max_reproj_error_px",
        "operator": "<",
        "threshold": "segment.module_geometry.face_inset_px",
        "threshold_px": _round_opt(inset_margin_px),
        "actual_px": _round_opt(max_reproj_error),
        "passed": None,
        "status": "missing_metric",
    }
    if max_reproj_error is None:
        return comparison
    if inset_margin_px is None:
        return {**comparison, "status": "missing_threshold"}
    return {
        **comparison,
        "passed": float(max_reproj_error) < float(inset_margin_px),
        "status": "pass" if float(max_reproj_error) < float(inset_margin_px) else "fail",
    }


def _depth_band_threshold_comparisons(
    bands: dict[str, dict[str, Any] | None],
    inset_margin_px: float | None,
) -> dict[str, dict[str, Any]]:
    comparisons: dict[str, dict[str, Any]] = {}
    rounded = _round_band_metrics(bands)
    for name in DEPTH_BANDS:
        metrics = rounded.get(name)
        max_error = None if metrics is None else metrics["max_reproj_error_px"]
        comparisons[name] = _threshold_comparison(max_error, inset_margin_px)
    return comparisons


def _gate_readiness(result: RegistrationResult) -> dict[str, Any]:
    bands = _round_band_metrics(result.reproj_error_by_depth_band)
    missing_bands = [name for name in DEPTH_BANDS if bands.get(name) is None]
    reasons: list[str] = []
    if result.correspondence_count == 0:
        reasons.append("missing_correspondences")
    elif result.max_reproj_error is None or result.mean_reproj_error is None:
        reasons.append("missing_reprojection_metrics")
    if missing_bands:
        reasons.append("missing_depth_band_metrics")

    return {
        "ready": not reasons,
        "status": "ready" if not reasons else reasons[0],
        "reasons": reasons,
        "missing_depth_bands": missing_bands,
    }


def registration_gate_artifact(
    frame_id: str,
    result: RegistrationResult,
    *,
    inset_margin_px: float | None = None,
) -> dict[str, Any]:
    """Machine-readable Q2 gate record for one frame."""
    bands = _round_band_metrics(result.reproj_error_by_depth_band)
    readiness = _gate_readiness(result)
    return {
        "frame_id": frame_id,
        "method": result.method,
        "H": [[round(float(v), 6) for v in row] for row in result.H.tolist()],
        "timing": _timing_summary(result.timing_status),
        "correspondence_count": result.correspondence_count,
        "ransac_inlier_count": result.ransac_inlier_count,
        "mean_reproj_error_px": _round_opt(result.mean_reproj_error),
        "max_reproj_error_px": _round_opt(result.max_reproj_error),
        "mean_residual_vector_px": _round_vector(result.mean_residual_vector),
        "reproj_error_by_depth_band": bands,
        "edge_overlap": _round_opt(result.edge_overlap),
        "converged": result.converged,
        "gate_ready": readiness["ready"],
        "gate_status": readiness["status"],
        "gate_readiness": readiness,
        "threshold_comparison": _threshold_comparison(result.max_reproj_error, inset_margin_px),
        "depth_band_threshold_comparison": _depth_band_threshold_comparisons(
            result.reproj_error_by_depth_band,
            inset_margin_px,
        ),
    }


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
            correspondence_count=len(correspondences),
        )
    rgb = np.array([[c[0], c[1]] for c in correspondences], dtype=np.float64)
    thermal = np.array([[c[2], c[3]] for c in correspondences], dtype=np.float64)
    H, inlier_mask = cv2.findHomography(rgb, thermal, cv2.RANSAC, 3.0)
    if H is None:
        return _degenerate_result(
            "correspondences", thermal_size, rgb_size,
            ["findHomography returned no solution"],
            correspondence_count=len(correspondences),
        )
    mean_err, max_err = _reprojection_errors(H, correspondences)
    return RegistrationResult(
        H=H, method="correspondences", converged=True,
        thermal_size=thermal_size, rgb_size=rgb_size,
        mean_reproj_error=mean_err, max_reproj_error=max_err,
        mean_residual_vector=_mean_residual_vector(H, correspondences),
        reproj_error_by_depth_band=_reprojection_errors_by_depth_band(
            H, correspondences, thermal_size
        ),
        correspondence_count=len(correspondences),
        ransac_inlier_count=int(inlier_mask.sum()) if inlier_mask is not None else None,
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

    RGB is aspect-preserving cover-cropped to a thermal-sized canvas first (ECC
    needs equal-sized inputs); that crop transform is folded back into the
    returned ``H`` so it maps *original* RGB coordinates. ECC estimates ``warp``
    (thermal → cropped-RGB); the reported ``H`` is ``inv(warp) @ crop``
    (original-RGB → thermal).
    """
    tw, th = thermal_size
    rgb_cropped, crop = _resize_cover_crop(rgb_gray, thermal_size)
    rgb_edges = _edge_map(rgb_cropped, cfg)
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
        H = np.linalg.inv(warp.astype(np.float64)) @ crop
    else:
        H = crop  # naive cover crop — explicitly the rejected fallback, flagged

    full_rgb_edges = _edge_map(rgb_gray, cfg)
    warped_rgb_edges = cv2.warpPerspective(full_rgb_edges, H, (tw, th))
    overlap = _edge_overlap(warped_rgb_edges, thermal_edges)
    min_overlap = float(cfg.get("min_edge_overlap", 0.0))
    if converged and overlap < min_overlap:
        notes.append(
            f"edge overlap {overlap:.4f} below minimum {min_overlap:.4f}; "
            "treating ECC homography as non-converged"
        )
        converged = False

    mean_err = max_err = None
    if len(correspondences) >= 1:
        mean_err, max_err = _reprojection_errors(H, correspondences)
    by_depth_band = _reprojection_errors_by_depth_band(H, correspondences, thermal_size)

    return RegistrationResult(
        H=H, method="ecc_edges", converged=converged,
        thermal_size=thermal_size, rgb_size=rgb_size,
        ecc_score=ecc_score, edge_overlap=overlap,
        mean_reproj_error=mean_err, max_reproj_error=max_err,
        mean_residual_vector=_mean_residual_vector(H, correspondences),
        reproj_error_by_depth_band=by_depth_band,
        correspondence_count=len(correspondences),
        notes=notes,
    )


def _degenerate_result(
    method: str,
    thermal_size: tuple[int, int],
    rgb_size: tuple[int, int],
    notes: list[str],
    correspondence_count: int = 0,
) -> RegistrationResult:
    """Non-converged result carrying a crop-only H (naive fallback, flagged)."""
    return RegistrationResult(
        H=_cover_crop_matrix(rgb_size, thermal_size), method=method, converged=False,
        thermal_size=thermal_size, rgb_size=rgb_size,
        reproj_error_by_depth_band=_empty_depth_bands(),
        correspondence_count=correspondence_count,
        notes=notes,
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


def require_converged_h(result: RegistrationResult) -> np.ndarray:
    """Return ``H`` only when it is safe for mask-transfer consumers."""
    if not result.converged:
        notes = "; ".join(result.notes) if result.notes else "registration did not converge"
        raise RegistrationNotConvergedError(
            f"Refusing to warp RGB masks with non-converged {result.method} homography: {notes}"
        )
    return result.H


def _warp_rgb_to_thermal_unchecked(
    rgb_image: np.ndarray, H: np.ndarray, thermal_size: tuple[int, int]
) -> np.ndarray:
    """Warp helper for advisory trace visuals that may show failed estimates."""
    tw, th = thermal_size
    flags = cv2.INTER_NEAREST if rgb_image.dtype == bool else cv2.INTER_LINEAR
    src = rgb_image.astype(np.uint8) if rgb_image.dtype == bool else rgb_image
    warped = cv2.warpPerspective(src, H, (tw, th), flags=flags)
    return warped.astype(bool) if rgb_image.dtype == bool else warped


def warp_rgb_to_thermal(rgb_image: np.ndarray, result: RegistrationResult) -> np.ndarray:
    """Warp an RGB-space image/mask into thermal pixel space via a trusted result."""
    return _warp_rgb_to_thermal_unchecked(
        rgb_image,
        require_converged_h(result),
        result.thermal_size,
    )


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
    warped_rgb_edges = _warp_rgb_to_thermal_unchecked(
        _edge_map(rgb_gray, cfg), result.H, result.thermal_size
    )

    base = cv2.cvtColor((thermal_gray * 0.4).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    t = (thermal_edges > 0.2)
    r = (warped_rgb_edges > 0.2)
    base[t] = (0, 255, 0)  # thermal edges: green
    base[r] = (255, 0, 255)  # warped-RGB edges: magenta
    base[t & r] = (255, 255, 255)  # coincident edges: white (good alignment)
    return base
