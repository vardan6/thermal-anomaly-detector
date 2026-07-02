"""ADR-0008 geometry helpers for per-module polygon fitting and border exclusion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class QuadFit:
    """One fitted quadrilateral candidate and its agreement with the mask."""

    method: str
    polygon: tuple[tuple[int, int], ...]
    iou: float | None
    ok: bool
    note: str | None = None

    def to_record(self) -> dict[str, object]:
        return {
            "method": self.method,
            "polygon": [list(point) for point in self.polygon],
            "iou": None if self.iou is None else round(self.iou, 4),
            "ok": self.ok,
            "note": self.note,
        }


def rasterize_polygon(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    """Return a filled boolean mask for a polygon on the given image shape."""
    mask = np.zeros(shape, dtype=np.uint8)
    points = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    if points.ndim != 2 or len(points) < 3:
        return mask.astype(bool)
    cv2.fillConvexPoly(mask, points, 1)
    return mask.astype(bool)


def inset_polygon(polygon: np.ndarray, margin_px: float) -> np.ndarray | None:
    """Inset a convex polygon by ``margin_px`` using offset-edge intersections."""
    pts = np.asarray(polygon, dtype=np.float32)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    margin = float(margin_px)
    if margin <= 0:
        return pts.copy()

    orientation = _signed_area(pts)
    if abs(orientation) < 1e-6:
        return None

    inset_points: list[np.ndarray] = []
    count = len(pts)
    for idx in range(count):
        prev_a = pts[(idx - 1) % count]
        prev_b = pts[idx]
        next_a = pts[idx]
        next_b = pts[(idx + 1) % count]
        prev_line = _offset_line(prev_a, prev_b, margin, orientation)
        next_line = _offset_line(next_a, next_b, margin, orientation)
        if prev_line is None or next_line is None:
            return None
        point = _intersect_lines(prev_line, next_line)
        if point is None or not np.all(np.isfinite(point)):
            return None
        inset_points.append(point)

    inset = np.array(inset_points, dtype=np.float32)
    if abs(_signed_area(inset)) < 1e-6:
        return None
    return inset


def polygon_bbox(polygon: np.ndarray) -> tuple[int, int, int, int]:
    """Axis-aligned bbox for a polygon, inclusive of the max pixel."""
    points = np.round(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    if points.ndim != 2 or len(points) == 0:
        return (0, 0, 0, 0)
    xs = points[:, 0]
    ys = points[:, 1]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def bbox_polygon(bbox: tuple[int, int, int, int]) -> tuple[tuple[int, int], ...]:
    """Rectangle polygon matching the bbox convention `(x, y, w, h)`."""
    x, y, w, h = (int(v) for v in bbox)
    if w <= 0 or h <= 0:
        return tuple()
    return (
        (x, y),
        (x + w - 1, y),
        (x + w - 1, y + h - 1),
        (x, y + h - 1),
    )


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    """Boolean mask IoU. Returns 0 when both masks are empty."""
    inter = int(np.logical_and(left, right).sum())
    union = int(np.logical_or(left, right).sum())
    return float(inter) / union if union else 0.0


def rectified_quad_size(polygon: np.ndarray) -> tuple[int, int]:
    """Canonical rectified `(width, height)` for a quad."""
    quad = _as_ordered_quad(polygon)
    top = float(np.linalg.norm(quad[1] - quad[0]))
    bottom = float(np.linalg.norm(quad[2] - quad[3]))
    left = float(np.linalg.norm(quad[3] - quad[0]))
    right = float(np.linalg.norm(quad[2] - quad[1]))
    width = max(int(round(max(top, bottom))), 1)
    height = max(int(round(max(left, right))), 1)
    return width, height


def rectification_transform(
    polygon: np.ndarray,
    *,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Homography that maps a quad to its canonical rectangle."""
    quad = _as_ordered_quad(polygon)
    width, height = rectified_quad_size(quad) if size is None else size
    dst = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(quad, dst), (width, height)


def warp_quad(
    image: np.ndarray,
    polygon: np.ndarray,
    *,
    size: tuple[int, int] | None = None,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: int | float = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Perspective-warp `image` so `polygon` becomes a canonical rectangle."""
    transform, (width, height) = rectification_transform(polygon, size=size)
    warped = cv2.warpPerspective(
        np.asarray(image),
        transform,
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return warped, transform


def fit_component_quads(
    component_mask: np.ndarray,
    *,
    approx_epsilon_frac: float,
) -> list[QuadFit]:
    """Fit the current classical quad candidates to one component mask."""
    contour = _largest_contour(component_mask)
    if contour is None:
        note = "no contour found"
        return [
            QuadFit("min_area_rect", tuple(), None, False, note),
            QuadFit("approx_poly_dp", tuple(), None, False, note),
        ]
    return [
        _fit_min_area_rect(component_mask, contour),
        _fit_approx_poly_dp(component_mask, contour, approx_epsilon_frac=approx_epsilon_frac),
    ]


def best_quad_fit(fits: list[QuadFit]) -> QuadFit | None:
    """Return the highest-IoU successful fit, if any."""
    valid = [fit for fit in fits if fit.ok and fit.iou is not None]
    if not valid:
        return None
    return max(valid, key=lambda fit: fit.iou)


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _fit_min_area_rect(mask: np.ndarray, contour: np.ndarray) -> QuadFit:
    rect = cv2.minAreaRect(contour)
    polygon = _order_quad(cv2.boxPoints(rect))
    return _build_fit("min_area_rect", mask, polygon)


def _fit_approx_poly_dp(
    mask: np.ndarray,
    contour: np.ndarray,
    *,
    approx_epsilon_frac: float,
) -> QuadFit:
    perimeter = cv2.arcLength(contour, True)
    epsilon = float(perimeter) * float(approx_epsilon_frac)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) != 4:
        return QuadFit(
            method="approx_poly_dp",
            polygon=tuple(),
            iou=None,
            ok=False,
            note=f"expected 4 vertices, got {len(approx)}",
        )
    polygon = _order_quad(approx.reshape(-1, 2))
    return _build_fit("approx_poly_dp", mask, polygon)


def _build_fit(method: str, mask: np.ndarray, polygon: np.ndarray) -> QuadFit:
    poly_mask = rasterize_polygon(mask.shape, polygon)
    polygon_tuples = tuple((int(x), int(y)) for x, y in np.round(polygon).astype(int))
    return QuadFit(
        method=method,
        polygon=polygon_tuples,
        iou=mask_iou(mask, poly_mask),
        ok=True,
    )


def _order_quad(points: np.ndarray) -> np.ndarray:
    """Stable TL, TR, BR, BL ordering for serialisation/overlay."""
    pts = np.asarray(points, dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def _as_ordered_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"expected quad with shape (4, 2), got {pts.shape}")
    return _order_quad(pts)


def _signed_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _offset_line(
    start: np.ndarray,
    end: np.ndarray,
    margin: float,
    orientation: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    edge = end - start
    length = float(np.linalg.norm(edge))
    if length <= 1e-6:
        return None
    if orientation > 0:
        normal = np.array([-edge[1], edge[0]], dtype=np.float32) / length
    else:
        normal = np.array([edge[1], -edge[0]], dtype=np.float32) / length
    offset = normal * margin
    return start + offset, end + offset


def _intersect_lines(
    line_a: tuple[np.ndarray, np.ndarray],
    line_b: tuple[np.ndarray, np.ndarray],
) -> np.ndarray | None:
    p1, p2 = line_a
    p3, p4 = line_b
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) <= 1e-6:
        return None
    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    px = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom
    py = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom
    return np.array([px, py], dtype=np.float32)
