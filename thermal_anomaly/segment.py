"""Segment stage — classical `PanelSegmenter` with loud degraded handling.

Two label-free classical backends run on the preprocessed signal and their panel
masks are OR-fused:

- ``intensity_band`` — panels read as a structured mid/upper intensity band
  against dark sky/ground; Otsu over valid pixels + morphology, with dark
  inter-module gaps falling below threshold so they are masked as non-panel.
- ``geometric`` — Canny edges + morphological closing recover the panel framing
  as filled rectangular structure.

Modules are connected components of the fused mask, filtered by area/aspect from
config (no literals). Confidence is reported as accepted panel-area coverage,
but degraded mode is driven by the segment contract: zero accepted instances
means the frame is flagged/skipped with no scoring candidates. The old degraded
full-frame module is retained only when ``classical_fallback_allowed`` is
explicitly enabled for no-GPU/debug runs.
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
from .register import (
    RegistrationNotConvergedError,
    require_converged_h,
    warp_rgb_to_thermal,
)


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
class SamInstance:
    """One normalized SAM-style RGB mask before geometry/thermal transfer."""

    mask: np.ndarray
    score: float | None = None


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
    sam_rgb_q1: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the run manifest."""
        summary = {
            "backend": self.backend,
            "confidence": round(self.confidence, 4),
            "degraded": self.degraded,
            "module_count": len(self.modules),
            "panel_fraction": round(float(self.panel_mask.mean()), 4),
            "notes": self.notes,
        }
        if self.sam_rgb_q1 is not None:
            summary["sam_rgb_q1"] = self.sam_rgb_q1
        return summary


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


def run_sam_rgb_instances(
    rgb_image: np.ndarray,
    cfg: dict[str, Any],
) -> list[SamInstance | dict[str, Any]]:
    """Adapter seam for SAM-like backends.

    Tests monkeypatch this function. The default implementation is intentionally
    small and lazy so importing the package does not require a SAM checkpoint/GPU.
    """
    sam_cfg = cfg["segment"]["sam"]
    model_path = str(sam_cfg["model"])
    try:
        from ultralytics import SAM  # type: ignore
    except ImportError as exc:
        raise RuntimeError("SAM backend unavailable: ultralytics is not installed") from exc

    model = SAM(model_path)
    predict_kwargs: dict[str, Any] = {
        "device": sam_cfg.get("device", "cuda"),
        "verbose": False,
    }
    if sam_cfg.get("prompt_mode") in {"text", "text_concept"}:
        predict_kwargs["texts"] = list(sam_cfg.get("text_prompts") or [])
    results = model(np.asarray(rgb_image), **predict_kwargs)
    instances: list[SamInstance] = []
    for result in results:
        masks = getattr(result, "masks", None)
        if masks is None or getattr(masks, "data", None) is None:
            continue
        data = masks.data
        try:
            mask_array = data.detach().cpu().numpy()
        except AttributeError:
            mask_array = np.asarray(data)
        confs = getattr(getattr(result, "boxes", None), "conf", None)
        if confs is not None:
            try:
                scores = confs.detach().cpu().numpy().tolist()
            except AttributeError:
                scores = np.asarray(confs).tolist()
        else:
            scores = [None] * len(mask_array)
        for mask, score in zip(mask_array, scores, strict=False):
            instances.append(SamInstance(mask=np.asarray(mask, dtype=bool), score=score))
    return instances


def _segment_sam_rgb(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    *,
    rgb_image: np.ndarray | None,
    registration: Any | None,
    tracer: SegmentTraceFn | None,
) -> SegmentationResult:
    """Run the SAM-on-RGB primary backend and transfer accepted interiors."""
    notes: list[str] = []
    backend_name = "sam_rgb"

    if rgb_image is None:
        return _sam_degraded_skip(
            pre,
            config,
            backend_name,
            0.0,
            ["sam_rgb skipped: missing paired RGB image"],
            tracer,
        )
    if registration is None:
        return _sam_degraded_skip(
            pre,
            config,
            backend_name,
            0.0,
            ["sam_rgb skipped: missing registration result"],
            tracer,
        )

    try:
        H = require_converged_h(registration)
    except RegistrationNotConvergedError as exc:
        return _sam_degraded_skip(
            pre,
            config,
            backend_name,
            0.0,
            [f"sam_rgb skipped: {exc}"],
            tracer,
        )

    try:
        raw_instances = run_sam_rgb_instances(rgb_image, config)
    except Exception as exc:
        return _sam_degraded_skip(
            pre,
            config,
            backend_name,
            0.0,
            [f"sam_rgb skipped: SAM model unavailable or failed ({_first_line(exc)})"],
            tracer,
        )

    modules, rejected_notes = _sam_instances_to_thermal_modules(
        raw_instances,
        rgb_image,
        pre.shape,
        H,
        registration,
        config,
    )
    notes.extend(rejected_notes)
    module_mask = np.zeros(pre.shape, dtype=bool)
    face_mask = np.zeros(pre.shape, dtype=bool)
    for module in modules:
        module_mask |= module.mask
        face_mask |= module.face_mask
    valid_px = max(int(pre.valid_mask.sum()), 1)
    confidence = float(module_mask.sum()) / valid_px

    if not modules:
        notes.append("zero accepted instances; frame skipped with no scoring candidates")
        result = SegmentationResult(
            frame_id=pre.frame_id,
            panel_mask=np.zeros(pre.shape, dtype=bool),
            modules=[],
            confidence=confidence,
            degraded=True,
            backend=backend_name,
            notes=notes,
            sam_rgb_q1=_sam_rgb_q1_metrics(pre, config, []),
        )
    else:
        result = SegmentationResult(
            frame_id=pre.frame_id,
            panel_mask=face_mask & pre.valid_mask,
            modules=modules,
            confidence=confidence,
            degraded=False,
            backend=backend_name,
            notes=notes,
            sam_rgb_q1=_sam_rgb_q1_metrics(pre, config, modules),
        )

    _emit_trace(
        tracer,
        step_id="segment_frame",
        name="SAM RGB masks transferred to thermal",
        description=(
            "Run the SAM-on-RGB backend, normalize accepted per-instance masks, "
            "and warp panel interiors into thermal space."
        ),
        rationale=(
            "The primary ADR-0009 segment contract gates scoring on thermal-space "
            "panel interiors transferred from RGB."
        ),
        values=result.summary(),
        artifacts={"panel_mask": result.panel_mask},
    )
    return result


def _sam_degraded_skip(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    backend: str,
    confidence: float,
    notes: list[str],
    tracer: SegmentTraceFn | None,
) -> SegmentationResult:
    result = _degraded_skip(pre, backend, confidence, notes)
    result = SegmentationResult(
        frame_id=result.frame_id,
        panel_mask=result.panel_mask,
        modules=result.modules,
        confidence=result.confidence,
        degraded=result.degraded,
        backend=result.backend,
        notes=result.notes,
        sam_rgb_q1=_sam_rgb_q1_metrics(pre, config, []),
    )
    _emit_trace(
        tracer,
        step_id="segment_frame",
        name="SAM RGB masks skipped",
        description="Return the normalized SAM RGB Q1 metric contract for a skipped frame.",
        rationale="Prompt comparisons need a stable per-frame shape even when SAM cannot produce accepted instances.",
        values=result.summary(),
        artifacts={"panel_mask": result.panel_mask},
    )
    return result


def _sam_rgb_q1_metrics(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    modules: list[Module],
) -> dict[str, Any]:
    valid_px = max(int(pre.valid_mask.sum()), 1)
    area_fractions = [round(float(module.mask.sum()) / valid_px, 6) for module in modules]
    mask_count = len(area_fractions)
    prompt = _sam_prompt_label(config)
    return {
        "backend": str(config["segment"]["sam"].get("model", "sam_rgb")),
        "prompt": prompt,
        "mask_count": mask_count,
        "area_fraction_spread": (
            0.0 if not area_fractions else round(max(area_fractions) - min(area_fractions), 6)
        ),
        "area_fraction_distribution": _numeric_distribution(area_fractions),
        "percent_masks_passing_quad_plausibility": 0.0 if mask_count == 0 else 100.0,
        "quad_plausibility": {
            "passing_count": mask_count,
            "total_count": mask_count,
            "per_mask": [True for _ in modules],
        },
        "iou_to_hand_marked_panels": None,
    }


def _sam_prompt_label(config: dict[str, Any]) -> str | None:
    sam_cfg = config["segment"]["sam"]
    mode = sam_cfg.get("prompt_mode")
    if mode in {"text", "text_concept"}:
        prompts = [str(prompt) for prompt in sam_cfg.get("text_prompts") or []]
        return ", ".join(prompts) if prompts else None
    if mode in {"box_exemplar", "point_exemplar"}:
        return "image-exemplar"
    if mode == "auto_masks":
        return "auto_masks"
    return None


def _numeric_distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "values": [],
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(float(value) for value in values)

    def percentile(frac: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = (len(ordered) - 1) * frac
        lower = int(pos)
        upper = min(lower + 1, len(ordered) - 1)
        weight = pos - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(ordered),
        "values": ordered,
        "min": ordered[0],
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _sam_instances_to_thermal_modules(
    raw_instances: list[SamInstance | dict[str, Any]],
    rgb_image: np.ndarray,
    thermal_shape: tuple[int, int],
    H: np.ndarray,
    registration: Any,
    config: dict[str, Any],
) -> tuple[list[Module], list[str]]:
    sam_cfg = config["segment"]["sam"]
    geometry_cfg = config["segment"]["module_geometry"]
    rgb_shape = np.asarray(rgb_image).shape[:2]
    min_area = float(sam_cfg["min_mask_area_frac"]) * (rgb_shape[0] * rgb_shape[1])
    max_area = float(sam_cfg["max_mask_area_frac"]) * (rgb_shape[0] * rgb_shape[1])
    score_threshold = float(sam_cfg["confidence_threshold"])
    inset_margin_px = float(geometry_cfg.get("face_inset_px", 0.0))

    modules: list[Module] = []
    notes: list[str] = []
    for idx, raw in enumerate(raw_instances):
        instance = _coerce_sam_instance(raw)
        if instance is None:
            notes.append(f"sam_rgb instance {idx} rejected: missing mask")
            continue
        mask = _resize_mask_to_shape(instance.mask, rgb_shape)
        area = int(mask.sum())
        if instance.score is not None and float(instance.score) < score_threshold:
            notes.append(f"sam_rgb instance {idx} rejected: confidence below threshold")
            continue
        if not (min_area <= area <= max_area):
            notes.append(f"sam_rgb instance {idx} rejected: area outside configured range")
            continue

        geometry = _rgb_instance_geometry(mask, config)
        if geometry is None:
            notes.append(f"sam_rgb instance {idx} rejected: no acceptable quad geometry")
            continue
        poly_mask_rgb, polygon_rgb, face_mask_rgb, face_polygon_rgb = geometry
        if inset_margin_px <= 0:
            face_mask_rgb = poly_mask_rgb
            face_polygon_rgb = polygon_rgb

        module_mask_thermal = warp_rgb_to_thermal(poly_mask_rgb, registration)
        face_mask_thermal = warp_rgb_to_thermal(face_mask_rgb, registration)
        if module_mask_thermal.shape != thermal_shape or face_mask_thermal.shape != thermal_shape:
            notes.append(f"sam_rgb instance {idx} rejected: warped mask shape mismatch")
            continue
        face_mask_thermal &= module_mask_thermal
        if not face_mask_thermal.any():
            notes.append(f"sam_rgb instance {idx} rejected: empty thermal interior after warp")
            continue

        polygon_thermal = _warp_polygon_points(polygon_rgb, H)
        face_polygon_thermal = _warp_polygon_points(face_polygon_rgb, H)
        modules.append(
            Module.from_mask(
                module_id=f"m{len(modules):03d}",
                mask=module_mask_thermal,
                polygon=polygon_thermal,
                face_mask=face_mask_thermal,
                face_polygon=face_polygon_thermal,
            )
        )
    return modules, notes


def _coerce_sam_instance(raw: SamInstance | dict[str, Any]) -> SamInstance | None:
    if isinstance(raw, SamInstance):
        return raw
    mask = raw.get("mask") if isinstance(raw, dict) else None
    if mask is None:
        return None
    score = raw.get("score", raw.get("confidence")) if isinstance(raw, dict) else None
    return SamInstance(mask=np.asarray(mask, dtype=bool), score=None if score is None else float(score))


def _resize_mask_to_shape(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.shape == shape:
        return mask_bool
    resized = cv2.resize(
        mask_bool.astype(np.uint8),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized.astype(bool)


def _rgb_instance_geometry(
    mask: np.ndarray,
    config: dict[str, Any],
) -> (
    tuple[np.ndarray, tuple[tuple[int, int], ...], np.ndarray, tuple[tuple[int, int], ...]]
    | None
):
    geometry_cfg = config["segment"]["module_geometry"]
    components = extract_module_components(mask, config, apply_filters=False)
    if not components:
        return None
    component = max(components, key=lambda c: c.area_px)
    if geometry_cfg.get("skip_border_clipped", True) and _touches_image_border(
        component.bbox,
        mask.shape,
    ):
        return None

    fits = fit_component_quads(
        component.mask,
        approx_epsilon_frac=float(geometry_cfg["approx_epsilon_frac"]),
    )
    best = best_quad_fit(fits)
    if best is None or best.iou is None or best.iou < float(geometry_cfg["accept_iou"]):
        return None

    polygon_arr = np.array(best.polygon, dtype=np.float32)
    poly_mask = rasterize_polygon(mask.shape, polygon_arr)
    face_polygon_arr = inset_polygon(
        polygon_arr,
        float(geometry_cfg.get("face_inset_px", 0.0)),
    )
    if face_polygon_arr is None:
        return None
    face_mask = rasterize_polygon(mask.shape, face_polygon_arr)
    face_mask &= poly_mask
    if not face_mask.any():
        return None
    polygon = tuple((int(x), int(y)) for x, y in np.round(polygon_arr).astype(int))
    face_polygon = tuple((int(x), int(y)) for x, y in np.round(face_polygon_arr).astype(int))
    return poly_mask, polygon, face_mask, face_polygon


def _warp_polygon_points(
    polygon: tuple[tuple[int, int], ...],
    H: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    if not polygon:
        return tuple()
    points = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(points, H).reshape(-1, 2)
    return tuple((int(x), int(y)) for x, y in np.round(warped).astype(int))


def segment_frame(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    tracer: SegmentTraceFn | None = None,
    *,
    rgb_image: np.ndarray | None = None,
    registration: Any | None = None,
) -> SegmentationResult:
    """Run configured classical backends and return the resolved segment contract."""
    c = config["segment"]
    if c.get("backend") == "sam_rgb":
        return _segment_sam_rgb(
            pre,
            config,
            rgb_image=rgb_image,
            registration=registration,
            tracer=tracer,
        )

    notes: list[str] = []

    fused = np.zeros(pre.shape, dtype=bool)
    used: list[str] = []
    backend_names = _configured_classical_backends(c, notes)
    for name in backend_names:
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
    # Confidence is observational; the degraded trigger is accepted instance count.
    module_mask = np.zeros(pre.shape, dtype=bool)
    face_mask = np.zeros(pre.shape, dtype=bool)
    for m in modules:
        module_mask |= m.mask
        face_mask |= m.face_mask
    valid_px = max(int(pre.valid_mask.sum()), 1)
    confidence = float(module_mask.sum()) / valid_px

    if not modules:
        backend_name = "+".join(used) if used else str(c.get("backend", "none"))
        if bool(c.get("classical_fallback_allowed", False)):
            notes.append("zero accepted instances; explicit classical fallback allowed full-frame mode")
            result = _degraded_full_frame(pre, confidence=confidence, backend=backend_name, notes=notes)
        else:
            notes.append("zero accepted instances; frame skipped with no scoring candidates")
            result = SegmentationResult(
                frame_id=pre.frame_id,
                panel_mask=np.zeros(pre.shape, dtype=bool),
                modules=[],
                confidence=confidence,
                degraded=True,
                backend=backend_name,
                notes=notes,
            )
        _emit_trace(
            tracer,
            step_id="segment_frame",
            name="Fuse panel mask and resolve degraded mode",
            description="Fuse backend masks, extract accepted module regions, and return a loud degraded result when no instances are accepted.",
            rationale="Primary scoring must not silently run full-frame when panel segmentation finds no reliable panel area.",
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


def _configured_classical_backends(c: dict[str, Any], notes: list[str]) -> list[str]:
    """Return retained classical backends for either legacy or single-primary config."""
    if "backends" in c:
        return list(c["backends"])

    primary_backend = c.get("backend", "classical_thermal")
    if primary_backend == "classical_thermal":
        return ["intensity_band", "geometric"]

    notes.append(f"segment backend has no local instance producer in this slice: {primary_backend}")
    return []


def _degraded_full_frame(
    pre: PreprocessedFrame,
    *,
    confidence: float,
    backend: str,
    notes: list[str],
) -> SegmentationResult:
    full = pre.valid_mask.copy()
    ys, xs = np.where(full)
    if xs.size:
        bbox = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
    else:
        bbox = (0, 0, pre.shape[1], pre.shape[0])
    return SegmentationResult(
        frame_id=pre.frame_id,
        panel_mask=full,
        modules=[Module.from_mask("full_frame", full, polygon=bbox_polygon(bbox))],
        confidence=confidence,
        degraded=True,
        backend=backend,
        notes=notes,
    )


def _degraded_skip(
    pre: PreprocessedFrame,
    backend: str,
    confidence: float,
    notes: list[str],
) -> SegmentationResult:
    return SegmentationResult(
        frame_id=pre.frame_id,
        panel_mask=np.zeros(pre.shape, dtype=bool),
        modules=[],
        confidence=confidence,
        degraded=True,
        backend=backend,
        notes=notes,
    )


def _touches_image_border(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> bool:
    """True when the bbox reaches any image edge."""
    x, y, w, h = bbox
    height, width = shape
    return x <= 0 or y <= 0 or x + w >= width or y + h >= height


def _first_line(exc: Exception) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else exc.__class__.__name__
