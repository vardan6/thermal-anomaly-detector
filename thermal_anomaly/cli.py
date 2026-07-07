"""Command-line entry point: `thermal-anomaly run --input <dir> [--out <dir>]`.

Wires the batch run end-to-end through the stages built so far: load frames →
profile (advisory IQA, never gates) → preprocess (two-signal, cached) → segment
(classical + degraded fallback) → score (hot ensemble, panel-gated) →
characterize (extent / severity / RGB tag / maps_to) → write the results
manifest (`run.json`, design §5) → report (per-detection CSV + static HTML).
Severity buckets need every detection's score, so they are assigned in a
run-level pass after the loop. Debug signal/overlay PNGs are written for a
small deterministic sample across the run; the report links to them.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import json
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import __version__, metrics as _metrics, registry
from .anomalib_export import export_folder_dataset
from .anomalib_integration import AnomalibError, run_anomalib_pipeline
from .characterize import (
    Detection,
    characterize_frame,
    severity_bucket,
    severity_cut_points,
)
from . import report
from .config import ConfigError, load_config
from .geometry import QuadFit, best_quad_fit, fit_component_quads, warp_quad
from .loader import ThermalFrame, ThermalSource
from .temporal import link_detections
from .inject import SweepFrame, sensitivity_sweep
from .preprocess import FrameDecodeError, PreprocessedFrame, preprocess_frame
from .profiler import profile_frame
from .register import (
    RegistrationResult,
    estimate_homography,
    registration_gate_artifact,
    registration_overlay,
)
from .score import ScoredFrame, score_frame
from .trace_explain import get_explainer, sam_rgb_masks_artifact
from .segment import SegmentationResult, extract_module_components, segment_frame

MANIFEST_SCHEMA_VERSION = 5
PIPELINE_DEMO_SCHEMA_VERSION = 1

# Variant id for the lone default-ensemble run; also the subdir name when other
# variants accompany it under `--methods`.
DEFAULT_VARIANT_ID = "default"
BAKEOFF_LABEL = "core"
BAKEOFF_METHODS = ("zscore", "white_tophat", "otsu", "cell_grid", "patchcore")
BAKEOFF_INJECT_PRESETS = (
    ("default", "default-ensemble.json"),
    ("zscore", "zscore-only.json"),
    ("white_tophat", "white-tophat-only.json"),
    ("otsu", "otsu-only.json"),
    ("cell_grid", "cell-grid-only.json"),
    ("patchcore", "patchcore-only.json"),
)


@dataclass
class Variant:
    """One scorer variant of a run (design §2): preprocess + segment are shared
    across variants; only `fuse_channels` (hence scoring) differs. `out_dir` is the
    run output root for a single default run, or `<out>/<variant_id>/` when several
    variants fan out. Per-frame results accumulate on the instance as the shared
    upstream pass walks frames once."""

    variant_id: str
    fuse_channels: list[str]
    out_dir: Path
    records: list[dict[str, Any]] = field(default_factory=list)
    all_detections: list[Detection] = field(default_factory=list)

    def config(self, base: dict[str, Any]) -> dict[str, Any]:
        """`base` config with this variant's fusion substituted (shallow, so the
        shared upstream config object is never mutated)."""
        return {**base, "score": {**base["score"], "fuse_channels": list(self.fuse_channels)}}


@dataclass(frozen=True)
class VariantFrameResult:
    """One frame's result for one scorer variant, returned from a worker."""

    variant_id: str
    record: dict[str, Any]
    detections: list[Detection]


@dataclass(frozen=True)
class FrameTaskResult:
    """All per-frame outputs needed to merge the run deterministically."""

    index: int
    frame_id: str
    warnings: list[dict[str, Any]]
    skipped: int
    degraded: int
    quality_flagged: int
    stage_times: dict[str, float]
    variant_results: list[VariantFrameResult]


@dataclass(frozen=True)
class SegmentRegistrationInputs:
    """Optional RGB/H inputs used only by the SAM-on-RGB segment backend."""

    rgb_bgr: np.ndarray | None = None
    result: RegistrationResult | None = None
    gate: dict[str, Any] | None = None
    warning: dict[str, Any] | None = None


@dataclass
class DemoTraceCollector:
    """Collect serialisable pipeline-demo trace entries plus saved artifacts."""

    out_dir: Path
    entries: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, event: dict[str, Any]) -> None:
        stage = str(event["stage"])
        step_id = str(event["step_id"])
        record = {
            "stage": stage,
            "step_id": step_id,
            "name": str(event.get("name", step_id)),
            "description": str(event.get("description", "")),
            "rationale": str(event.get("rationale", "")),
            "values": dict(event.get("values") or {}),
            "artifacts": {},
        }
        # Merge the per-step explainer (index + deep-dive/code-path/params) so the
        # trace entry is self-contained and the demo template can render it
        # generically. Steps with no registered explainer render their base fields.
        explainer = get_explainer(step_id)
        if explainer is not None:
            record.update(explainer.entry_fields())
        for name, image in (event.get("artifacts") or {}).items():
            rel_path = self._write_artifact(stage, step_id, str(name), image)
            record["artifacts"][str(name)] = rel_path
        self.entries.append(record)

    def _write_artifact(self, stage: str, step_id: str, name: str, image: np.ndarray) -> str:
        path = self.out_dir / "trace_assets" / stage / f"{step_id}_{name}.png"
        _write_png(path, self._viz_image(image))
        return path.relative_to(self.out_dir).as_posix()

    def attach_artifacts(self, stage: str, step_id: str, artifacts: dict[str, str]) -> None:
        """Attach already-written artifacts to the most recent matching trace entry."""
        for entry in reversed(self.entries):
            if entry["stage"] == stage and entry["step_id"] == step_id:
                entry["artifacts"].update(artifacts)
                return

    def _viz_image(self, image: np.ndarray) -> np.ndarray:
        array = np.asarray(image)
        if array.ndim == 2 and array.dtype == np.bool_:
            return array.astype(np.uint8) * 255
        if array.ndim == 2:
            return _to_u8(array.astype(np.float32), np.ones(array.shape, dtype=bool))
        if array.ndim == 3:
            if array.dtype == np.uint8:
                return array
            return np.clip(array, 0, 255).astype(np.uint8)
        return np.zeros((8, 8), dtype=np.uint8)


def _resolve_variants(args: argparse.Namespace, config: dict[str, Any], out_dir: Path) -> list[Variant]:
    """Build the variant list. No `--methods` → a single default-ensemble run at
    the output root (unchanged behavior). With `--methods a,b` → one single-channel
    variant per method plus the default ensemble, each under `<out>/<variant_id>/`."""
    default_channels = list(config["score"]["fuse_channels"])
    if not args.methods:
        return [Variant(DEFAULT_VARIANT_ID, default_channels, out_dir)]

    valid = set(registry.method_choices("score"))
    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in requested if m not in valid]
    if unknown:
        raise ConfigError(
            f"unknown scorer method(s): {', '.join(unknown)}; choose from {', '.join(sorted(valid))}"
        )
    variants = [Variant(m, [m], out_dir / m) for m in dict.fromkeys(requested)]
    variants.append(Variant(DEFAULT_VARIANT_ID, default_channels, out_dir / DEFAULT_VARIANT_ID))
    return variants


def _new_run_id(now: datetime) -> str:
    """Stable, sortable run id: `run_<UTC timestamp>_<short hex>`."""
    return f"run_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


def _config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of the canonicalised effective config (sort_keys for stability)."""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _safe_name(frame_id: str) -> str:
    """Filesystem-safe stem from a stable frame id (which may contain `/`)."""
    return frame_id.replace("/", "__")


def _to_u8(signal: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rescale a float signal to uint8 over its valid-pixel range for viz."""
    sample = signal[valid] if valid.any() else signal.ravel()
    lo, hi = float(sample.min()), float(sample.max())
    span = hi - lo if hi > lo else 1.0
    return (np.clip((signal - lo) / span, 0.0, 1.0) * 255.0).astype(np.uint8)


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if ok:
        path.write_bytes(buf.tobytes())


def _sam_rgb_active(config: dict[str, Any]) -> bool:
    return config.get("segment", {}).get("backend") == "sam_rgb"


def _decode_paired_rgb(frame: ThermalFrame) -> tuple[np.ndarray | None, str | None]:
    if not frame.has_rgb or frame.rgb_path is None:
        return None, "no paired RGB frame"
    rgb_bgr = cv2.imdecode(np.frombuffer(frame.rgb_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        return None, f"could not decode RGB: {frame.rgb_path}"
    return rgb_bgr, None


def _registration_inputs_for_frame(
    frame: ThermalFrame,
    pre: PreprocessedFrame,
    config: dict[str, Any],
) -> SegmentRegistrationInputs:
    rgb_bgr, reason = _decode_paired_rgb(frame)
    if rgb_bgr is None:
        return SegmentRegistrationInputs(
            warning={"frame_id": frame.frame_id, "stage": "register", "message": reason}
        )

    thermal_u8 = _to_u8(pre.clahe, pre.valid_mask)
    result = estimate_homography(rgb_bgr, thermal_u8, config["register"])
    gate = registration_gate_artifact(
        frame.frame_id,
        result,
        inset_margin_px=_register_gate_inset_margin_px(config),
    )
    return SegmentRegistrationInputs(rgb_bgr=rgb_bgr, result=result, gate=gate)


def _segment_frame_with_optional_registration(
    pre: PreprocessedFrame,
    config: dict[str, Any],
    *,
    tracer=None,
    registration_inputs: SegmentRegistrationInputs | None = None,
) -> SegmentationResult:
    """Call segment_frame while tolerating old and new SAM registration seams."""
    kwargs: dict[str, Any] = {}
    if tracer is not None:
        kwargs["tracer"] = tracer

    if (
        _sam_rgb_active(config)
        and registration_inputs
        and registration_inputs.rgb_bgr is not None
        and registration_inputs.result is not None
    ):
        sig = inspect.signature(segment_frame)
        params = sig.parameters
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        def maybe_add(candidates: tuple[str, ...], value: Any) -> None:
            if has_kwargs:
                kwargs[candidates[0]] = value
                return
            for name in candidates:
                if name in params:
                    kwargs[name] = value
                    return

        maybe_add(("rgb_bgr", "paired_rgb", "rgb_image"), registration_inputs.rgb_bgr)
        maybe_add(("registration", "registration_result", "register_result"), registration_inputs.result)

    return segment_frame(pre, config, **kwargs)


def _write_register_gate_artifact(
    out_dir: Path,
    frame_id: str,
    gate: dict[str, Any],
) -> str:
    path = out_dir / "register" / f"{_safe_name(frame_id)}_gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return path.relative_to(out_dir).as_posix()


def _sam_q1_artifact_from_summary(
    frame_id: str,
    q1: dict[str, Any],
    *,
    overlay_png: str | None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    distribution = q1.get("area_fraction_distribution") or {}
    values = [float(value) for value in distribution.get("values") or []]
    quad = q1.get("quad_plausibility") or {}
    plausible = [bool(value) for value in quad.get("per_mask") or []]
    if len(plausible) != len(values):
        plausible = [True] * len(values)
    return sam_rgb_masks_artifact(
        frame_id=frame_id,
        backend=q1.get("backend"),
        prompt=q1.get("prompt"),
        notes=notes,
        mask_area_fractions=values,
        quad_plausible=plausible,
        overlay_png=overlay_png,
    )


def _write_sam_q1_artifact(
    out_dir: Path,
    frame_id: str,
    seg: SegmentationResult,
    *,
    overlay_png: str | None,
) -> tuple[str, dict[str, Any]] | None:
    q1 = (seg.summary().get("sam_rgb_q1") if seg is not None else None)
    if not isinstance(q1, dict):
        return None
    artifact = _sam_q1_artifact_from_summary(
        frame_id,
        q1,
        overlay_png=overlay_png,
        notes=seg.notes,
    )
    path = out_dir / "segment" / f"{_safe_name(frame_id)}_sam_rgb_masks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path.relative_to(out_dir).as_posix(), artifact


def _register_gate_inset_margin_px(config: dict[str, Any]) -> float | None:
    geometry_cfg = config.get("segment", {}).get("module_geometry", {})
    value = geometry_cfg.get("face_inset_px")
    return float(value) if value is not None else None


def _write_debug_artifacts(
    out_dir: Path,
    pre: PreprocessedFrame,
    seg: SegmentationResult,
    detections: list[Detection],
) -> dict[str, str]:
    """Write faithful + CLAHE signals, a segmentation overlay, and a detection
    overlay (module boxes + red candidate boxes); return their paths relative to
    the output dir (for the manifest / future report)."""
    stem = _safe_name(pre.frame_id)
    faithful_path = out_dir / "preprocess" / f"{stem}_faithful.png"
    clahe_path = out_dir / "preprocess" / f"{stem}_clahe.png"
    overlay_path = out_dir / "segment" / f"{stem}_modules.png"
    detect_path = out_dir / "score" / f"{stem}_detections.png"

    _write_png(faithful_path, _to_u8(pre.faithful, pre.valid_mask))
    _write_png(clahe_path, _to_u8(pre.clahe, pre.valid_mask))

    base = cv2.cvtColor(_to_u8(pre.clahe, pre.valid_mask), cv2.COLOR_GRAY2BGR)
    module_color = (0, 200, 255) if seg.degraded else (0, 255, 0)

    overlay = base.copy()
    for module in seg.modules:
        points = np.array(module.polygon, dtype=np.int32)
        if len(points) >= 3:
            cv2.polylines(overlay, [points.reshape((-1, 1, 2))], True, module_color, 1)
        else:
            x, y, w, h = module.bbox
            cv2.rectangle(overlay, (x, y), (x + w, y + h), module_color, 1)
    _write_png(overlay_path, overlay)

    detect = overlay.copy()
    for det in detections:  # red = hot candidates, on the panel-gated context
        x, y, w, h = det.bbox_px
        cv2.rectangle(detect, (x, y), (x + w, y + h), (0, 0, 255), 1)
    _write_png(detect_path, detect)

    return {
        "faithful_png": faithful_path.relative_to(out_dir).as_posix(),
        "clahe_png": clahe_path.relative_to(out_dir).as_posix(),
        "segment_overlay_png": overlay_path.relative_to(out_dir).as_posix(),
        "detection_overlay_png": detect_path.relative_to(out_dir).as_posix(),
    }


def _emit_register_trace(
    collector: DemoTraceCollector,
    frame: ThermalFrame,
    pre: PreprocessedFrame,
    config: dict[str, Any],
) -> SegmentRegistrationInputs:
    """Emit the register step: estimate RGB↔thermal H and overlay warped-RGB edges
    on thermal edges (Q2 gate visual, ADR-0009). No paired RGB → a loud skip note,
    since RGB is the primary segmentation source once SAM-on-RGB lands."""
    base = {"stage": "register", "step_id": "register_homography", "name": "Register RGB↔thermal"}
    description = "Estimate the homography H mapping RGB pixels into thermal space (ADR-0009 register stage)."
    rationale = "SAM segments on RGB; H is the bridge that warps the RGB panel mask into thermal for scoring."
    if not frame.has_rgb:
        collector.emit({**base, "description": description, "rationale": rationale,
                        "values": {"skipped": True, "reason": "no paired RGB frame"}})
        return SegmentRegistrationInputs(
            warning={"frame_id": frame.frame_id, "stage": "register", "message": "no paired RGB frame"}
        )

    rgb_bgr, reason = _decode_paired_rgb(frame)
    if rgb_bgr is None:
        collector.emit({**base, "description": description, "rationale": rationale,
                        "values": {"skipped": True, "reason": reason}})
        return SegmentRegistrationInputs(
            warning={"frame_id": frame.frame_id, "stage": "register", "message": reason}
        )

    thermal_u8 = _to_u8(pre.clahe, pre.valid_mask)
    reg_cfg = config["register"]
    result = estimate_homography(rgb_bgr, thermal_u8, reg_cfg)
    overlay = registration_overlay(rgb_bgr, thermal_u8, result, reg_cfg)
    gate_artifact = registration_gate_artifact(
        frame.frame_id,
        result,
        inset_margin_px=_register_gate_inset_margin_px(config),
    )
    gate_path = collector.out_dir / "trace_assets" / "register" / "register_homography_gate.json"
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(json.dumps(gate_artifact, indent=2) + "\n", encoding="utf-8")
    collector.emit({**base, "description": description, "rationale": rationale,
                    "values": gate_artifact, "artifacts": {"register_overlay_png": overlay}})
    collector.attach_artifacts(
        "register",
        "register_homography",
        {"register_gate_json": gate_path.relative_to(collector.out_dir).as_posix()},
    )
    return SegmentRegistrationInputs(rgb_bgr=rgb_bgr, result=result, gate=gate_artifact)


def _sample_frame_indices(total: int, sample_count: int) -> set[int]:
    """Select a deterministic, evenly spaced sample across the full run."""
    if total <= 0 or sample_count <= 0:
        return set()
    if sample_count >= total:
        return set(range(total))
    if sample_count == 1:
        return {0}
    last = total - 1
    steps = sample_count - 1
    return {(last * i) // steps for i in range(sample_count)}


def _variant_specs(variants: list[Variant]) -> list[tuple[str, list[str], Path]]:
    """Minimal variant payload that stays easy to pickle for worker processes."""
    return [(v.variant_id, list(v.fuse_channels), v.out_dir) for v in variants]


def _variant_config(base: dict[str, Any], fuse_channels: list[str]) -> dict[str, Any]:
    """`base` config with one variant's fused channels substituted."""
    return {**base, "score": {**base["score"], "fuse_channels": list(fuse_channels)}}


def _frame_at_root(input_path: Path, root: Path, config: dict[str, Any]) -> ThermalFrame | None:
    """The discovered frame for ``input_path`` under ``root``, or None if absent.

    Pairs only this frame (`pair_one`) rather than the whole tree, so an unrelated
    frame's ambiguity under a broad climbed root never aborts single-frame resolution.
    """
    input_path = input_path.resolve()
    thermal_exts = {e.lower() for e in config["loader"]["thermal_extensions"]}
    if root.resolve() not in input_path.parents:
        return None
    if input_path.suffix.lower() not in thermal_exts:
        return None
    return ThermalSource(root, config["loader"]).pair_one(input_path)


def _single_frame_from_input(path: Path, config: dict[str, Any]) -> tuple[ThermalFrame, Path]:
    """Resolve one CLI input file through the same loader discovery/pairing logic.

    Registration (ADR-0009) needs the paired RGB, but the corpus keeps RGB in a
    sibling dir (`<track>/thermal/<file>`, `<track>/rgb/<file>`), so a parent-only
    scope never pairs it. Climb (bounded) to the nearest ancestor at which *this
    frame* actually gains an RGB pair; if none does, keep the parent-scoped result
    so the frame id stays anchored to the input's own dir. Full corpus pairing is
    hardened separately (roadmap)."""
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"input image not found: {input_path}")

    parent = input_path.parent
    base_frame = _frame_at_root(input_path, parent, config)
    if base_frame is None:
        raise ConfigError(f"input image is not a supported thermal frame: {input_path}")
    if base_frame.has_rgb:
        return base_frame, parent

    root = parent
    for _ in range(2):  # climb at most 2 levels (thermal/ -> track/)
        if root.parent == root:
            break
        root = root.parent
        frame = _frame_at_root(input_path, root, config)
        if frame is not None and frame.has_rgb:
            return frame, root
    return base_frame, parent


def _process_one_frame(
    index: int,
    frame: ThermalFrame,
    root: Path,
    config: dict[str, Any],
    variant_specs: list[tuple[str, list[str], Path]],
    cache_dir: Path,
    sample_indices: set[int],
    with_quad_prototype: bool,
) -> FrameTaskResult:
    """Worker-safe per-frame unit: no shared mutation, only a return payload."""
    warnings: list[dict[str, Any]] = []
    stage_times: dict[str, float] = {"preprocess": 0.0, "segment": 0.0, "score": 0.0}
    base = frame.to_record(root)

    prof = profile_frame(frame, config)
    base["profile"] = prof.summary()
    warnings.extend(prof.warnings)
    quality_flagged = int(prof.worst_grade == "poor")

    t0 = time.perf_counter()
    try:
        pre = preprocess_frame(frame, config, cache_dir)
    except FrameDecodeError as exc:
        stage_times["preprocess"] = time.perf_counter() - t0
        warning = {"frame_id": frame.frame_id, "stage": "preprocess", "message": str(exc)}
        warnings.append(warning)
        base["status"] = "skipped"
        base["warning"] = warning["message"]
        return FrameTaskResult(
            index=index,
            frame_id=frame.frame_id,
            warnings=warnings,
            skipped=1,
            degraded=0,
            quality_flagged=quality_flagged,
            stage_times=stage_times,
            variant_results=[
                VariantFrameResult(variant_id, dict(base), [])
                for variant_id, _, _ in variant_specs
            ],
        )
    stage_times["preprocess"] = time.perf_counter() - t0

    registration_inputs = SegmentRegistrationInputs()
    if _sam_rgb_active(config):
        registration_inputs = _registration_inputs_for_frame(frame, pre, config)
        if registration_inputs.warning is not None:
            warnings.append(registration_inputs.warning)

    t0 = time.perf_counter()
    seg = _segment_frame_with_optional_registration(
        pre,
        config,
        registration_inputs=registration_inputs,
    )
    stage_times["segment"] = time.perf_counter() - t0

    base["status"] = "ok"
    base["preprocess"] = pre.summary()
    base["segment"] = seg.summary()
    if _sam_rgb_active(config):
        if registration_inputs.result is not None:
            base["register"] = registration_inputs.result.summary()
        elif registration_inputs.warning is not None:
            base["register"] = {"skipped": True, "reason": registration_inputs.warning["message"]}
        if registration_inputs.gate is not None:
            base["register_gate"] = registration_inputs.gate

    t0 = time.perf_counter()
    variant_results: list[VariantFrameResult] = []
    for variant_id, fuse_channels, out_dir in variant_specs:
        vcfg = _variant_config(config, fuse_channels)
        scored = score_frame(pre, seg, vcfg)
        detections = characterize_frame(scored, seg, frame, pre.shape, vcfg)
        record = dict(base)
        record["score"] = scored.summary()
        record["_detections"] = detections
        if _sam_rgb_active(config) and registration_inputs.gate is not None:
            record.setdefault("artifacts", {})
            record["artifacts"]["register_gate_json"] = _write_register_gate_artifact(
                out_dir,
                frame.frame_id,
                registration_inputs.gate,
            )
        segment_overlay_png: str | None = None
        if index in sample_indices:
            debug_artifacts = _write_debug_artifacts(out_dir, pre, seg, detections)
            record.setdefault("artifacts", {}).update(debug_artifacts)
            segment_overlay_png = debug_artifacts["segment_overlay_png"]
            if with_quad_prototype:
                quad_summary = _run_quad_prototype_artifacts(
                    pre,
                    seg,
                    vcfg,
                    out_dir,
                    input_image=str(frame.thermal_path),
                    artifact_stem=_safe_name(frame.frame_id),
                    debug_artifacts=debug_artifacts,
                )
                quad_summary_path = out_dir / "geometry" / f"{_safe_name(frame.frame_id)}_quad-prototype.json"
                quad_summary_path.write_text(json.dumps(quad_summary, indent=2) + "\n", encoding="utf-8")
                record["quad_prototype"] = {
                    "component_count": quad_summary["component_count"],
                    "accepted_count": quad_summary["accepted_count"],
                    "rectified_component_count": len(quad_summary["rectified_components"]),
                    "summary_json": quad_summary_path.relative_to(out_dir).as_posix(),
                }
        if _sam_rgb_active(config):
            q1_written = _write_sam_q1_artifact(
                out_dir,
                frame.frame_id,
                seg,
                overlay_png=segment_overlay_png,
            )
            if q1_written is not None:
                q1_json, q1_artifact = q1_written
                artifacts = record.setdefault("artifacts", {})
                artifacts["sam_rgb_masks"] = q1_artifact
                artifacts["sam_rgb_masks_json"] = q1_json
                if segment_overlay_png is not None:
                    artifacts["sam_rgb_masks_overlay_png"] = segment_overlay_png
        variant_results.append(VariantFrameResult(variant_id, record, detections))
    stage_times["score"] = time.perf_counter() - t0

    return FrameTaskResult(
        index=index,
        frame_id=frame.frame_id,
        warnings=warnings,
        skipped=0,
        degraded=int(seg.degraded),
        quality_flagged=quality_flagged,
        stage_times=stage_times,
        variant_results=variant_results,
    )


def _process_frames(
    frames: list[ThermalFrame],
    root: Path,
    config: dict[str, Any],
    variants: list[Variant],
    cache_dir: Path,
    sample_count: int,
    with_quad_prototype: bool = False,
) -> tuple[dict[str, int], list[dict[str, Any]], dict[str, float], int]:
    """Preprocess → segment once per frame (shared upstream, design §2), then
    score → characterize once per variant (only scoring fans out). Advisory-and-
    continuing: a bad frame is logged-and-skipped for every variant, never the
    batch (ADR-0002). Per-frame records and detections accumulate on each
    ``Variant``; this returns the variant-independent extras (counts, warnings,
    stage wall-times). Each ``ok`` record carries its `Detection` objects under
    ``_detections`` until the run-level severity pass serialises them."""
    warnings: list[dict[str, Any]] = []
    skipped = degraded = quality_flagged = 0
    stage_times: dict[str, float] = {"preprocess": 0.0, "segment": 0.0, "score": 0.0}
    total = len(frames)
    variant_by_id = {v.variant_id: v for v in variants}
    variant_specs = _variant_specs(variants)
    process_count = int(config["runtime"]["process_count"])
    sample_indices = _sample_frame_indices(total, sample_count)
    workers_used = 1
    if process_count <= 1 or total <= 1:
        results = []
        for index, frame in enumerate(frames):
            print(f"  [{index + 1}/{total}] {frame.frame_id}", file=sys.stderr, flush=True)
            results.append(
                _process_one_frame(
                    index, frame, root, config, variant_specs, cache_dir, sample_indices, with_quad_prototype
                )
            )
    else:
        workers_used = min(process_count, total)
        print(f"Using {workers_used} worker process(es)", file=sys.stderr, flush=True)
        futures = {}
        with ProcessPoolExecutor(max_workers=workers_used) as pool:
            for index, frame in enumerate(frames):
                future = pool.submit(
                    _process_one_frame,
                    index,
                    frame,
                    root,
                    config,
                    variant_specs,
                    cache_dir,
                    sample_indices,
                    with_quad_prototype,
                )
                futures[future] = frame.frame_id

            results = []
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                print(f"  [{completed}/{total}] {result.frame_id}", file=sys.stderr, flush=True)
                results.append(result)
        results.sort(key=lambda r: r.index)

    for result in results:
        warnings.extend(result.warnings)
        skipped += result.skipped
        degraded += result.degraded
        quality_flagged += result.quality_flagged
        for stage, elapsed in result.stage_times.items():
            stage_times[stage] += elapsed
        for variant_result in result.variant_results:
            variant = variant_by_id[variant_result.variant_id]
            variant.records.append(variant_result.record)
            variant.all_detections.extend(variant_result.detections)

    extra = {"skipped": skipped, "degraded": degraded, "quality_flagged": quality_flagged}
    return extra, warnings, stage_times, workers_used


def _print_timing_summary(
    n_processed: int,
    t_total: float,
    t_pipeline: float,
    t_report: float,
    stage_times: dict[str, float],
    variant_count: int,
    workers_used: int,
) -> None:
    """Console timing summary that stays honest about wall time vs worker sums."""
    per_frame = t_pipeline / n_processed if n_processed else 0.0
    if workers_used > 1:
        print(f"  time: {t_total:.1f}s total wall  |  {per_frame:.2f}s/frame wall avg ({n_processed} frames processed)")
        print(f"  frame pipeline: {t_pipeline:.1f}s wall  |  report: {t_report:.1f}s wall")
        print(f"  stages (aggregate worker-seconds): preprocess {stage_times['preprocess']:.1f}s  "
              f"segment {stage_times['segment']:.1f}s  "
              f"score+char {stage_times['score']:.1f}s  "
              f"({variant_count} variant(s), {workers_used} workers)")
        return

    print(f"  time: {t_total:.1f}s total  |  {per_frame:.2f}s/frame avg ({n_processed} frames processed)")
    print(f"  stages: preprocess {stage_times['preprocess']:.1f}s  "
          f"segment {stage_times['segment']:.1f}s  "
          f"score+char {stage_times['score']:.1f}s  "
          f"report {t_report:.1f}s  ({variant_count} variant(s))")


def _emit_characterize_trace(collector, detections, scored, frame, cuts) -> None:
    """Emit one demo-trace step per characterize sub-step (docs/pipeline-steps.md 5.x).

    Characterize is per-detection and the batch stage is pure, so the demo expands
    its sub-steps here from the already-computed detections (mirroring the direct
    profile_frame emit). Values are aggregated across this frame's detections."""
    extent_counts = dict(Counter(d.extent for d in detections))
    rgb_counts = dict(Counter(d.rgb_tag for d in detections))
    bucket_counts = dict(Counter(severity_bucket(d.severity_score, cuts) for d in detections))
    sev = [d.severity_score for d in detections]

    def emit(step_id: str, name: str, description: str, rationale: str, values: dict[str, Any]) -> None:
        collector.emit(
            {
                "stage": "characterize",
                "step_id": step_id,
                "name": name,
                "description": description,
                "rationale": rationale,
                "values": values,
                "artifacts": {},
            }
        )

    emit(
        "characterize_polarity",
        "Assign hot polarity",
        "Tag every characterized detection with the single hot polarity channel.",
        "Detection is hot/one-sided (ADR-0003); there is no cold channel, so polarity is a constant.",
        {"polarity": "hot", "detection_count": len(detections)},
    )
    emit(
        "characterize_extent",
        "Bucket extent geometry",
        "Derive each detection's extent bucket from its geometry (fractional area + aspect, no literals).",
        "Extent is described, not hard-classified; degraded frames fall back to absolute frame-area buckets.",
        {
            "extent_buckets": extent_counts,
            "low_confidence_count": sum(1 for d in detections if d.low_confidence_taxonomy),
            "degraded": scored.degraded,
        },
    )
    emit(
        "characterize_severity",
        "Score continuous severity",
        "Compute the continuous severity intensity^a × extent^b for each detection (intensity-dominant).",
        "Severity is continuous and intensity-led (ADR-0001); the raw score is always recorded.",
        {
            "severity_min": round(min(sev), 4) if sev else 0.0,
            "severity_max": round(max(sev), 4) if sev else 0.0,
            "severity_mean": round(sum(sev) / len(sev), 4) if sev else 0.0,
        },
    )
    emit(
        "characterize_severity_buckets",
        "Cut severity into low/med/high",
        "Bucket the continuous scores using corpus-percentile cut-points.",
        "Buckets are a run-level pass (they need every detection's score); the demo uses this frame as the corpus.",
        {"cut_points": [round(cuts[0], 4), round(cuts[1], 4)], "buckets": bucket_counts},
    )
    emit(
        "characterize_rgb_tag",
        "Cross-check RGB visibility",
        "Tag thermal_only vs visible_in_both by checking local structure in the paired RGB bbox.",
        "A thermal-only electrical fault is unremarkable in visible; a cosmetic feature shows in both (evaluation pillar 4).",
        {"rgb_paired": frame.has_rgb, "rgb_tags": rgb_counts},
    )
    emit(
        "characterize_maps_to",
        "Map to IEC/RaptorMaps class",
        "Map each extent bucket to an industry class via a config lookup, flagged heuristic.",
        "Provides a standard label without asserting a verified classification (maps_to_heuristic=true).",
        {"maps_to": sorted({d.maps_to for d in detections})},
    )


def _attach_sam_q1_mask_overlay_alias(collector: DemoTraceCollector) -> None:
    """Expose a stable Q1 overlay artifact name when the SAM tracer supplies it."""
    for entry in reversed(collector.entries):
        if entry["stage"] != "segment":
            continue
        artifacts = entry.get("artifacts") or {}
        rel_path = artifacts.get("sam_q1_mask_overlay") or artifacts.get("q1_mask_overlay")
        if rel_path:
            artifacts.setdefault("sam_q1_mask_overlay_png", rel_path)
            return


def _run_quad_prototype_artifacts(
    pre: PreprocessedFrame,
    seg: SegmentationResult,
    config: dict[str, Any],
    out_dir: Path,
    *,
    input_image: str,
    artifact_stem: str | None = None,
    debug_artifacts: dict[str, str] | None = None,
    collector: DemoTraceCollector | None = None,
) -> dict[str, Any]:
    """Run the geometry prototype on an existing pre/seg result and write artifacts."""
    components = extract_module_components(seg.panel_mask, config, apply_filters=False)
    proto_cfg = config["segment"]["module_geometry"]
    stem = artifact_stem or _safe_name(pre.frame_id)
    if debug_artifacts is None:
        debug_artifacts = _write_debug_artifacts(out_dir, pre, seg, [])

    base = cv2.cvtColor(_to_u8(pre.clahe, pre.valid_mask), cv2.COLOR_GRAY2BGR)
    fit_overlays = {
        "min_area_rect_overlay_png": base.copy(),
        "approx_poly_dp_overlay_png": base.copy(),
        "best_overlay_png": base.copy(),
    }
    component_records: list[dict[str, Any]] = []
    rectified_records: list[dict[str, Any]] = []
    accepted_count = 0

    for index, component in enumerate(components):
        fits = fit_component_quads(
            component.mask,
            approx_epsilon_frac=float(proto_cfg["approx_epsilon_frac"]),
        )
        best = best_quad_fit(fits)
        touches_border = _touches_image_border(component.bbox, pre.shape)
        accepted = bool(best and best.iou is not None and best.iou >= float(proto_cfg["accept_iou"]))
        accepted_count += int(accepted)
        component_records.append(
            {
                "component_id": f"c{index:03d}",
                "bbox": list(component.bbox),
                "area_px": component.area_px,
                "touches_image_border": touches_border,
                "best_method": None if best is None else best.method,
                "best_iou": None if best is None or best.iou is None else round(best.iou, 4),
                "accepted": accepted,
                "fits": [fit.to_record() for fit in fits],
            }
        )
        _draw_component_outline(fit_overlays["best_overlay_png"], component.mask, index)
        for fit in fits:
            if fit.method == "min_area_rect":
                _draw_fit(fit_overlays["min_area_rect_overlay_png"], fit, index, accepted=False)
            elif fit.method == "approx_poly_dp":
                _draw_fit(fit_overlays["approx_poly_dp_overlay_png"], fit, index, accepted=False)
        if best is not None:
            _draw_fit(fit_overlays["best_overlay_png"], best, index, accepted=accepted)
        if accepted and best is not None:
            rectified_clahe, transform = warp_quad(pre.clahe, np.array(best.polygon, dtype=np.float32))
            rectified_mask, _ = warp_quad(
                component.mask.astype(np.uint8) * 255,
                np.array(best.polygon, dtype=np.float32),
                size=(rectified_clahe.shape[1], rectified_clahe.shape[0]),
                interpolation=cv2.INTER_NEAREST,
                border_value=0,
            )
            rectified_face = (rectified_mask > 0).astype(np.uint8)
            rectified_records.append(
                {
                    "component_id": f"c{index:03d}",
                    "best_method": best.method,
                    "rectified_size": [int(rectified_clahe.shape[1]), int(rectified_clahe.shape[0])],
                    "transform": np.round(transform, 6).tolist(),
                    "artifacts": {
                        "rectified_clahe_png": _write_named_png(
                            out_dir,
                            out_dir / "geometry" / "rectified" / f"{stem}_c{index:03d}_clahe.png",
                            _to_u8(rectified_clahe.astype(np.float32), np.ones(rectified_clahe.shape, dtype=bool)),
                        ),
                        "rectified_mask_png": _write_named_png(
                            out_dir,
                            out_dir / "geometry" / "rectified" / f"{stem}_c{index:03d}_mask.png",
                            rectified_face * 255,
                        ),
                    },
                }
            )

    artifact_paths = {
        "faithful_png": debug_artifacts["faithful_png"],
        "clahe_png": debug_artifacts["clahe_png"],
        "segment_overlay_png": debug_artifacts["segment_overlay_png"],
        "fused_panel_mask_png": _write_named_png(
            out_dir,
            out_dir / "segment" / f"{stem}_fused_panel_mask.png",
            seg.panel_mask.astype(np.uint8) * 255,
        ),
    }
    for key, image in fit_overlays.items():
        filename = f"{stem}_{key.removesuffix('_png')}.png"
        artifact_paths[key] = _write_named_png(out_dir, out_dir / "geometry" / filename, image)

    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_image": input_image,
        "frame_id": pre.frame_id,
        "degraded_segmentation": seg.degraded,
        "segment": seg.summary(),
        "prototype_config": proto_cfg,
        "component_count": len(component_records),
        "accepted_count": accepted_count,
        "components": component_records,
        "rectified_components": rectified_records,
        "artifacts": artifact_paths,
    }

    if collector is not None:
        collector.emit(
            {
                "stage": "geometry",
                "step_id": "geometry_extract_components",
                "name": "Extract geometry prototype components",
                "description": "Reuse the segmented panel-face mask and reopen raw connected components for quad review.",
                "rationale": "The prototype evaluates geometry quality on the fused segmentation result without changing production scoring.",
                "values": {
                    "component_count": len(component_records),
                    "degraded_segmentation": seg.degraded,
                    "skip_border_clipped_config": bool(proto_cfg.get("skip_border_clipped", True)),
                },
                "artifacts": {"fused_panel_mask": seg.panel_mask},
            }
        )
        collector.emit(
            {
                "stage": "geometry",
                "step_id": "geometry_fit_quads",
                "name": "Fit quads and score IoU",
                "description": "Fit classical quadrilateral candidates to each component and compare their mask agreement.",
                "rationale": "This is the ADR-0008 decision gate: good IoU on real oblique panels justifies the classical quad path; poor IoU is evidence to revisit the geometry approach.",
                "values": {
                    "approx_epsilon_frac": float(proto_cfg["approx_epsilon_frac"]),
                    "accept_iou": float(proto_cfg["accept_iou"]),
                    "accepted_count": accepted_count,
                    "best_methods": dict(Counter(r["best_method"] or "none" for r in component_records)),
                },
                "artifacts": {
                    "min_area_rect_overlay_png": cv2.imread(str(out_dir / artifact_paths["min_area_rect_overlay_png"])),
                    "approx_poly_dp_overlay_png": cv2.imread(str(out_dir / artifact_paths["approx_poly_dp_overlay_png"])),
                    "best_overlay_png": cv2.imread(str(out_dir / artifact_paths["best_overlay_png"])),
                },
            }
        )
        first = rectified_records[0] if rectified_records else None
        collector.emit(
            {
                "stage": "geometry",
                "step_id": "geometry_rectify_quads",
                "name": "Perspective-rectify accepted quads",
                "description": "Warp each accepted quad to a canonical rectangle and save rectified review crops.",
                "rationale": "Rectification is optional in production, but these artifacts let you judge whether a future true cell-grid scorer would gain enough to justify the extra transform.",
                "values": {
                    "rectified_component_count": len(rectified_records),
                    "first_rectified_size": None if first is None else first["rectified_size"],
                },
                "artifacts": (
                    {}
                    if first is None
                    else {
                        "rectified_clahe_png": cv2.imread(str(out_dir / first["artifacts"]["rectified_clahe_png"])),
                        "rectified_mask_png": cv2.imread(
                            str(out_dir / first["artifacts"]["rectified_mask_png"]),
                            cv2.IMREAD_GRAYSCALE,
                        ),
                    }
                ),
            }
        )

    return summary


def _pipeline_demo(args: argparse.Namespace) -> int:
    """Run one image through the real pipeline path and render a trace page."""
    config = load_config(args.config)
    frame, root = _single_frame_from_input(args.input, config)

    base_out = Path(args.out) if args.out else Path(config["output"]["dir"]) / "pipeline-demo"
    base_out.mkdir(parents=True, exist_ok=True)
    variants = _resolve_variants(args, config, base_out)
    now = datetime.now(timezone.utc)

    for variant in variants:
        variant.out_dir.mkdir(parents=True, exist_ok=True)
        collector = DemoTraceCollector(variant.out_dir)

        profile = profile_frame(frame, config)
        collector.emit(
            {
                "stage": "profile",
                "step_id": "profile_frame",
                "name": "Profile image quality",
                "description": "Compute the advisory no-reference IQA metrics for the input frame.",
                "rationale": "The run path records quality warnings but never gates the frame.",
                "values": profile.summary(),
            }
        )

        variant_config = variant.config(config)
        cfg_hash = _config_hash(variant_config)
        pre = preprocess_frame(frame, variant_config, tracer=collector.emit)
        # Emit the summary here so it lands at the end of the preprocess sub-steps,
        # before segment/score. Its images depend on debug_artifacts (computed
        # below) and are attached afterwards via attach_artifacts.
        collector.emit(
            {
                "stage": "preprocess",
                "step_id": "preprocess_frame",
                "name": "Preprocess summary",
                "description": "Summarize the completed preprocess stage over the same executed signals.",
                "rationale": "The preprocess stage emits both the faithful and CLAHE layers used downstream.",
                "values": pre.summary(),
                "artifacts": {},
            }
        )
        registration_inputs = _emit_register_trace(collector, frame, pre, variant_config)
        seg = _segment_frame_with_optional_registration(
            pre,
            variant_config,
            tracer=collector.emit,
            registration_inputs=registration_inputs,
        )
        if _sam_rgb_active(variant_config):
            _attach_sam_q1_mask_overlay_alias(collector)
        scored = score_frame(pre, seg, variant_config, tracer=collector.emit)
        detections = characterize_frame(scored, seg, frame, pre.shape, variant_config)
        debug_artifacts = _write_debug_artifacts(variant.out_dir, pre, seg, detections)

        collector.attach_artifacts(
            "preprocess",
            "preprocess_frame",
            {
                "faithful_png": debug_artifacts["faithful_png"],
                "clahe_png": debug_artifacts["clahe_png"],
            },
        )
        collector.attach_artifacts(
            "segment",
            "segment_frame",
            {"segment_overlay_png": debug_artifacts["segment_overlay_png"]},
        )
        collector.attach_artifacts(
            "score",
            "score_frame",
            {"detection_overlay_png": debug_artifacts["detection_overlay_png"]},
        )

        # The quad/polygon panel geometry steps (3.5-3.7) are a first-class part
        # of the demo: they run by default so the trace shows the trapezoidal
        # panel-area fitting on the real frame. `--no-geometry` opts out.
        quad_summary = None
        if not getattr(args, "no_geometry", False):
            quad_summary = _run_quad_prototype_artifacts(
                pre,
                seg,
                variant_config,
                variant.out_dir,
                input_image=str(frame.thermal_path),
                debug_artifacts=debug_artifacts,
                collector=collector,
            )
            quad_summary_path = variant.out_dir / "quad-prototype.json"
            quad_summary_path.write_text(json.dumps(quad_summary, indent=2) + "\n", encoding="utf-8")

        cuts = severity_cut_points([d.severity_score for d in detections], variant_config)
        detection_records = [d.to_record(severity_bucket(d.severity_score, cuts)) for d in detections]
        _emit_characterize_trace(collector, detections, scored, frame, cuts)

        demo = {
            "schema_version": PIPELINE_DEMO_SCHEMA_VERSION,
            "created_utc": now.isoformat(),
            "input_image": str(frame.thermal_path),
            "input_root": str(root),
            "variant_id": variant.variant_id,
            "fuse_channels": list(variant.fuse_channels),
            "config_hash": cfg_hash,
            "config": variant_config,
            "frame": frame.to_record(root),
            "profile": profile.summary(),
            "warnings": profile.warnings,
            "preprocess": pre.summary(),
            "segment": seg.summary(),
            "score": scored.summary(),
            "detections": detection_records,
            "quad_prototype": quad_summary,
            "trace": collector.entries,
        }
        trace_path = variant.out_dir / "trace.json"
        trace_path.write_text(json.dumps(demo, indent=2) + "\n", encoding="utf-8")
        html_path = report.write_demo_html(demo, variant.out_dir, "pipeline-demo.html", trace_path.name)

        print(f"Pipeline demo [{variant.variant_id}] for {frame.frame_id}")
        print(f"  trace manifest: {trace_path}")
        print(f"  HTML page: {html_path}")

    return 0


def _quad_prototype(args: argparse.Namespace) -> int:
    """Run the F4 real-image quad-fit prototype and emit rectified review artifacts."""
    config = load_config(args.config)
    frame, _ = _single_frame_from_input(args.input, config)
    out_dir = Path(args.out) if args.out else Path(config["output"]["dir"]) / "quad-prototype" / _safe_name(frame.frame_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    pre = preprocess_frame(frame, config)
    seg = segment_frame(pre, config)
    summary = _run_quad_prototype_artifacts(
        pre,
        seg,
        config,
        out_dir,
        input_image=str(frame.thermal_path),
    )
    summary_path = out_dir / "quad-prototype.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Quad prototype for {frame.frame_id}")
    print(f"  summary: {summary_path}")
    print(
        "  accepted components: "
        f"{summary['accepted_count']}/{len(summary['components'])} "
        f"at IoU >= {summary['prototype_config']['accept_iou']}"
    )
    print(f"  rectified components: {len(summary['rectified_components'])}")
    for record in summary["components"][:10]:
        best_iou = "n/a" if record["best_iou"] is None else f"{record['best_iou']:.4f}"
        print(
            f"  {record['component_id']}: best={record['best_method'] or 'none'} "
            f"IoU={best_iou} accepted={record['accepted']} border={record['touches_image_border']}"
        )
    for label, rel_path in summary["artifacts"].items():
        print(f"  {label}: {out_dir / rel_path}")
    return 0


def _assign_severity_buckets(
    records: list[dict[str, Any]],
    all_detections: list[Detection],
    config: dict[str, Any],
) -> None:
    """Run-level pass (ADR-0001): corpus-percentile cut-points over every
    detection's score, then replace each record's `Detection` objects with
    serialisable per-detection records carrying their low/med/high bucket."""
    cuts = severity_cut_points([d.severity_score for d in all_detections], config)
    for record in records:
        detections: list[Detection] = record.pop("_detections", [])
        record["detections"] = [
            d.to_record(severity_bucket(d.severity_score, cuts)) for d in detections
        ]


def _build_manifest(
    run_id: str,
    variant_id: str,
    now: datetime,
    input_dir: Path,
    config: dict[str, Any],
    frames: list[ThermalFrame],
    records: list[dict[str, Any]],
    extra_counts: dict[str, int],
    warnings: list[dict[str, Any]],
    detection_count: int,
    *,
    config_hash: str,
    config_label: str | None = None,
) -> dict[str, Any]:
    rgb_paired = sum(1 for f in frames if f.has_rgb)
    frames_with_detections = sum(1 for r in records if r.get("detections"))
    return {
        "run_id": run_id,
        "variant_id": variant_id,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool_version": __version__,
        "created_utc": now.isoformat(),
        "input_dir": str(input_dir),
        "config_hash": config_hash,
        "config_label": config_label,
        "status": "ok",
        "config": config,
        "counts": {
            "frames": len(frames),
            "rgb_paired": rgb_paired,
            "thermal_only": len(frames) - rgb_paired,
            "skipped": extra_counts["skipped"],
            "degraded_segmentation": extra_counts["degraded"],
            "quality_flagged": extra_counts["quality_flagged"],
            "detections": detection_count,
            "frames_with_detections": frames_with_detections,
        },
        "warnings": warnings,
        "frames": records,
    }


def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cfg_label: str | None = getattr(args, "label", None) or None

    if getattr(args, "save_config", None):
        save_path = Path(args.save_config)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Effective config saved to {save_path}", file=sys.stderr)

    source = ThermalSource(args.input, config["loader"])
    frames = source.frames()

    base_out = Path(args.out) if args.out else Path(config["output"]["dir"])
    out_dir = base_out / cfg_label if cfg_label else base_out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(config["output"]["cache_dir"])
    sample_count = int(config["output"]["sample_count"])
    variants = _resolve_variants(args, config, out_dir)
    for variant in variants:
        variant.out_dir.mkdir(parents=True, exist_ok=True)

    if len(variants) > 1:
        print(f"Variants: {', '.join(v.variant_id for v in variants)} "
              f"(shared preprocess+segment, scoring fans out)", file=sys.stderr, flush=True)
    print(f"Processing {len(frames)} frames from {source.root} ...", file=sys.stderr, flush=True)
    t_start = time.perf_counter()
    extra_counts, warnings, stage_times, workers_used = _process_frames(
        frames,
        source.root,
        config,
        variants,
        cache_dir,
        sample_count,
        with_quad_prototype=getattr(args, "with_quad_prototype", False),
    )
    t_frames_done = time.perf_counter()

    now = datetime.now(timezone.utc)
    run_id = _new_run_id(now)
    t_report_start = time.perf_counter()
    temporal_enabled = config.get("temporal", {}).get("enabled", False)
    for variant in variants:
        _assign_severity_buckets(variant.records, variant.all_detections, config)
        if temporal_enabled:
            link_detections(variant.records, config["temporal"])
        variant_config = variant.config(config)
        manifest = _build_manifest(
            run_id, variant.variant_id, now, source.root, variant_config,
            frames, variant.records, extra_counts, warnings, len(variant.all_detections),
            config_hash=_config_hash(variant_config),
            config_label=cfg_label,
        )
        manifest_path = variant.out_dir / config["output"]["manifest_name"]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Report stage (S6): CSV + static HTML report off the same manifest object.
        outputs = report.write_outputs(manifest, variant.out_dir, config)
        _print_variant_summary(variant, manifest, source.root, sample_count, outputs, manifest_path)
    t_end = time.perf_counter()

    counts = {"frames": len(frames), "skipped": extra_counts["skipped"]}
    n_processed = counts["frames"] - counts["skipped"]
    t_total = t_end - t_start
    t_pipeline = t_frames_done - t_start
    t_report = t_end - t_report_start
    _print_timing_summary(
        n_processed,
        t_total,
        t_pipeline,
        t_report,
        stage_times,
        len(variants),
        workers_used,
    )
    return 0


def _print_variant_summary(
    variant: Variant,
    manifest: dict[str, Any],
    root: Path,
    sample_count: int,
    outputs: dict[str, Path],
    manifest_path: Path,
) -> None:
    """Per-variant console block (shared frame counts, variant-specific detections)."""
    counts = manifest["counts"]
    sampled_frames = min(sample_count, counts["frames"])
    header = f"{manifest['run_id']} [{variant.variant_id}: {'+'.join(variant.fuse_channels)}]"
    print(f"{header}: {counts['frames']} thermal frames "
          f"({counts['rgb_paired']} with paired RGB) under {root}")
    print(f"  preprocessed+segmented: {counts['frames'] - counts['skipped']}, "
          f"skipped: {counts['skipped']}, degraded segmentation: {counts['degraded_segmentation']}")
    print(f"  quality-flagged (poor IQA): {counts['quality_flagged']}, "
          f"warnings: {len(manifest['warnings'])}")
    print(f"  detections: {counts['detections']} across {counts['frames_with_detections']} frame(s)")
    print("  output artifacts:")
    artifact_rows = [
        ("run manifest (full per-frame results)", manifest_path),
        ("detections JSON (flat machine-readable list)", outputs["detections_json"]),
        ("detections CSV (spreadsheet-friendly rows)", outputs["csv"]),
        ("HTML report (self-contained review page)", outputs["report"]),
        ("Anomaly review (full browse-first page)", outputs["review"]),
        (
            f"preprocess/ (faithful + CLAHE debug PNGs, first {sampled_frames} frame(s))",
            variant.out_dir / "preprocess",
        ),
        (
            f"segment/ (module segmentation overlays, first {sampled_frames} frame(s))",
            variant.out_dir / "segment",
        ),
        (
            f"score/ (detection overlays with candidate boxes, first {sampled_frames} frame(s))",
            variant.out_dir / "score",
        ),
    ]
    label_width = max(len(label) for label, _ in artifact_rows)
    for label, path in artifact_rows:
        print(f"    {label:<{label_width}} : {path}")


def _write_named_png(out_dir: Path, path: Path, image: np.ndarray) -> str:
    _write_png(path, image)
    return path.relative_to(out_dir).as_posix()


def _touches_image_border(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> bool:
    x, y, w, h = bbox
    height, width = shape
    return x <= 0 or y <= 0 or x + w >= width or y + h >= height


def _draw_component_outline(image: np.ndarray, mask: np.ndarray, index: int) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(image, [contour], -1, (0, 255, 0), 1)
    x, y, _, _ = cv2.boundingRect(contour)
    cv2.putText(image, f"c{index:03d}", (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)


def _draw_fit(image: np.ndarray, fit: QuadFit, index: int, *, accepted: bool) -> None:
    if not fit.ok or not fit.polygon:
        return
    color = (0, 255, 255) if accepted else (0, 165, 255)
    polygon = np.array(fit.polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [polygon], True, color, 2)
    x, y = fit.polygon[0]
    iou_label = "n/a" if fit.iou is None else f"{fit.iou:.2f}"
    cv2.putText(image, f"c{index:03d} {iou_label}", (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _bakeoff_preset_path(filename: str) -> Path:
    path = _repo_root() / "presets" / filename
    if not path.exists():
        raise ConfigError(f"bakeoff preset not found: {path}")
    return path


def _expected_bakeoff_run_manifests(core_dir: Path) -> list[Path]:
    variant_ids = [*BAKEOFF_METHODS, DEFAULT_VARIANT_ID]
    return [core_dir / variant_id / "run.json" for variant_id in variant_ids]


def _bakeoff(args: argparse.Namespace) -> int:
    """Run the locked Phase 3 bakeoff plan with skip-if-present resume."""
    out_root = Path(args.out) if args.out else Path("outputs/phase3-bakeoff")
    core_dir = out_root / BAKEOFF_LABEL
    inject_root = out_root / "inject"

    print(f"Bakeoff root: {out_root}")

    expected_manifests = _expected_bakeoff_run_manifests(core_dir)
    if args.force or not all(path.exists() for path in expected_manifests):
        rc = _run(
            argparse.Namespace(
                input=args.input,
                out=out_root,
                config=None,
                methods=",".join(BAKEOFF_METHODS),
                label=BAKEOFF_LABEL,
                save_config=None,
            )
        )
        if rc != 0:
            return rc
    else:
        print(f"Skipping run step; found all variant run manifests under {core_dir}")

    comparison_path = core_dir / "comparison.json"
    if args.force or not comparison_path.exists():
        rc = _compare(argparse.Namespace(runs=core_dir, out=core_dir))
        if rc != 0:
            return rc
    else:
        print(f"Skipping compare step; found {comparison_path}")

    for variant_id, preset_name in BAKEOFF_INJECT_PRESETS:
        out_dir = inject_root / variant_id
        curve_path = out_dir / "sensitivity_curve.json"
        if not args.force and curve_path.exists():
            print(f"Skipping inject step for {variant_id}; found {curve_path}")
            continue
        rc = _inject(
            argparse.Namespace(
                input=args.input,
                out=out_dir,
                config=_bakeoff_preset_path(preset_name),
                deltas=None,
            )
        )
        if rc != 0:
            return rc
    return 0


def _compare(args: argparse.Namespace) -> int:
    """Load variant run.json files, compute FP-rate stats + method agreement,
    write comparison.json + HTML scorecard report."""
    runs_dir = Path(args.runs)
    if not runs_dir.is_dir():
        raise NotADirectoryError(f"not a directory: {runs_dir}")

    # Discover: prefer <runs_dir>/*/run.json (variant fan-out layout), else
    # fall back to run.json directly in runs_dir (single-run dir passed by mistake).
    manifest_paths = sorted(runs_dir.glob("*/run.json"))
    if not manifest_paths:
        single = runs_dir / "run.json"
        if single.exists():
            manifest_paths = [single]
    if not manifest_paths:
        print(f"error: no run.json found under {runs_dir}", file=sys.stderr)
        return 1

    manifests: dict[str, dict] = {}
    for path in manifest_paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        vid = manifest.get("variant_id") or path.parent.name
        manifests[vid] = manifest

    scorecard = _metrics.method_scorecard(manifests)
    agreement = _metrics.pairwise_agreement(manifests)
    rgb_stats = {vid: _metrics.rgb_tag_stats(m) for vid, m in manifests.items()}

    now = datetime.now(timezone.utc).isoformat()
    comparison = {
        "created_utc": now,
        "runs_dir": str(runs_dir),
        "scorecard": scorecard,
        "pairwise_agreement": {f"{a}:{b}": v for (a, b), v in agreement.items()},
        "rgb_tag_stats": rgb_stats,
    }

    out_dir = Path(args.out) if args.out else runs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    html_path = report.write_comparison_html(comparison, out_dir)

    # Console scorecard table
    print(f"Comparison: {len(manifests)} variant(s) from {runs_dir}")
    col_w = max(len(r["method"]) for r in scorecard) + 2
    hdr = (
        f"{'Method':<{col_w}} {'FP/frame mean':>14} {'FP/frame p95':>13}"
        f" {'Detections':>11} {'Agree/default':>14} {'Visible/thermal':>16}"
    )
    print(hdr)
    print("-" * len(hdr))
    for row in scorecard:
        vid = row["method"]
        agree = (
            f"{row['agreement_with_default']:.3f}"
            if row["agreement_with_default"] is not None
            else "     N/A"
        )
        rgb = rgb_stats.get(vid, {})
        vis_frac = rgb.get("visible_fraction", 0.0)
        total_det = rgb.get("total_detections", 0)
        vis_col = f"{vis_frac:.3f} ({rgb.get('visible_in_both', 0)}/{total_det})" if total_det else "     N/A"
        print(
            f"  {vid:<{col_w - 2}} "
            f"{row['fp_per_frame_mean']:>14.3f} "
            f"{row['fp_per_frame_p95']:>13.0f} "
            f"{row['total_detections']:>11} "
            f"{agree:>14} "
            f"{vis_col:>16}"
        )
    print(f"\n  comparison.json: {comp_path}")
    print(f"  comparison HTML: {html_path}")
    return 0


def _q1_artifact_from_frame(frame: dict[str, Any], run_dir: Path) -> dict[str, Any] | None:
    artifacts = frame.get("artifacts") or {}
    for key in ("sam_rgb_masks", "sam_rgb_q1"):
        value = artifacts.get(key)
        if isinstance(value, dict) and value.get("artifact_type") == "sam_rgb_masks":
            return value
    rel_json = artifacts.get("sam_rgb_masks_json")
    if isinstance(rel_json, str):
        path = run_dir / rel_json
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and value.get("artifact_type") == "sam_rgb_masks":
                return value
    q1 = (frame.get("segment") or {}).get("sam_rgb_q1")
    if isinstance(q1, dict):
        overlay = artifacts.get("sam_rgb_masks_overlay_png") or artifacts.get("segment_overlay_png")
        return _sam_q1_artifact_from_summary(
            str(frame.get("frame_id", "")),
            q1,
            overlay_png=overlay if isinstance(overlay, str) else None,
            notes=(frame.get("segment") or {}).get("notes") or [],
        )
    return None


def _q1_mean(values: list[float | int | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None
    return sum(numeric) / len(numeric)


def _q1_comparison_from_manifests(
    manifests: dict[str, tuple[Path, dict[str, Any]]],
    runs_dir: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for run_name, (run_dir, manifest) in manifests.items():
        config = manifest.get("config") or {}
        fallback_prompt = (
            ((config.get("segment") or {}).get("sam") or {}).get("prompt_mode")
            or manifest.get("config_label")
            or run_name
        )
        for frame in manifest.get("frames", []):
            artifact = _q1_artifact_from_frame(frame, run_dir)
            if artifact is None:
                continue
            distribution = artifact.get("area_fraction_distribution") or {}
            quad = artifact.get("quad_plausibility") or {}
            rows.append({
                "run": run_name,
                "frame_id": artifact.get("frame_id") or frame.get("frame_id"),
                "backend": artifact.get("backend"),
                "prompt": artifact.get("prompt") or fallback_prompt,
                "mask_count": artifact.get("mask_count", 0),
                "area_fraction_median": distribution.get("median"),
                "area_fraction_spread": (
                    None
                    if distribution.get("min") is None or distribution.get("max") is None
                    else float(distribution["max"]) - float(distribution["min"])
                ),
                "quad_pass_percent": artifact.get("percent_masks_passing_quad_plausibility"),
                "quad_passing_count": quad.get("passing_count"),
                "quad_total_count": quad.get("total_count"),
                "iou_median": (artifact.get("iou_to_hand_marked_panels") or {}).get("median")
                if artifact.get("iou_to_hand_marked_panels") else None,
                "overlay_png": artifact.get("overlay_png"),
                "sam_rgb_masks_json": (frame.get("artifacts") or {}).get("sam_rgb_masks_json"),
            })

    prompts = sorted({str(row["prompt"]) for row in rows})
    summary = []
    for prompt in prompts:
        prompt_rows = [row for row in rows if row["prompt"] == prompt]
        summary.append({
            "prompt": prompt,
            "frame_count": len({row["frame_id"] for row in prompt_rows}),
            "record_count": len(prompt_rows),
            "mean_mask_count": _q1_mean([row["mask_count"] for row in prompt_rows]),
            "mean_quad_pass_percent": _q1_mean([row["quad_pass_percent"] for row in prompt_rows]),
            "mean_area_fraction_median": _q1_mean([row["area_fraction_median"] for row in prompt_rows]),
        })

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "artifact_type": "sam_rgb_q1_prompt_comparison",
        "schema_version": 1,
        "summary": summary,
        "frames": sorted(rows, key=lambda row: (str(row["frame_id"]), str(row["prompt"]))),
    }


def _compare_q1(args: argparse.Namespace) -> int:
    """Compare normalized SAM-on-RGB Q1 artifacts from per-prompt run dirs."""
    runs_dir = Path(args.runs)
    if not runs_dir.is_dir():
        raise NotADirectoryError(f"not a directory: {runs_dir}")

    manifest_paths = sorted(runs_dir.glob("*/run.json"))
    if not manifest_paths and (runs_dir / "run.json").exists():
        manifest_paths = [runs_dir / "run.json"]
    if not manifest_paths:
        print(f"error: no run.json found under {runs_dir}", file=sys.stderr)
        return 1

    manifests: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in manifest_paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        run_name = str(manifest.get("config_label") or manifest.get("variant_id") or path.parent.name)
        if run_name in manifests:
            run_name = path.parent.name
        manifests[run_name] = (path.parent, manifest)

    comparison = _q1_comparison_from_manifests(manifests, runs_dir)
    out_dir = Path(args.out) if args.out else runs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "q1-comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    html_path = report.write_q1_comparison_html(comparison, out_dir)

    print(f"Q1 comparison: {len(comparison['summary'])} prompt(s), {len(comparison['frames'])} frame record(s)")
    for row in comparison["summary"]:
        mean_masks = row["mean_mask_count"]
        mean_quad = row["mean_quad_pass_percent"]
        mean_masks_text = f"{mean_masks:.2f}" if mean_masks is not None else "n/a"
        mean_quad_text = f"{mean_quad:.1f}" if mean_quad is not None else "n/a"
        print(
            f"  {row['prompt']}: {row['frame_count']} frame(s), "
            f"mean masks {mean_masks_text}, "
            f"mean quad pass {mean_quad_text}"
        )
    print(f"\n  q1-comparison.json: {comp_path}")
    print(f"  Q1 comparison HTML: {html_path}")
    return 0


def _inject(args: argparse.Namespace) -> int:
    """Synthetic anomaly injection sweep (evaluation-strategy.md Pillar 2).

    Preprocesses all frames from --input (using the cache), then for each
    amplitude injects a gaussian hotspot at a random panel location and scores
    the result. Writes sensitivity_curve.json to --out.
    """
    config = load_config(args.config)
    source = ThermalSource(args.input, config["loader"])
    tf_list = source.frames()
    if not tf_list:
        print(f"error: no thermal frames found under {source.root}", file=sys.stderr)
        return 1

    cache_dir = Path(config["output"]["cache_dir"])
    sweep_frames: list[SweepFrame] = []
    total = len(tf_list)
    print(f"Preprocessing {total} frame(s) for injection sweep …", file=sys.stderr, flush=True)
    for i, tf in enumerate(tf_list):
        print(f"  [{i + 1}/{total}] {tf.frame_id}", file=sys.stderr, flush=True)
        try:
            pre = preprocess_frame(tf, config, cache_dir)
        except FrameDecodeError as exc:
            print(f"  skipped: {exc}", file=sys.stderr)
            continue
        seg = segment_frame(pre, config)
        sweep_frames.append(SweepFrame(pre=pre, seg=seg))

    if not sweep_frames:
        print("error: no frames could be preprocessed", file=sys.stderr)
        return 1

    inject_cfg = config["inject"]
    if getattr(args, "deltas", None):
        amplitudes = [float(x.strip()) for x in args.deltas.split(",") if x.strip()]
    else:
        amplitudes = [float(a) for a in inject_cfg["amplitudes"]]

    rng = np.random.default_rng(int(inject_cfg["random_seed"]))
    min_rate = float(inject_cfg["min_detectable_rate"])

    sweep_results = sensitivity_sweep(
        sweep_frames, score_frame, config, amplitudes,
        rng=rng, min_detectable_rate=min_rate,
    )
    stats = _metrics.sensitivity_stats(sweep_results)

    out_dir = Path(args.out) if args.out else Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "sensitivity_curve.json"
    curve_path.write_text(
        json.dumps({
            "frames": len(sweep_frames),
            "amplitudes": amplitudes,
            "sweep": sweep_results,
            "stats": stats,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSensitivity sweep: {len(sweep_frames)} frame(s), {len(amplitudes)} amplitude(s)")
    print(f"  {'Amplitude':>10}  {'Detected':>8}  {'Total':>6}  {'Rate':>6}")
    for row in sweep_results:
        print(
            f"  {row['amplitude']:>10.2f}  "
            f"{row['detected']:>8}  "
            f"{row['total']:>6}  "
            f"{row['detection_rate']:>6.3f}"
        )
    mda = stats.get("min_detectable_amplitude")
    if mda is not None:
        print(f"\n  min detectable amplitude (rate ≥ {min_rate}): {mda:.2f}")
    else:
        print(f"\n  no amplitude reached detection rate ≥ {min_rate}")
    print(f"  sensitivity_curve.json: {curve_path}")
    return 0


def _patchcore_build(args: argparse.Namespace) -> int:
    """Build a PatchCore memory bank from panel patches of the input frames.

    Preprocesses each frame (using cache), segments the panel area, then
    extracts non-overlapping patches and saves them as a .npz bank file.
    Use the bank path in ``score.patchcore.bank_path`` (user config) to drive
    the PatchCoreScorer in a subsequent run from frames with anomalies.
    """
    config = load_config(args.config)
    source = ThermalSource(args.input, config["loader"])
    tf_list = source.frames()
    if not tf_list:
        print(f"error: no thermal frames found under {source.root}", file=sys.stderr)
        return 1

    pc_cfg = config.get("score", {}).get("patchcore", {})
    patch_size = int(pc_cfg.get("patch_size", 8))
    bank_size = int(pc_cfg.get("bank_size", 1000))
    cache_dir = Path(config["output"]["cache_dir"])

    all_patches: list[np.ndarray] = []
    total = len(tf_list)
    print(f"Building PatchCore bank from {total} frame(s) ...", file=sys.stderr, flush=True)
    for i, tf in enumerate(tf_list):
        print(f"  [{i + 1}/{total}] {tf.frame_id}", file=sys.stderr, flush=True)
        try:
            pre = preprocess_frame(tf, config, cache_dir)
        except FrameDecodeError as exc:
            print(f"  skipped: {exc}", file=sys.stderr)
            continue
        seg = segment_frame(pre, config)
        signal = pre.faithful
        h, w = signal.shape
        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                if seg.panel_mask[y : y + patch_size, x : x + patch_size].mean() < 0.5:
                    continue
                all_patches.append(
                    signal[y : y + patch_size, x : x + patch_size].ravel().astype(np.float32)
                )

    if not all_patches:
        print("error: no panel patches extracted", file=sys.stderr)
        return 1

    bank = np.array(all_patches, dtype=np.float32)
    if len(bank) > bank_size:
        rng = np.random.default_rng(42)
        bank = bank[rng.choice(len(bank), bank_size, replace=False)]

    out_path = Path(args.out)
    if not out_path.suffix:
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), patches=bank, patch_size=np.int32(patch_size))

    print(f"\nBank: {len(bank)} patches ({patch_size}×{patch_size} px) from {total} frame(s)")
    print(f"  saved: {out_path}")
    print(f"  use in config: score.patchcore.bank_path = \"{out_path}\"")
    return 0


def _anomalib_export(args: argparse.Namespace) -> int:
    """Export panel/module crops in anomalib Folder layout for research models."""
    config = load_config(args.config)
    manifest = export_folder_dataset(args.input, args.out, config)
    print(f"Anomalib export: {manifest['counts']['crops']} crop(s) from {manifest['counts']['frames']} frame(s)")
    print(f"  dataset/: {Path(manifest['dataset_dir'])}")
    print(f"  data.yaml: {Path(manifest['data_config'])}")
    print(f"  export.json: {Path(args.out) / 'export.json'}")
    if manifest["counts"]["skipped"]:
        print(f"  skipped: {manifest['counts']['skipped']}")
    if manifest["counts"]["degraded_frames"]:
        print(f"  degraded frames: {manifest['counts']['degraded_frames']}")
    return 0


def _anomalib_run(args: argparse.Namespace) -> int:
    """Train/predict an anomalib research model and write comparable run artifacts."""
    config = load_config(args.config)
    manifest, summary, outputs = run_anomalib_pipeline(
        args.input,
        args.out,
        config,
        args.model,
        device=args.device,
    )
    print(
        f"Anomalib run: {manifest['variant_id']} "
        f"({manifest['counts']['detections']} detection(s) across {manifest['counts']['frames']} frame(s))"
    )
    print(f"  export.json: {Path(summary['export_manifest'])}")
    print(f"  checkpoint: {Path(summary['checkpoint_path'])}")
    print(f"  run.json: {outputs['manifest']}")
    print(f"  detections.json: {outputs['detections_json']}")
    print(f"  report.html: {outputs['report']}")
    return 0


def _describe(args: argparse.Namespace) -> int:
    """Emit the capabilities manifest (steps × methods × params × defaults) as
    JSON to stdout — the `--describe` web-readiness contract (design §5)."""
    print(json.dumps(registry.describe_capabilities(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thermal-anomaly",
        description="Detect hot, on-cell thermal anomalies on solar panels.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--describe", action="store_true",
        help="Print the capabilities manifest (steps/methods/params/defaults) as JSON and exit.",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    run = sub.add_parser("run", help="Run the pipeline over an images directory.")
    run.add_argument(
        "--input", required=True, type=Path,
        help="Images directory (recursive thermal autodiscovery; RGB paired when present).",
    )
    run.add_argument(
        "--out", type=Path, default=None,
        help="Output directory (default from config: output.dir).",
    )
    run.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    run.add_argument(
        "--methods", default=None,
        help="Comma-separated scorer methods to fan out as variants (e.g. "
             "'zscore,white_tophat'); each runs single-channel plus the default "
             "ensemble, into <out>/<method>/ and <out>/default/. See --describe.",
    )
    run.add_argument(
        "--label", default=None, metavar="NAME",
        help="Human-readable label for this run; outputs go to <out>/<label>/ "
             "and the label is recorded in run.json alongside the config hash.",
    )
    run.add_argument(
        "--save-config", default=None, metavar="PATH",
        help="Write the effective merged config (JSON) to PATH before running. "
             "Useful for authoring preset config files.",
    )
    run.add_argument(
        "--with-quad-prototype", action="store_true",
        help="Also run the optional ADR-0008 quad/rectification prototype for sampled debug frames.",
    )
    run.set_defaults(func=_run)

    cmp = sub.add_parser(
        "compare",
        help="Compare method variants from a multi-variant run directory.",
    )
    cmp.add_argument(
        "--runs", required=True, type=Path,
        help="Directory containing per-variant subdirs (each with run.json), "
             "or a single run output dir.",
    )
    cmp.add_argument(
        "--out", type=Path, default=None,
        help="Output dir for comparison.json + HTML (default: same as --runs).",
    )
    cmp.set_defaults(func=_compare)

    q1 = sub.add_parser(
        "compare-q1",
        help="Compare normalized SAM-on-RGB Q1 prompt runs.",
    )
    q1.add_argument(
        "--runs", required=True, type=Path,
        help="Directory containing per-prompt run dirs (each with run.json), or one run output dir.",
    )
    q1.add_argument(
        "--out", type=Path, default=None,
        help="Output dir for q1-comparison.json + HTML (default: same as --runs).",
    )
    q1.set_defaults(func=_compare_q1)

    inj = sub.add_parser(
        "inject",
        help="Synthetic anomaly injection sweep — sensitivity curve (evaluation Pillar 2).",
    )
    inj.add_argument(
        "--input", required=True, type=Path,
        help="Images directory (same as 'run --input'; frames are preprocessed then injected).",
    )
    inj.add_argument(
        "--out", type=Path, default=None,
        help="Output dir for sensitivity_curve.json (default: config output.dir).",
    )
    inj.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    inj.add_argument(
        "--deltas", default=None, metavar="AMPLITUDES",
        help="Comma-separated amplitude values to sweep (faithful-signal MAD units). "
             "Overrides config inject.amplitudes. Example: '0.5,1.0,2.0,3.5,5.0'.",
    )
    inj.set_defaults(func=_inject)

    bakeoff = sub.add_parser(
        "bakeoff",
        help="Run the locked Phase 3 bakeoff cycle with resumable orchestration.",
    )
    bakeoff.add_argument(
        "--input", required=True, type=Path,
        help="Images directory for the Phase 3 bakeoff corpus.",
    )
    bakeoff.add_argument(
        "--out", type=Path, default=None,
        help="Bakeoff output root (default: outputs/phase3-bakeoff).",
    )
    bakeoff.add_argument(
        "--force", action="store_true",
        help="Rerun all bakeoff steps even if the expected artifacts already exist.",
    )
    bakeoff.set_defaults(func=_bakeoff)

    pcb = sub.add_parser(
        "patchcore-build",
        help="Build a PatchCore memory bank from normal-panel frames.",
    )
    pcb.add_argument(
        "--input", required=True, type=Path,
        help="Images directory of normal frames to extract patches from.",
    )
    pcb.add_argument(
        "--out", required=True, type=Path,
        help="Output path for the bank .npz file (e.g. outputs/bank.npz).",
    )
    pcb.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    pcb.set_defaults(func=_patchcore_build)

    ae = sub.add_parser(
        "anomalib-export",
        help="Export segmented panel crops in anomalib Folder layout.",
    )
    ae.add_argument(
        "--input", required=True, type=Path,
        help="Images directory of mostly-normal frames to export.",
    )
    ae.add_argument(
        "--out", required=True, type=Path,
        help="Output dir for dataset/, data.yaml, and export.json.",
    )
    ae.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    ae.set_defaults(func=_anomalib_export)

    ar = sub.add_parser(
        "anomalib-run",
        help="Research-only anomalib train/predict flow that writes run/report artifacts.",
    )
    ar.add_argument(
        "--input", required=True, type=Path,
        help="Images directory of mostly-normal frames to export/train/predict.",
    )
    ar.add_argument(
        "--out", required=True, type=Path,
        help="Output dir for export/, workspace/, run.json, detections.json, and report.html.",
    )
    ar.add_argument(
        "--model", default="patchcore", choices=["patchcore", "padim"],
        help="Anomalib research model to run (default: patchcore).",
    )
    ar.add_argument(
        "--device", default="cpu", choices=["cpu", "auto"],
        help="Execution device preference for anomalib (default: cpu).",
    )
    ar.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    ar.set_defaults(func=_anomalib_run)

    demo = sub.add_parser(
        "pipeline-demo",
        help="Run one image through the real pipeline path and write a trace page.",
    )
    demo.add_argument(
        "--input", required=True, type=Path,
        help="One thermal image file to inspect.",
    )
    demo.add_argument(
        "--out", type=Path, default=None,
        help="Output directory root (default: <config output.dir>/pipeline-demo).",
    )
    demo.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    demo.add_argument(
        "--methods", default=None,
        help="Comma-separated scorer methods to fan out as single-image variants, matching run.",
    )
    demo.add_argument(
        "--no-geometry", action="store_true",
        help="Skip the quad/polygon panel-geometry steps (3.5-3.7), which otherwise run by default.",
    )
    demo.add_argument(
        "--with-quad-prototype", action="store_true",
        help="Deprecated no-op: the quad/rectification geometry steps now run by default (use --no-geometry to skip).",
    )
    demo.set_defaults(func=_pipeline_demo)

    quad = sub.add_parser(
        "quad-prototype",
        help="Prototype ADR-0008 quad fitting on one thermal image and write IoU/overlay artifacts.",
    )
    quad.add_argument(
        "--input", required=True, type=Path,
        help="One thermal image file to inspect.",
    )
    quad.add_argument(
        "--out", type=Path, default=None,
        help="Output directory root (default: <config output.dir>/quad-prototype/<frame-id>/).",
    )
    quad.add_argument(
        "--config", type=Path, default=None,
        help="Optional user config (JSON or YAML), merged over bundled defaults.",
    )
    quad.set_defaults(func=_quad_prototype)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.describe:
        return _describe(args)
    if args.command is None:
        parser.error("a command is required (e.g. 'run'); or use --describe")
    try:
        return args.func(args)
    except NotADirectoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except AnomalibError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
