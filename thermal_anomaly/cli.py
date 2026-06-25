"""Command-line entry point: `thermal-anomaly run --input <dir> [--out <dir>]`.

Wires the batch run end-to-end through the stages built so far: load frames →
profile (advisory IQA, never gates) → preprocess (two-signal, cached) → segment
(classical + degraded fallback) → score (hot ensemble, panel-gated) →
characterize (extent / severity / RGB tag / maps_to) → write the results
manifest (`run.json`, design §5) → report (per-detection CSV + static HTML).
Severity buckets need every detection's score, so they are assigned in a
run-level pass after the loop. Debug signal/overlay PNGs are written for the
leading `sample_count` frames; the report links to them.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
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
from .characterize import (
    Detection,
    characterize_frame,
    severity_bucket,
    severity_cut_points,
)
from . import report
from .config import ConfigError, load_config
from .loader import ThermalFrame, ThermalSource
from .temporal import link_detections
from .inject import SweepFrame, sensitivity_sweep
from .preprocess import FrameDecodeError, PreprocessedFrame, preprocess_frame
from .profiler import profile_frame
from .score import ScoredFrame, score_frame
from .segment import SegmentationResult, segment_frame

MANIFEST_SCHEMA_VERSION = 5

# Variant id for the lone default-ensemble run; also the subdir name when other
# variants accompany it under `--methods`.
DEFAULT_VARIANT_ID = "default"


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


def _variant_specs(variants: list[Variant]) -> list[tuple[str, list[str], Path]]:
    """Minimal variant payload that stays easy to pickle for worker processes."""
    return [(v.variant_id, list(v.fuse_channels), v.out_dir) for v in variants]


def _variant_config(base: dict[str, Any], fuse_channels: list[str]) -> dict[str, Any]:
    """`base` config with one variant's fused channels substituted."""
    return {**base, "score": {**base["score"], "fuse_channels": list(fuse_channels)}}


def _process_one_frame(
    index: int,
    frame: ThermalFrame,
    root: Path,
    config: dict[str, Any],
    variant_specs: list[tuple[str, list[str], Path]],
    cache_dir: Path,
    sample_count: int,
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

    t0 = time.perf_counter()
    seg = segment_frame(pre, config)
    stage_times["segment"] = time.perf_counter() - t0

    base["status"] = "ok"
    base["preprocess"] = pre.summary()
    base["segment"] = seg.summary()

    t0 = time.perf_counter()
    variant_results: list[VariantFrameResult] = []
    for variant_id, fuse_channels, out_dir in variant_specs:
        vcfg = _variant_config(config, fuse_channels)
        scored = score_frame(pre, seg, vcfg)
        detections = characterize_frame(scored, seg, frame, pre.shape, vcfg)
        record = dict(base)
        record["score"] = scored.summary()
        record["_detections"] = detections
        if index < sample_count:
            record["artifacts"] = _write_debug_artifacts(out_dir, pre, seg, detections)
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

    workers_used = 1
    if process_count <= 1 or total <= 1:
        results = []
        for index, frame in enumerate(frames):
            print(f"  [{index + 1}/{total}] {frame.frame_id}", file=sys.stderr, flush=True)
            results.append(
                _process_one_frame(index, frame, root, config, variant_specs, cache_dir, sample_count)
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
                    sample_count,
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
    cfg_hash = _config_hash(config)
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
        frames, source.root, config, variants, cache_dir, sample_count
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
        manifest = _build_manifest(
            run_id, variant.variant_id, now, source.root, variant.config(config),
            frames, variant.records, extra_counts, warnings, len(variant.all_detections),
            config_hash=cfg_hash,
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
    header = f"{manifest['run_id']} [{variant.variant_id}: {'+'.join(variant.fuse_channels)}]"
    print(f"{header}: {counts['frames']} thermal frames "
          f"({counts['rgb_paired']} with paired RGB) under {root}")
    print(f"  preprocessed+segmented: {counts['frames'] - counts['skipped']}, "
          f"skipped: {counts['skipped']}, degraded segmentation: {counts['degraded_segmentation']}")
    print(f"  quality-flagged (poor IQA): {counts['quality_flagged']}, "
          f"warnings: {len(manifest['warnings'])}")
    print(f"  detections: {counts['detections']} across {counts['frames_with_detections']} frame(s)")
    print(f"  debug artifacts for first {min(sample_count, counts['frames'])} frame(s) "
          f"under {variant.out_dir / 'preprocess'} and {variant.out_dir / 'segment'}")
    print(f"  manifest: {manifest_path}  |  detections JSON: {outputs['detections_json']}")
    print(f"  detections CSV: {outputs['csv']}  |  HTML report: {outputs['report']}")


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
    np.savez_compressed(str(out_path), patches=bank)

    print(f"\nBank: {len(bank)} patches ({patch_size}×{patch_size} px) from {total} frame(s)")
    print(f"  saved: {out_path}")
    print(f"  use in config: score.patchcore.bank_path = \"{out_path}\"")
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
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
