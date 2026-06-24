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
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import __version__
from .characterize import (
    Detection,
    characterize_frame,
    severity_bucket,
    severity_cut_points,
)
from . import report
from .config import ConfigError, load_config
from .loader import ThermalFrame, ThermalSource
from .preprocess import FrameDecodeError, PreprocessedFrame, preprocess_frame
from .profiler import profile_frame
from .score import ScoredFrame, score_frame
from .segment import SegmentationResult, segment_frame

MANIFEST_SCHEMA_VERSION = 4


def _new_run_id(now: datetime) -> str:
    """Stable, sortable run id: `run_<UTC timestamp>_<short hex>`."""
    return f"run_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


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


def _process_frames(
    frames: list[ThermalFrame],
    root: Path,
    config: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    sample_count: int,
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]], list[Detection], dict[str, float]]:
    """Preprocess → segment → score → characterize every frame (advisory-and-
    continuing: a bad frame is logged-and-skipped, never the batch — ADR-0002).
    Returns enriched per-frame records, extra counts, structured warnings, the
    flat list of detections (severity buckets assigned in a later run-level pass),
    and accumulated stage wall-times.
    Each ``ok`` record carries its `Detection` objects under ``_detections`` until
    that pass replaces them with serialisable records."""
    records: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    all_detections: list[Detection] = []
    skipped = degraded = quality_flagged = 0
    stage_times: dict[str, float] = {"preprocess": 0.0, "segment": 0.0, "score": 0.0}
    total = len(frames)

    for index, frame in enumerate(frames):
        print(f"  [{index + 1}/{total}] {frame.frame_id}", file=sys.stderr, flush=True)
        record = frame.to_record(root)

        # Profile (S7): advisory IQA, never gates — grades + warnings recorded
        # even for frames that later fail to decode.
        prof = profile_frame(frame, config)
        record["profile"] = prof.summary()
        warnings.extend(prof.warnings)
        quality_flagged += int(prof.worst_grade == "poor")

        t0 = time.perf_counter()
        try:
            pre = preprocess_frame(frame, config, cache_dir)
        except FrameDecodeError as exc:
            skipped += 1
            warning = {"frame_id": frame.frame_id, "stage": "preprocess", "message": str(exc)}
            warnings.append(warning)
            record["status"] = "skipped"
            record["warning"] = warning["message"]
            records.append(record)
            continue
        stage_times["preprocess"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        seg = segment_frame(pre, config)
        stage_times["segment"] += time.perf_counter() - t0
        degraded += int(seg.degraded)

        t0 = time.perf_counter()
        scored = score_frame(pre, seg, config)
        detections = characterize_frame(scored, seg, frame, pre.shape, config)
        stage_times["score"] += time.perf_counter() - t0
        all_detections.extend(detections)

        record["status"] = "ok"
        record["preprocess"] = pre.summary()
        record["segment"] = seg.summary()
        record["score"] = scored.summary()
        record["_detections"] = detections
        if index < sample_count:
            record["artifacts"] = _write_debug_artifacts(out_dir, pre, seg, detections)
        records.append(record)

    extra = {"skipped": skipped, "degraded": degraded, "quality_flagged": quality_flagged}
    return records, extra, warnings, all_detections, stage_times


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
    now: datetime,
    input_dir: Path,
    config: dict[str, Any],
    frames: list[ThermalFrame],
    records: list[dict[str, Any]],
    extra_counts: dict[str, int],
    warnings: list[dict[str, Any]],
    detection_count: int,
) -> dict[str, Any]:
    rgb_paired = sum(1 for f in frames if f.has_rgb)
    frames_with_detections = sum(1 for r in records if r.get("detections"))
    return {
        "run_id": run_id,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool_version": __version__,
        "created_utc": now.isoformat(),
        "input_dir": str(input_dir),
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
    source = ThermalSource(args.input, config["loader"])
    frames = source.frames()

    out_dir = Path(args.out) if args.out else Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(config["output"]["cache_dir"])
    sample_count = int(config["output"]["sample_count"])

    print(f"Processing {len(frames)} frames from {source.root} ...", file=sys.stderr, flush=True)
    t_start = time.perf_counter()
    records, extra_counts, warnings, all_detections, stage_times = _process_frames(
        frames, source.root, config, out_dir, cache_dir, sample_count
    )
    t_frames_done = time.perf_counter()

    _assign_severity_buckets(records, all_detections, config)

    now = datetime.now(timezone.utc)
    run_id = _new_run_id(now)
    manifest = _build_manifest(
        run_id, now, source.root, config, frames, records, extra_counts,
        warnings, len(all_detections),
    )

    manifest_path = out_dir / config["output"]["manifest_name"]
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Report stage (S6): CSV + static HTML report off the same manifest object.
    t_report_start = time.perf_counter()
    outputs = report.write_outputs(manifest, out_dir, config)
    t_end = time.perf_counter()

    counts = manifest["counts"]
    print(f"{run_id}: {counts['frames']} thermal frames "
          f"({counts['rgb_paired']} with paired RGB) under {source.root}")
    print(f"  preprocessed+segmented: {counts['frames'] - counts['skipped']}, "
          f"skipped: {counts['skipped']}, degraded segmentation: {counts['degraded_segmentation']}")
    print(f"  quality-flagged (poor IQA): {counts['quality_flagged']}, "
          f"warnings: {len(manifest['warnings'])}")
    print(f"  detections: {counts['detections']} across {counts['frames_with_detections']} frame(s)")
    print(f"  debug artifacts for first {min(sample_count, counts['frames'])} frame(s) "
          f"under {out_dir / 'preprocess'} and {out_dir / 'segment'}")
    print(f"Wrote manifest: {manifest_path}")
    print(f"Wrote detections JSON: {outputs['detections_json']}")
    print(f"Wrote detections CSV: {outputs['csv']}")
    print(f"Wrote HTML report: {outputs['report']}")

    n_processed = counts["frames"] - counts["skipped"]
    t_total = t_end - t_start
    t_pipeline = t_frames_done - t_start
    t_report = t_end - t_report_start
    per_frame = t_pipeline / n_processed if n_processed else 0.0
    print(f"  time: {t_total:.1f}s total  |  {per_frame:.2f}s/frame avg ({n_processed} frames processed)")
    print(f"  stages: preprocess {stage_times['preprocess']:.1f}s  "
          f"segment {stage_times['segment']:.1f}s  "
          f"score+char {stage_times['score']:.1f}s  "
          f"report {t_report:.1f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thermal-anomaly",
        description="Detect hot, on-cell thermal anomalies on solar panels.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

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
    run.set_defaults(func=_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
