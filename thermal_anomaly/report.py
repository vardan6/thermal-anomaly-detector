"""Run outputs: per-detection CSV + static self-contained HTML report (S6).

Both renderers are pure consumers of the in-memory manifest (the same object
written to ``run.json``) — no recomputation, so the report can never disagree
with the JSON. The HTML report is self-contained markup (inline CSS + a little
sort JS) that links to the per-frame overlay PNGs by relative path (design
§`report`); opening it in a browser needs no server.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# Flat, stable leading columns for the detection CSV; per-channel and per-axis
# columns are appended dynamically (their keys vary with the configured fusion).
_CSV_BASE_COLUMNS = [
    "detection_id",
    "frame_id",
    "module_id",
    "severity_bucket",
    "severity_score",
    "extent",
    "location_scope",
    "maps_to",
    "polarity",
    "rgb_tag",
    "rgb_paired",
    "area_px",
    "bbox_px",
    "bbox_norm",
    "low_confidence_taxonomy",
]

# The HTML report is a bounded summary view, not the full dataset browser.
# Large runs stay explorable via the JSON/CSV artifacts instead of forcing one
# browser tab to render every card and table row at once.
_REPORT_CARD_LIMIT = 24
_REPORT_DETECTION_LIMIT = 500
_REPORT_WARNING_LIMIT = 5
_SAM_RGB_ARTIFACT_TYPE = "sam_rgb_masks"


def _iter_detections(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten every frame's detection records into one list."""
    detections: list[dict[str, Any]] = []
    for frame in manifest.get("frames", []):
        detections.extend(frame.get("detections", []))
    return detections


def _flatten_detection(det: dict[str, Any]) -> dict[str, Any]:
    """One CSV row: base columns + flattened severity axes / channel maps."""
    row: dict[str, Any] = {col: det.get(col) for col in _CSV_BASE_COLUMNS}
    row["bbox_px"] = ";".join(str(v) for v in det.get("bbox_px", []))
    row["bbox_norm"] = ";".join(str(v) for v in det.get("bbox_norm", []))
    for axis, value in (det.get("severity_axes") or {}).items():
        row[f"severity_axes.{axis}"] = value
    for chan, value in (det.get("channel_scores") or {}).items():
        row[f"channel_scores.{chan}"] = value
    for chan, value in (det.get("channel_hits") or {}).items():
        row[f"channel_hits.{chan}"] = value
    return row


def write_csv(manifest: dict[str, Any], out_dir: Path, csv_name: str) -> Path:
    """Write the per-detection CSV; returns its path. Header is the union of all
    rows' keys (base order preserved, dynamic columns appended sorted)."""
    rows = [_flatten_detection(d) for d in _iter_detections(manifest)]

    columns = list(_CSV_BASE_COLUMNS)
    extra: set[str] = set()
    for row in rows:
        extra.update(k for k in row if k not in _CSV_BASE_COLUMNS)
    columns.extend(sorted(extra))

    path = out_dir / csv_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _copy_report_asset(
    input_dir: Path | None,
    out_dir: Path,
    rel_path: str | None,
    *,
    subdir: str,
    stem: str,
) -> str | None:
    """Copy one source asset under out_dir for file://-safe report viewing."""
    if not rel_path or not input_dir:
        return None
    try:
        src = input_dir / rel_path
        if not src.is_file():
            return None
        dest = out_dir / "report_assets" / subdir / f"{stem}{src.suffix.lower()}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest.relative_to(out_dir).as_posix()
    except OSError:
        return None


def _copy_report_rgb(
    input_dir: Path | None, out_dir: Path, frame: dict[str, Any]
) -> str | None:
    """Copy a sample RGB image under out_dir for file://-safe report viewing."""
    frame_id = frame.get("frame_id")
    if not frame_id:
        return None
    safe_frame_id = str(frame_id).replace("\\", "__").replace("/", "__")
    return _copy_report_asset(
        input_dir,
        out_dir,
        frame.get("rgb_path"),
        subdir="rgb",
        stem=safe_frame_id,
    )


def _copy_report_thermal(
    input_dir: Path | None, out_dir: Path, frame: dict[str, Any]
) -> str | None:
    """Copy the original thermal image under out_dir for report links."""
    frame_id = frame.get("frame_id")
    if not frame_id:
        return None
    safe_frame_id = str(frame_id).replace("\\", "__").replace("/", "__")
    return _copy_report_asset(
        input_dir,
        out_dir,
        frame.get("thermal_path"),
        subdir="thermal",
        stem=safe_frame_id,
    )


def _sam_rgb_q1_artifact(artifacts: dict[str, Any]) -> dict[str, Any] | None:
    """Return the normalized SAM-on-RGB Q1 artifact when a frame carries one."""
    candidates = [
        artifacts.get("sam_rgb_masks"),
        artifacts.get("sam_rgb_q1"),
        artifacts.get("sam_rgb_masks_json"),
    ]
    candidates.extend(artifacts.values())
    for value in candidates:
        if isinstance(value, dict) and value.get("artifact_type") == _SAM_RGB_ARTIFACT_TYPE:
            return value
    return None


def _frame_cards(manifest: dict[str, Any], out_dir: Path) -> list[dict[str, Any]]:
    """Per-frame overlay cards for the sample frames that have artifacts."""
    input_dir_str = manifest.get("input_dir", "")
    input_dir = Path(input_dir_str) if input_dir_str else None

    cards: list[dict[str, Any]] = []
    for frame in manifest.get("frames", []):
        artifacts = frame.get("artifacts")
        if not artifacts:
            continue
        detections = frame.get("detections", [])
        top = max((d.get("severity_score", 0.0) for d in detections), default=0.0)
        rgb_from_out = _copy_report_rgb(input_dir, out_dir, frame)
        thermal_from_out = _copy_report_thermal(input_dir, out_dir, frame)
        sam_rgb_q1 = _sam_rgb_q1_artifact(artifacts)
        sam_rgb_overlay = None
        if sam_rgb_q1:
            overlay = sam_rgb_q1.get("overlay_png")
            if isinstance(overlay, str):
                sam_rgb_overlay = overlay
        preferred_image = (
            artifacts.get("detection_overlay_png")
            or artifacts.get("segment_overlay_png")
            or (
                artifacts.get("sam_rgb_masks_overlay_png")
                if isinstance(artifacts.get("sam_rgb_masks_overlay_png"), str)
                else None
            )
            or (
                artifacts.get("sam_rgb_overlay_png")
                if isinstance(artifacts.get("sam_rgb_overlay_png"), str)
                else None
            )
            or sam_rgb_overlay
            or thermal_from_out
        )

        cards.append({
            "frame_id": frame.get("frame_id"),
            "status": frame.get("status"),
            "detection_count": len(detections),
            "top_severity": round(float(top), 4),
            "profile": frame.get("profile"),
            "detection_overlay_png": artifacts.get("detection_overlay_png"),
            "segment_overlay_png": artifacts.get("segment_overlay_png"),
            "thermal_path": thermal_from_out,
            "preferred_image": preferred_image,
            "rgb_path": rgb_from_out,
            "sam_rgb_q1": sam_rgb_q1,
            "sam_rgb_overlay_png": sam_rgb_overlay,
        })
    return cards


def _sorted_detections(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Detections ordered by descending severity for summary display."""
    return sorted(
        _iter_detections(manifest),
        key=lambda d: float(d.get("severity_score") or 0),
        reverse=True,
    )


def _review_frames(
    manifest: dict[str, Any], out_dir: Path, detections: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Frames ordered for browse-first review, with preview paths and counts."""
    input_dir_str = manifest.get("input_dir", "")
    input_dir = Path(input_dir_str) if input_dir_str else None
    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for det in detections:
        frame_id = det.get("frame_id")
        if frame_id is not None:
            by_frame[str(frame_id)].append(det)

    frames: list[dict[str, Any]] = []
    for frame in manifest.get("frames", []):
        frame_id = frame.get("frame_id")
        if frame_id is None:
            continue
        artifacts = frame.get("artifacts") or {}
        frame_detections = by_frame.get(str(frame_id), [])
        thermal_from_out = _copy_report_thermal(input_dir, out_dir, frame)
        preview = (
            artifacts.get("detection_overlay_png")
            or artifacts.get("segment_overlay_png")
            or thermal_from_out
        )
        frames.append({
            "frame_id": frame_id,
            "status": frame.get("status"),
            "profile": frame.get("profile") or {},
            "preview_image": preview,
            "rgb_path": _copy_report_rgb(input_dir, out_dir, frame),
            "thermal_path": thermal_from_out,
            "detection_count": len(frame_detections),
            "top_severity": round(
                max((float(det.get("severity_score") or 0.0) for det in frame_detections), default=0.0),
                4,
            ),
        })
    frames.sort(
        key=lambda row: (
            -int(bool(row["detection_count"])),
            -float(row["top_severity"]),
            row["frame_id"],
        )
    )
    return frames


def _warning_rows(
    manifest: dict[str, Any], cards: list[dict[str, Any]], out_dir: Path
) -> list[dict[str, Any]]:
    """Collapse warning records to one row per frame for report display."""
    input_dir_str = manifest.get("input_dir", "")
    input_dir = Path(input_dir_str) if input_dir_str else None
    frames_by_id = {
        frame.get("frame_id"): frame
        for frame in manifest.get("frames", [])
        if frame.get("frame_id") is not None
    }
    cards_by_id = {
        card.get("frame_id"): card
        for card in cards
        if card.get("frame_id") is not None
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for warning in manifest.get("warnings", []):
        frame_id = warning.get("frame_id")
        if frame_id is None:
            continue
        grouped[str(frame_id)].append(warning)

    def _grade_rank(grade: str) -> int:
        return {"poor": 3, "fair": 2, "good": 1}.get(grade, 0)

    rows: list[dict[str, Any]] = []
    for frame_id, frame_warnings in grouped.items():
        frame = frames_by_id.get(frame_id, {})
        card = cards_by_id.get(frame_id, {})
        thermal_copy = card.get("thermal_path") or _copy_report_thermal(input_dir, out_dir, frame)
        profile = frame.get("profile") or {}
        grade = str(profile.get("worst_grade") or frame_warnings[0].get("grade") or "poor")
        rows.append({
            "frame_id": frame_id,
            "warning_count": len(frame_warnings),
            "grade": grade,
            "stages": ", ".join(sorted({str(w.get("stage", "unknown")) for w in frame_warnings})),
            "metrics": ", ".join(
                sorted({str(w.get("metric", "unknown")) for w in frame_warnings if w.get("metric")})
            ),
            "messages": [str(w.get("message", "")) for w in frame_warnings if w.get("message")],
            "preview_image": card.get("preferred_image") or thermal_copy,
            "image_href": card.get("preferred_image") or thermal_copy,
            "rgb_path": card.get("rgb_path"),
            "readable": bool(profile.get("readable", frame.get("status") != "skipped")),
            "_sort_grade": _grade_rank(grade),
        })

    rows.sort(
        key=lambda row: (
            -int(not row["readable"]),
            -int(row["_sort_grade"]),
            -int(row["warning_count"]),
            row["frame_id"],
        )
    )
    for row in rows:
        row.pop("_sort_grade", None)
    return rows


def write_detections_json(manifest: dict[str, Any], out_dir: Path, json_name: str) -> Path:
    """Write per-detection JSON (flat list); returns its path."""
    detections = _iter_detections(manifest)
    path = out_dir / json_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(detections, indent=2) + "\n", encoding="utf-8")
    return path


def write_html_report(manifest: dict[str, Any], out_dir: Path, report_name: str) -> Path:
    """Render the static HTML report; returns its path."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html.j2")
    cards_all = _frame_cards(manifest, out_dir)
    warning_rows_all = _warning_rows(manifest, cards_all, out_dir)
    detections_all = _sorted_detections(manifest)
    output = manifest.get("config", {}).get("output", {})
    html = template.render(
        manifest=manifest,
        counts=manifest.get("counts", {}),
        warnings=manifest.get("warnings", []),
        warning_rows=warning_rows_all[:_REPORT_WARNING_LIMIT],
        warning_rows_all=warning_rows_all,
        warning_rows_total=len(warning_rows_all),
        cards=cards_all[:_REPORT_CARD_LIMIT],
        cards_total=len(cards_all),
        detections=detections_all[:_REPORT_DETECTION_LIMIT],
        detections_total=len(detections_all),
        report_warning_limit=_REPORT_WARNING_LIMIT,
        report_card_limit=_REPORT_CARD_LIMIT,
        report_detection_limit=_REPORT_DETECTION_LIMIT,
        manifest_name=output.get("manifest_name", "run.json"),
        detections_json_name=output.get("detections_name", "detections.json"),
        detections_csv_name=output.get("csv_name", "detections.csv"),
    )
    path = out_dir / report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_anomaly_review_html(manifest: dict[str, Any], out_dir: Path, review_name: str) -> Path:
    """Render the full browse-first anomaly review page."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("anomaly_review.html.j2")
    detections = _sorted_detections(manifest)
    frames = _review_frames(manifest, out_dir, detections)
    output = manifest.get("config", {}).get("output", {})
    html = template.render(
        manifest=manifest,
        counts=manifest.get("counts", {}),
        frames=frames,
        detections=detections,
        manifest_name=output.get("manifest_name", "run.json"),
        detections_json_name=output.get("detections_name", "detections.json"),
        detections_csv_name=output.get("csv_name", "detections.csv"),
        report_name=output.get("report_name", "report.html"),
    )
    path = out_dir / review_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_outputs(
    manifest: dict[str, Any], out_dir: Path, config: dict[str, Any]
) -> dict[str, Path]:
    """Write both the CSV and the HTML report; return their paths."""
    out = config["output"]
    return {
        "csv": write_csv(manifest, out_dir, out["csv_name"]),
        "detections_json": write_detections_json(manifest, out_dir, out["detections_name"]),
        "report": write_html_report(manifest, out_dir, out["report_name"]),
        "review": write_anomaly_review_html(manifest, out_dir, out["review_name"]),
    }


def write_demo_html(demo: dict[str, Any], out_dir: Path, report_name: str, trace_name: str) -> Path:
    """Render the single-image pipeline demo HTML page."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("demo.html.j2")
    html = template.render(demo=demo, trace_name=trace_name)
    path = out_dir / report_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_comparison_html(comparison: dict[str, Any], out_dir: Path) -> Path:
    """Render the method-comparison HTML report; returns its path."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("compare.html.j2")
    html = template.render(
        scorecard=comparison.get("scorecard", []),
        agreement=comparison.get("pairwise_agreement", {}),
        runs_dir=comparison.get("runs_dir", ""),
        created_utc=comparison.get("created_utc", ""),
    )
    path = out_dir / "comparison.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_q1_comparison_html(comparison: dict[str, Any], out_dir: Path) -> Path:
    """Render the SAM-on-RGB Q1 prompt-comparison HTML report."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("q1_compare.html.j2")
    html = template.render(
        comparison=comparison,
        summary=comparison.get("summary", []),
        frames=comparison.get("frames", []),
        runs_dir=comparison.get("runs_dir", ""),
        created_utc=comparison.get("created_utc", ""),
    )
    path = out_dir / "q1-comparison.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
