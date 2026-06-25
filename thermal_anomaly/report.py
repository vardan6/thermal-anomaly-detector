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
import os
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

        # rgb_path in the manifest is relative to input_dir; make it relative to
        # out_dir so the browser can resolve it regardless of where the report lives.
        rgb_rel = frame.get("rgb_path")
        rgb_from_out: str | None = None
        if rgb_rel and input_dir:
            try:
                rgb_abs = input_dir / rgb_rel
                rgb_from_out = os.path.relpath(rgb_abs, out_dir).replace("\\", "/")
            except ValueError:
                pass  # cross-drive on Windows — skip the RGB link

        cards.append({
            "frame_id": frame.get("frame_id"),
            "status": frame.get("status"),
            "detection_count": len(detections),
            "top_severity": round(float(top), 4),
            "profile": frame.get("profile"),
            "detection_overlay_png": artifacts.get("detection_overlay_png"),
            "segment_overlay_png": artifacts.get("segment_overlay_png"),
            "rgb_path": rgb_from_out,
        })
    return cards


def _sorted_detections(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Detections ordered by descending severity for summary display."""
    return sorted(
        _iter_detections(manifest),
        key=lambda d: float(d.get("severity_score") or 0),
        reverse=True,
    )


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
    detections_all = _sorted_detections(manifest)
    output = manifest.get("config", {}).get("output", {})
    html = template.render(
        manifest=manifest,
        counts=manifest.get("counts", {}),
        warnings=manifest.get("warnings", []),
        cards=cards_all[:_REPORT_CARD_LIMIT],
        cards_total=len(cards_all),
        detections=detections_all[:_REPORT_DETECTION_LIMIT],
        detections_total=len(detections_all),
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


def write_outputs(
    manifest: dict[str, Any], out_dir: Path, config: dict[str, Any]
) -> dict[str, Path]:
    """Write both the CSV and the HTML report; return their paths."""
    out = config["output"]
    return {
        "csv": write_csv(manifest, out_dir, out["csv_name"]),
        "detections_json": write_detections_json(manifest, out_dir, out["detections_name"]),
        "report": write_html_report(manifest, out_dir, out["report_name"]),
    }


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
