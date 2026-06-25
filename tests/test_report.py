"""Tests for the report stage (S6): per-detection CSV + static HTML report,
rendered purely from the manifest object."""

from __future__ import annotations

import csv

from thermal_anomaly.config import load_config
from thermal_anomaly.report import write_csv, write_detections_json, write_html_report, write_outputs


def _detection(det_id: str, bucket: str, score: float) -> dict:
    return {
        "detection_id": det_id,
        "frame_id": "t/0001",
        "module_id": "m000",
        "bbox_px": [1, 2, 3, 4],
        "bbox_norm": [0.01, 0.02, 0.03, 0.04],
        "area_px": 12,
        "polarity": "hot",
        "extent": "hot-spot",
        "severity_score": score,
        "severity_bucket": bucket,
        "severity_axes": {"intensity": 2.0, "extent": 0.5},
        "rgb_tag": "thermal_only",
        "rgb_paired": False,
        "maps_to": "Single hotspot (IEC: cell hotspot)",
        "maps_to_heuristic": True,
        "channel_scores": {"zscore": 4.0, "white_tophat": 0.3},
        "channel_hits": {"zscore": True, "white_tophat": False},
        "low_confidence_taxonomy": False,
    }


def _manifest() -> dict:
    return {
        "run_id": "run_20260624_000000_abc123",
        "schema_version": 4,
        "tool_version": "0.1.0",
        "created_utc": "2026-06-24T00:00:00+00:00",
        "input_dir": "/data/92",
        "status": "ok",
        "config": {
            "output": {
                "manifest_name": "run.json",
                "csv_name": "detections.csv",
                "detections_name": "detections.json",
            }
        },
        "counts": {
            "frames": 2, "rgb_paired": 0, "skipped": 0,
            "degraded_segmentation": 0, "quality_flagged": 1,
            "detections": 2, "frames_with_detections": 1,
        },
        "warnings": [
            {"frame_id": "t/0002", "stage": "profile", "metric": "sharpness",
             "grade": "poor", "message": "sharpness graded poor (3.0)"}
        ],
        "frames": [
            {
                "frame_id": "t/0001", "status": "ok",
                "profile": {"readable": True, "worst_grade": "good"},
                "artifacts": {
                    "detection_overlay_png": "score/t__0001_detections.png",
                    "segment_overlay_png": "segment/t__0001_modules.png",
                },
                "detections": [
                    _detection("t__0001/m000/d00", "high", 0.9),
                    _detection("t__0001/m000/d01", "low", 0.1),
                ],
            },
            {
                "frame_id": "t/0002", "status": "ok",
                "profile": {"readable": True, "worst_grade": "poor"},
                "detections": [],
            },
        ],
    }


def test_write_csv_has_header_rows_and_flattened_columns(tmp_path):
    path = write_csv(_manifest(), tmp_path, "detections.csv")

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    header = rows[0].keys()
    assert "detection_id" in header
    assert "severity_axes.intensity" in header
    assert "channel_scores.zscore" in header
    assert "channel_hits.white_tophat" in header
    assert rows[0]["bbox_px"] == "1;2;3;4"  # list flattened, not python repr
    assert rows[0]["severity_bucket"] == "high"


def test_write_detections_json_is_list_with_all_records(tmp_path):
    import json

    path = write_detections_json(_manifest(), tmp_path, "detections.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["detection_id"] == "t__0001/m000/d00"
    assert "bbox_px" in data[0]
    assert "bbox_norm" in data[0]


def test_write_html_report_is_self_contained_and_renders_data(tmp_path):
    path = write_html_report(_manifest(), tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in html
    assert "run_20260624_000000_abc123" in html
    assert "score/t__0001_detections.png" in html  # overlay card link
    assert "Single hotspot (IEC: cell hotspot)" in html  # detection row
    assert "sharpness graded poor" in html  # warning surfaced
    assert 'href="run.json"' in html
    assert 'href="detections.csv"' in html
    assert 'href="detections.json"' in html


def test_write_html_report_caps_large_card_and_detection_sections(tmp_path):
    manifest = _manifest()
    manifest["frames"] = []
    for idx in range(30):
        frame_id = f"t/{idx:04d}"
        manifest["frames"].append({
            "frame_id": frame_id,
            "status": "ok",
            "profile": {"readable": True, "worst_grade": "good"},
            "artifacts": {"detection_overlay_png": f"score/{idx:04d}.png"},
            "detections": [_detection(f"{idx:04d}/m000/d00", "high", float(1000 - idx))],
        })
    for idx in range(600):
        manifest["frames"][idx % 30]["detections"].append(
            _detection(f"extra/{idx:04d}", "low", float(idx))
        )
    manifest["counts"]["frames"] = len(manifest["frames"])
    manifest["counts"]["detections"] = sum(len(f["detections"]) for f in manifest["frames"])

    path = write_html_report(manifest, tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert html.count('class="card"') == 24
    assert html.count('<tr>') == 501  # header + capped rows
    assert "Showing first 24 frame cards." in html
    assert "Showing top 500 detections by severity score." in html


def test_write_outputs_uses_config_names(tmp_path):
    config = load_config()
    outputs = write_outputs(_manifest(), tmp_path, config)

    assert outputs["csv"].name == config["output"]["csv_name"]
    assert outputs["detections_json"].name == config["output"]["detections_name"]
    assert outputs["report"].name == config["output"]["report_name"]
    assert outputs["csv"].exists() and outputs["detections_json"].exists() and outputs["report"].exists()
