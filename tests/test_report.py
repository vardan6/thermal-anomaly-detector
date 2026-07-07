"""Tests for the report stage (S6): per-detection CSV + static HTML report,
rendered purely from the manifest object."""

from __future__ import annotations

import csv
from pathlib import Path

from thermal_anomaly.config import load_config
from thermal_anomaly.report import (
    write_anomaly_review_html,
    write_csv,
    write_detections_json,
    write_html_report,
    write_outputs,
)
from thermal_anomaly.trace_explain import sam_rgb_masks_artifact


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
        "location_scope": "panel_only",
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
                "report_name": "report.html",
                "review_name": "anomaly-review.html",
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
                "thermal_path": "thermal/0001.png",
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
                "thermal_path": "thermal/0002.png",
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
    assert "location_scope" in header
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
    manifest = _manifest()
    input_dir = tmp_path / "input"
    rgb_dir = input_dir / "rgb"
    thermal_dir = input_dir / "thermal"
    rgb_dir.mkdir(parents=True)
    thermal_dir.mkdir(parents=True)
    (rgb_dir / "0001.jpg").write_bytes(b"rgb")
    (thermal_dir / "0001.png").write_bytes(b"thermal-1")
    (thermal_dir / "0002.png").write_bytes(b"thermal-2")
    manifest["input_dir"] = str(input_dir)
    manifest["frames"][0]["rgb_path"] = "rgb/0001.jpg"

    path = write_html_report(manifest, tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in html
    assert "run_20260624_000000_abc123" in html
    assert "score/t__0001_detections.png" in html  # overlay card link
    assert "report_assets/rgb/t__0001.jpg" in html
    assert "../input/" not in html
    assert "Location scope" in html
    assert "panel_only" in html
    assert "Single hotspot (IEC: cell hotspot)" in html  # detection row
    assert "sharpness graded poor" in html  # warning surfaced
    assert 'href="report_assets/thermal/t__0002.png"' in html
    assert 'href="run.json"' in html
    assert 'href="detections.csv"' in html
    assert 'href="detections.json"' in html
    assert (tmp_path / Path("report_assets/rgb/t__0001.jpg")).read_bytes() == b"rgb"
    assert (tmp_path / Path("report_assets/thermal/t__0002.png")).read_bytes() == b"thermal-2"


def test_write_html_report_caps_large_card_and_detection_sections(tmp_path):
    manifest = _manifest()
    manifest["frames"] = []
    for idx in range(30):
        frame_id = f"t/{idx:04d}"
        manifest["frames"].append({
            "frame_id": frame_id,
            "status": "ok",
            "thermal_path": f"thermal/{idx:04d}.png",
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
    assert html.count('data-location-scope=') == 500
    assert "Showing first 24 frame cards." in html
    assert "Showing top 500 detections by severity score." in html


def test_write_html_report_renders_scope_filter_and_scope_rows(tmp_path):
    manifest = _manifest()
    manifest["frames"][0]["detections"][1]["location_scope"] = "outside_panel_scope"

    path = write_html_report(manifest, tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert 'id="scope-filter"' in html
    assert 'data-location-scope="panel_only"' in html
    assert 'data-location-scope="outside_panel_scope"' in html


def test_write_html_report_describes_sam_rgb_q1_artifact(tmp_path):
    manifest = _manifest()
    manifest["frames"][0]["artifacts"]["sam_rgb_masks"] = sam_rgb_masks_artifact(
        frame_id="t/0001",
        backend="sam3",
        prompt="photovoltaic module",
        notes=["synthetic artifact"],
        mask_area_fractions=[0.08, 0.11, 0.13],
        quad_plausible=[True, True, False],
        overlay_png="segment/t__0001_sam_rgb_masks.png",
    )
    manifest["frames"][0]["artifacts"].pop("detection_overlay_png")
    manifest["frames"][0]["artifacts"].pop("segment_overlay_png")

    path = write_html_report(manifest, tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert "segment/t__0001_sam_rgb_masks.png" in html
    assert "SAM RGB Q1" in html
    assert "3 mask(s)" in html
    assert "quad pass" in html
    assert "IoU null" in html
    assert "sam3" in html
    assert "photovoltaic module" in html


def test_write_q1_comparison_html_renders_prompt_summary(tmp_path):
    from thermal_anomaly.report import write_q1_comparison_html

    comparison = {
        "created_utc": "2026-07-03T00:00:00+00:00",
        "runs_dir": str(tmp_path / "runs"),
        "summary": [
            {
                "prompt": "solar panel",
                "frame_count": 5,
                "record_count": 5,
                "mean_mask_count": 2.4,
                "mean_quad_pass_percent": 95.0,
                "mean_area_fraction_median": 0.12,
            }
        ],
        "frames": [
            {
                "run": "solar-panel",
                "frame_id": "t/0001",
                "prompt": "solar panel",
                "backend": "checkpoints/sam3.pt",
                "mask_count": 2,
                "area_fraction_median": 0.12,
                "area_fraction_spread": 0.02,
                "quad_pass_percent": 100.0,
                "overlay_png": "segment/t__0001_modules.png",
                "sam_rgb_masks_json": "segment/t__0001_sam_rgb_masks.json",
            }
        ],
    }

    path = write_q1_comparison_html(comparison, tmp_path)
    html = path.read_text(encoding="utf-8")

    assert "SAM RGB Q1 Prompt Comparison" in html
    assert "solar panel" in html
    assert "q1-comparison.json" in html
    assert "solar-panel/segment/t__0001_modules.png" in html
    assert "solar-panel/segment/t__0001_sam_rgb_masks.json" in html


def test_write_anomaly_review_html_renders_full_browse_page(tmp_path):
    manifest = _manifest()
    input_dir = tmp_path / "input"
    rgb_dir = input_dir / "rgb"
    thermal_dir = input_dir / "thermal"
    rgb_dir.mkdir(parents=True)
    thermal_dir.mkdir(parents=True)
    (rgb_dir / "0001.jpg").write_bytes(b"rgb")
    (thermal_dir / "0001.png").write_bytes(b"thermal-1")
    (thermal_dir / "0002.png").write_bytes(b"thermal-2")
    manifest["input_dir"] = str(input_dir)
    manifest["frames"][0]["rgb_path"] = "rgb/0001.jpg"
    manifest["frames"][0]["detections"][1]["location_scope"] = "outside_panel_scope"

    path = write_anomaly_review_html(manifest, tmp_path, "anomaly-review.html")
    html = path.read_text(encoding="utf-8")

    assert "Browse anomalies by frame first" in html
    assert 'href="report.html"' in html
    assert 'href="run.json"' in html
    assert 'href="detections.csv"' in html
    assert 'href="detections.json"' in html
    assert 'data-frame-id="t/0001"' in html
    assert 'data-detection-id="t__0001/m000/d00"' in html
    assert 'id="selected-detection"' in html
    assert 'id="prev-detection"' in html
    assert 'id="next-detection"' in html
    assert 'id="copy-deeplink"' in html
    assert 'id="visible-frames-pill"' in html
    assert 'id="visible-detections-pill"' in html
    assert 'id="frame-match-pill"' in html
    assert 'id="table-empty"' in html
    assert "Use <code>J</code>/<code>K</code> or arrow keys to move anomaly-by-anomaly." in html
    assert 'data-row-deeplink="#frame=t/0001&detection=t__0001/m000/d00"' in html
    assert "const detectionDetails =" in html
    assert "window.addEventListener('keydown', (event) => {" in html
    assert "updateFlowSummary();" in html
    assert "window.addEventListener('hashchange', applyHashSelection);" in html
    assert 'data-location-scope="outside_panel_scope"' in html
    assert "report_assets/rgb/t__0001.jpg" in html
    assert "score/t__0001_detections.png" in html
    assert (tmp_path / Path("report_assets/thermal/t__0002.png")).read_bytes() == b"thermal-2"


def test_write_html_report_shows_worst_five_warning_frames_and_full_table(tmp_path):
    manifest = _manifest()
    input_dir = tmp_path / "input"
    thermal_dir = input_dir / "thermal"
    thermal_dir.mkdir(parents=True)
    manifest["input_dir"] = str(input_dir)
    manifest["warnings"] = []
    manifest["frames"] = []
    for idx in range(6):
        frame_id = f"t/{idx:04d}"
        (thermal_dir / f"{idx:04d}.png").write_bytes(f"thermal-{idx}".encode())
        manifest["frames"].append({
            "frame_id": frame_id,
            "status": "ok",
            "thermal_path": f"thermal/{idx:04d}.png",
            "profile": {"readable": True, "worst_grade": "poor"},
            "detections": [],
        })
        manifest["warnings"].extend([
            {
                "frame_id": frame_id,
                "stage": "profile",
                "metric": "sharpness",
                "grade": "poor",
                "message": f"sharpness graded poor ({idx})",
            },
            {
                "frame_id": frame_id,
                "stage": "profile",
                "metric": "contrast",
                "grade": "poor",
                "message": f"contrast graded poor ({idx})",
            },
        ])

    path = write_html_report(manifest, tmp_path, "report.html")
    html = path.read_text(encoding="utf-8")

    assert "Showing worst 5 warning frames." in html
    assert "Show full warning table" in html
    assert html.count('class="warn-thumb"') == 5
    assert html.count('href="report_assets/thermal/') >= 6


def test_write_outputs_uses_config_names(tmp_path):
    config = load_config()
    outputs = write_outputs(_manifest(), tmp_path, config)

    assert outputs["csv"].name == config["output"]["csv_name"]
    assert outputs["detections_json"].name == config["output"]["detections_name"]
    assert outputs["report"].name == config["output"]["report_name"]
    assert outputs["review"].name == config["output"]["review_name"]
    assert (
        outputs["csv"].exists()
        and outputs["detections_json"].exists()
        and outputs["report"].exists()
        and outputs["review"].exists()
    )
