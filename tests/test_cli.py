"""Tests for CLI fatal-error handling, bakeoff orchestration, and pipeline demo."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from thermal_anomaly.cli import (
    BAKEOFF_INJECT_PRESETS,
    BAKEOFF_LABEL,
    BAKEOFF_METHODS,
    DEFAULT_VARIANT_ID,
    Variant,
    _print_variant_summary,
    main,
)


def _write_demo_frame(path: Path) -> None:
    image = np.full((64, 80), 35, dtype=np.uint8)
    image[20:40, 28:52] = 150
    image[28:34, 36:44] = 240
    assert cv2.imwrite(str(path), image)


def test_bad_input_dir_exits_cleanly(tmp_path, capsys):
    rc = main(["run", "--input", str(tmp_path / "nonexistent")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_input_is_file_not_dir_exits_cleanly(tmp_path, capsys):
    f = tmp_path / "frame.png"
    f.write_bytes(b"")
    rc = main(["run", "--input", str(f)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_path_not_found_exits_cleanly(tmp_path, capsys):
    rc = main(["run", "--input", str(tmp_path), "--config", str(tmp_path / "no.json")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_bad_json_exits_cleanly(tmp_path, capsys):
    cfg = tmp_path / "bad.json"
    cfg.write_text("{not valid json", encoding="utf-8")
    rc = main(["run", "--input", str(tmp_path), "--config", str(cfg)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_schema_violation_exits_cleanly(tmp_path, capsys):
    cfg = tmp_path / "bad_schema.json"
    cfg.write_text(json.dumps({"loader": {"thermal_extensions": 999}}), encoding="utf-8")
    rc = main(["run", "--input", str(tmp_path), "--config", str(cfg)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_print_variant_summary_lists_named_output_artifacts(capsys, tmp_path):
    variant = Variant("baseline", ["thermal"], tmp_path / "outputs")
    manifest_path = variant.out_dir / "run.json"
    outputs = {
        "detections_json": variant.out_dir / "detections.json",
        "csv": variant.out_dir / "detections.csv",
        "report": variant.out_dir / "report.html",
        "review": variant.out_dir / "anomaly-review.html",
    }
    manifest = {
        "run_id": "run-123",
        "counts": {
            "frames": 8,
            "rgb_paired": 3,
            "skipped": 1,
            "degraded_segmentation": 2,
            "quality_flagged": 4,
            "detections": 6,
            "frames_with_detections": 2,
        },
        "warnings": [{"kind": "quality_flag"}],
    }

    _print_variant_summary(
        variant,
        manifest,
        Path("/data/site-A"),
        sample_count=6,
        outputs=outputs,
        manifest_path=manifest_path,
    )

    out = capsys.readouterr().out
    artifact_lines = [
        line for line in out.splitlines()
        if line.startswith("    ") and "output artifacts:" not in line
    ]
    assert "output artifacts:" in out
    assert "run manifest (full per-frame results)" in out and str(manifest_path) in out
    assert "detections JSON (flat machine-readable list)" in out and str(outputs["detections_json"]) in out
    assert "detections CSV (spreadsheet-friendly rows)" in out and str(outputs["csv"]) in out
    assert "HTML report (self-contained review page)" in out and str(outputs["report"]) in out
    assert "Anomaly review (full browse-first page)" in out and str(outputs["review"]) in out
    assert "preprocess/ (faithful + CLAHE debug PNGs, first 6 frame(s))" in out and str(variant.out_dir / "preprocess") in out
    assert "segment/ (module segmentation overlays, first 6 frame(s))" in out and str(variant.out_dir / "segment") in out
    assert "score/ (detection overlays with candidate boxes, first 6 frame(s))" in out and str(variant.out_dir / "score") in out
    colon_columns = {line.index(":") for line in artifact_lines}
    assert len(colon_columns) == 1


def test_bakeoff_orchestrates_run_compare_and_injects(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    out_root = tmp_path / "outputs"
    calls = []

    def fake_run(args):
        calls.append(("run", args))
        return 0

    def fake_compare(args):
        calls.append(("compare", args))
        return 0

    def fake_inject(args):
        calls.append(("inject", args))
        return 0

    monkeypatch.setattr("thermal_anomaly.cli._run", fake_run)
    monkeypatch.setattr("thermal_anomaly.cli._compare", fake_compare)
    monkeypatch.setattr("thermal_anomaly.cli._inject", fake_inject)

    rc = main(["bakeoff", "--input", str(corpus), "--out", str(out_root)])

    assert rc == 0
    assert calls[0][0] == "run"
    run_args = calls[0][1]
    assert run_args.input == corpus
    assert run_args.out == out_root
    assert run_args.label == BAKEOFF_LABEL
    assert run_args.methods == ",".join(BAKEOFF_METHODS)

    assert calls[1][0] == "compare"
    compare_args = calls[1][1]
    assert compare_args.runs == out_root / BAKEOFF_LABEL
    assert compare_args.out == out_root / BAKEOFF_LABEL

    inject_calls = [args for name, args in calls if name == "inject"]
    assert len(inject_calls) == len(BAKEOFF_INJECT_PRESETS)
    assert [args.out.name for args in inject_calls] == [variant for variant, _ in BAKEOFF_INJECT_PRESETS]
    assert [Path(args.config).name for args in inject_calls] == [preset for _, preset in BAKEOFF_INJECT_PRESETS]


def test_bakeoff_resumes_by_skipping_existing_artifacts(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    out_root = tmp_path / "outputs"
    core_dir = out_root / BAKEOFF_LABEL
    for variant_id in [*BAKEOFF_METHODS, DEFAULT_VARIANT_ID]:
        manifest = core_dir / variant_id / "run.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n", encoding="utf-8")
    (core_dir / "comparison.json").write_text("{}\n", encoding="utf-8")
    for variant_id, _ in BAKEOFF_INJECT_PRESETS[:-1]:
        curve = out_root / "inject" / variant_id / "sensitivity_curve.json"
        curve.parent.mkdir(parents=True, exist_ok=True)
        curve.write_text("{}\n", encoding="utf-8")

    calls = []
    monkeypatch.setattr("thermal_anomaly.cli._run", lambda args: calls.append(("run", args)) or 0)
    monkeypatch.setattr("thermal_anomaly.cli._compare", lambda args: calls.append(("compare", args)) or 0)
    monkeypatch.setattr("thermal_anomaly.cli._inject", lambda args: calls.append(("inject", args)) or 0)

    rc = main(["bakeoff", "--input", str(corpus), "--out", str(out_root)])

    assert rc == 0
    assert all(name != "run" for name, _ in calls)
    assert all(name != "compare" for name, _ in calls)
    assert [(name, args.out.name) for name, args in calls] == [("inject", "patchcore")]


def test_bakeoff_force_reruns_even_when_artifacts_exist(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    out_root = tmp_path / "outputs"
    core_dir = out_root / BAKEOFF_LABEL
    for variant_id in [*BAKEOFF_METHODS, DEFAULT_VARIANT_ID]:
        manifest = core_dir / variant_id / "run.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n", encoding="utf-8")
    (core_dir / "comparison.json").write_text("{}\n", encoding="utf-8")
    for variant_id, _ in BAKEOFF_INJECT_PRESETS:
        curve = out_root / "inject" / variant_id / "sensitivity_curve.json"
        curve.parent.mkdir(parents=True, exist_ok=True)
        curve.write_text("{}\n", encoding="utf-8")

    calls = []
    monkeypatch.setattr("thermal_anomaly.cli._run", lambda args: calls.append(("run", args)) or 0)
    monkeypatch.setattr("thermal_anomaly.cli._compare", lambda args: calls.append(("compare", args)) or 0)
    monkeypatch.setattr("thermal_anomaly.cli._inject", lambda args: calls.append(("inject", args)) or 0)

    rc = main(["bakeoff", "--input", str(corpus), "--out", str(out_root), "--force"])

    assert rc == 0
    assert [name for name, _ in calls].count("run") == 1
    assert [name for name, _ in calls].count("compare") == 1
    assert [name for name, _ in calls].count("inject") == len(BAKEOFF_INJECT_PRESETS)


def test_pipeline_demo_writes_trace_and_html(tmp_path):
    thermal = tmp_path / "frame.png"
    _write_demo_frame(thermal)

    out_dir = tmp_path / "demo-out"
    rc = main(["pipeline-demo", "--input", str(thermal), "--out", str(out_dir)])

    assert rc == 0
    trace_path = out_dir / "trace.json"
    html_path = out_dir / "pipeline-demo.html"
    assert trace_path.is_file()
    assert html_path.is_file()

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    steps = [(entry["stage"], entry["step_id"]) for entry in trace["trace"]]
    assert trace["frame"]["frame_id"] == "frame"
    assert ("segment", "backend_intensity_band") in steps
    assert ("segment", "backend_geometric") in steps
    assert ("segment", "segment_frame") in steps
    assert ("score", "channel_zscore") in steps
    assert ("score", "channel_white_tophat") in steps
    assert ("score", "channel_otsu") in steps
    assert ("score", "score_frame") in steps
    assert trace["trace"][1]["step_id"] == "decode_gray"
    assert trace["trace"][1]["artifacts"]["decoded_gray"].endswith(".png")
    # The preprocess summary belongs at the end of the preprocess block, before
    # any segment/score step appears.
    step_ids = [step_id for _, step_id in steps]
    assert step_ids.index("preprocess_frame") < step_ids.index("segment_frame")
    assert step_ids.index("preprocess_frame") < step_ids.index("score_frame")
    pre_entry = next(e for e in trace["trace"] if e["step_id"] == "preprocess_frame")
    assert pre_entry["artifacts"]["faithful_png"].endswith(".png")
    assert pre_entry["artifacts"]["clahe_png"].endswith(".png")
    seg_entry = next(entry for entry in trace["trace"] if entry["step_id"] == "segment_frame")
    score_entry = next(entry for entry in trace["trace"] if entry["step_id"] == "score_frame")
    assert seg_entry["artifacts"]["fused_backend_mask"].endswith(".png")
    assert seg_entry["artifacts"]["panel_mask"].endswith(".png")
    assert seg_entry["artifacts"]["segment_overlay_png"].endswith(".png")
    assert score_entry["artifacts"]["candidate_mask"].endswith(".png")
    assert score_entry["artifacts"]["fused_score_map"].endswith(".png")
    assert score_entry["artifacts"]["detection_overlay_png"].endswith(".png")
    # The quad/polygon panel-geometry steps (3.5-3.7) are first-class: they run
    # by default, no opt-in flag required.
    assert ("geometry", "geometry_extract_components") in steps
    assert ("geometry", "geometry_fit_quads") in steps
    assert ("geometry", "geometry_rectify_quads") in steps
    assert trace["quad_prototype"] is not None
    assert (out_dir / "quad-prototype.json").is_file()
    assert "trace.json" in html_path.read_text(encoding="utf-8")


def test_pipeline_demo_no_geometry_opts_out(tmp_path):
    thermal = tmp_path / "frame.png"
    _write_demo_frame(thermal)

    out_dir = tmp_path / "demo-out"
    rc = main(["pipeline-demo", "--input", str(thermal), "--out", str(out_dir), "--no-geometry"])

    assert rc == 0
    trace = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
    steps = [(entry["stage"], entry["step_id"]) for entry in trace["trace"]]
    assert not any(stage == "geometry" for stage, _ in steps)
    assert trace["quad_prototype"] is None
    assert not (out_dir / "quad-prototype.json").is_file()


def test_pipeline_demo_can_append_quad_prototype_trace(tmp_path):
    thermal = tmp_path / "frame.png"
    _write_demo_frame(thermal)

    out_dir = tmp_path / "demo-out"
    # --with-quad-prototype is now a deprecated no-op (geometry runs by default).
    rc = main(
        [
            "pipeline-demo",
            "--input",
            str(thermal),
            "--out",
            str(out_dir),
            "--with-quad-prototype",
        ]
    )

    assert rc == 0
    trace = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
    steps = [(entry["stage"], entry["step_id"]) for entry in trace["trace"]]
    assert ("geometry", "geometry_extract_components") in steps
    assert ("geometry", "geometry_fit_quads") in steps
    assert ("geometry", "geometry_rectify_quads") in steps
    assert trace["quad_prototype"] is not None
    assert (out_dir / "quad-prototype.json").is_file()

    fit_entry = next(entry for entry in trace["trace"] if entry["step_id"] == "geometry_fit_quads")
    rectify_entry = next(entry for entry in trace["trace"] if entry["step_id"] == "geometry_rectify_quads")
    assert fit_entry["artifacts"]["best_overlay_png"].endswith(".png")
    assert fit_entry["artifacts"]["min_area_rect_overlay_png"].endswith(".png")
    assert fit_entry["artifacts"]["approx_poly_dp_overlay_png"].endswith(".png")
    if trace["quad_prototype"]["rectified_components"]:
        assert rectify_entry["artifacts"]["rectified_clahe_png"].endswith(".png")
        assert rectify_entry["artifacts"]["rectified_mask_png"].endswith(".png")


def test_pipeline_demo_methods_fan_out_variants(tmp_path):
    thermal = tmp_path / "frame.png"
    _write_demo_frame(thermal)

    out_dir = tmp_path / "demo-out"
    rc = main(
        [
            "pipeline-demo",
            "--input",
            str(thermal),
            "--out",
            str(out_dir),
            "--methods",
            "zscore,white_tophat",
        ]
    )

    assert rc == 0
    assert (out_dir / "zscore" / "trace.json").is_file()
    assert (out_dir / "white_tophat" / "trace.json").is_file()
    assert (out_dir / "default" / "trace.json").is_file()

    zscore = json.loads((out_dir / "zscore" / "trace.json").read_text(encoding="utf-8"))
    white_tophat = json.loads((out_dir / "white_tophat" / "trace.json").read_text(encoding="utf-8"))
    default = json.loads((out_dir / "default" / "trace.json").read_text(encoding="utf-8"))
    assert len({zscore["config_hash"], white_tophat["config_hash"], default["config_hash"]}) == 3


def test_run_can_append_quad_prototype_artifacts_for_sampled_frames(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_demo_frame(corpus / "frame.png")

    out_dir = tmp_path / "run-out"
    rc = main(["run", "--input", str(corpus), "--out", str(out_dir), "--with-quad-prototype"])

    assert rc == 0
    manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    frame_record = manifest["frames"][0]
    assert "quad_prototype" in frame_record
    quad = frame_record["quad_prototype"]
    assert quad["component_count"] >= 1
    assert quad["summary_json"].endswith("_quad-prototype.json")

    summary_path = out_dir / quad["summary_json"]
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert (out_dir / summary["artifacts"]["best_overlay_png"]).is_file()
    assert (out_dir / summary["artifacts"]["min_area_rect_overlay_png"]).is_file()
    assert (out_dir / summary["artifacts"]["approx_poly_dp_overlay_png"]).is_file()


def test_quad_prototype_writes_summary_and_overlays(tmp_path):
    thermal = tmp_path / "frame.png"
    _write_demo_frame(thermal)

    out_dir = tmp_path / "quad-out"
    rc = main(["quad-prototype", "--input", str(thermal), "--out", str(out_dir)])

    assert rc == 0
    summary_path = out_dir / "quad-prototype.json"
    assert summary_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frame_id"] == "frame"
    assert summary["component_count"] >= 1
    assert (out_dir / summary["artifacts"]["best_overlay_png"]).is_file()
    assert (out_dir / summary["artifacts"]["min_area_rect_overlay_png"]).is_file()
    assert (out_dir / summary["artifacts"]["approx_poly_dp_overlay_png"]).is_file()
    assert any(component["best_method"] == "min_area_rect" for component in summary["components"])
    assert summary["rectified_components"]
    rectified = summary["rectified_components"][0]
    assert rectified["rectified_size"][0] >= 1
    assert rectified["rectified_size"][1] >= 1
    assert len(rectified["transform"]) == 3
    assert len(rectified["transform"][0]) == 3
    assert (out_dir / rectified["artifacts"]["rectified_clahe_png"]).is_file()
    assert (out_dir / rectified["artifacts"]["rectified_mask_png"]).is_file()
