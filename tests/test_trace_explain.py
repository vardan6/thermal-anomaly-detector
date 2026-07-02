"""Tests for the per-step explainer registry that drives the pipeline-demo HTML."""

from __future__ import annotations

import json

import cv2
import numpy as np

from thermal_anomaly import report
from thermal_anomaly.cli import DemoTraceCollector, main
from thermal_anomaly.trace_explain import (
    get_explainer,
    registered_step_ids,
)

# Steps that emit a trace entry but intentionally carry no explainer (the bare
# preprocess summary). New emitted steps that are NOT here MUST register an
# explainer, or the coverage test fails.
BARE_STEPS = frozenset({"preprocess_frame"})

# Channels registered + reachable but not exercised by a default demo run
# (opt-in via score.fuse_channels / a built bank). Listed so the dead-key check
# does not flag them as unreachable.
OPT_IN_STEPS = frozenset({"channel_cell_grid", "channel_patchcore"})


def _emitted_step_ids(tmp_path):
    thermal = tmp_path / "frame.png"
    image = np.full((64, 80), 35, dtype=np.uint8)
    image[20:40, 28:52] = 150
    image[28:34, 36:44] = 240
    assert cv2.imwrite(str(thermal), image)
    out_dir = tmp_path / "demo-out"
    # --with-quad-prototype exercises the geometry sub-steps too.
    rc = main(["pipeline-demo", "--input", str(thermal), "--out", str(out_dir), "--with-quad-prototype"])
    assert rc == 0
    trace = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
    return frozenset(entry["step_id"] for entry in trace["trace"])


def _demo_with_trace(trace):
    return {
        "frame": {"frame_id": "frame"},
        "variant_id": "default",
        "input_image": "frame.png",
        "created_utc": "2026-06-26T00:00:00+00:00",
        "fuse_channels": ["zscore"],
        "quad_prototype": None,
        "warnings": [],
        "detections": [],
        "segment": {"degraded": False},
        "profile": {"worst_grade": "good"},
        "trace": trace,
    }


def test_explainer_entry_fields_shape():
    expl = get_explainer("segment_frame")
    assert expl is not None
    fields = expl.entry_fields()
    assert fields["index"] == "3.3-3.4"
    assert fields["deep_dive"].startswith("<p><strong>What:</strong>")
    # impl / params come back as lists-of-lists (JSON-serialisable).
    assert all(isinstance(row, list) and len(row) == 2 for row in fields["impl"])
    assert all(isinstance(row, list) and len(row) == 3 for row in fields["params"])


def test_index_only_explainer_has_empty_tables():
    expl = get_explainer("profile_frame")
    assert expl is not None
    fields = expl.entry_fields()
    assert fields["index"] == "1.1-1.5"
    assert fields["deep_dive"] is None
    assert fields["impl"] == []
    assert fields["params"] == []


def test_collector_merges_registered_explainer(tmp_path):
    collector = DemoTraceCollector(tmp_path)
    collector.emit(
        {
            "stage": "segment",
            "step_id": "segment_frame",
            "name": "Fuse panel mask",
            "description": "d",
            "rationale": "r",
            "values": {"a": 1},
        }
    )
    entry = collector.entries[-1]
    assert entry["index"] == "3.3-3.4"
    assert entry["deep_dive"].startswith("<p>")
    assert entry["impl"] and entry["params"]
    # Base fields are untouched.
    assert entry["values"] == {"a": 1}
    assert entry["artifacts"] == {}


def test_collector_leaves_unregistered_step_without_explainer(tmp_path):
    collector = DemoTraceCollector(tmp_path)
    collector.emit(
        {
            "stage": "preprocess",
            "step_id": "preprocess_frame",  # intentionally bare (no explainer)
            "name": "Preprocess summary",
            "description": "d",
            "rationale": "r",
            "values": {},
        }
    )
    entry = collector.entries[-1]
    assert "deep_dive" not in entry
    assert "index" not in entry


def test_registry_is_non_empty():
    assert "segment_frame" in registered_step_ids()
    assert len(registered_step_ids()) >= 26


def test_template_renders_entry_explainer(tmp_path):
    collector = DemoTraceCollector(tmp_path)
    collector.emit(
        {
            "stage": "segment",
            "step_id": "segment_frame",
            "name": "Fuse panel mask",
            "description": "d",
            "rationale": "r",
            "values": {},
        }
    )
    demo = _demo_with_trace(collector.entries)
    path = report.write_demo_html(demo, tmp_path, "pipeline-demo.html", "trace.json")
    html = path.read_text(encoding="utf-8")
    # Canonical index and the per-step explainer prose/table come from the entry,
    # not a hardcoded template dict.
    assert "3.3-3.4" in html
    assert "OR-fuses the backend masks" in html
    assert "Code path" in html
    assert "Parameters &amp; fixed setup" in html


def test_template_omits_explainer_for_bare_step(tmp_path):
    collector = DemoTraceCollector(tmp_path)
    collector.emit(
        {
            "stage": "preprocess",
            "step_id": "preprocess_frame",  # bare: no explainer registered
            "name": "Preprocess summary",
            "description": "d",
            "rationale": "r",
            "values": {},
        }
    )
    demo = _demo_with_trace(collector.entries)
    path = report.write_demo_html(demo, tmp_path, "pipeline-demo.html", "trace.json")
    html = path.read_text(encoding="utf-8")
    assert "Preprocess summary" in html
    # No deep-dive panel is emitted when the step has no explainer.
    assert "why this step in depth" not in html


def test_every_executed_step_has_explainer(tmp_path):
    """Forward drift guard: no step runs in the demo without an explainer."""
    emitted = _emitted_step_ids(tmp_path)
    uncovered = emitted - registered_step_ids() - BARE_STEPS
    assert not uncovered, f"executed steps missing an explainer: {sorted(uncovered)}"


def test_no_dead_explainer_keys(tmp_path):
    """Backward drift guard: every registered explainer maps to a reachable step."""
    reachable = _emitted_step_ids(tmp_path) | OPT_IN_STEPS
    dead = registered_step_ids() - reachable
    assert not dead, f"registered explainers for unreachable/renamed steps: {sorted(dead)}"
