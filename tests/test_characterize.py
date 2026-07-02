"""Tests for candidate characterization (S5): extent buckets, corpus-percentile
severity bucketing, and the serialisable per-detection record (ADR-0001/0006)."""

from __future__ import annotations

import json

from thermal_anomaly.characterize import (
    characterize_frame,
    severity_bucket,
    severity_cut_points,
)
from thermal_anomaly.config import load_config
from thermal_anomaly.loader import ThermalFrame
from thermal_anomaly.score import Candidate, ScoredFrame
from thermal_anomaly.segment import Module, SegmentationResult


def _frame(has_rgb=False) -> ThermalFrame:
    from pathlib import Path

    return ThermalFrame(
        frame_id="t/0001",
        thermal_path=Path("t/0001.png"),
        rgb_path=Path("t/0001.jpg") if has_rgb else None,
    )


def _candidate(bbox, area, peak_z, module_id="m000") -> Candidate:
    x, y, w, h = bbox
    return Candidate(
        bbox=bbox,
        centroid=(x + w // 2, y + h // 2),
        area_px=area,
        module_id=module_id,
        peak_z=peak_z,
        mean_z=peak_z / 2,
        channel_scores={"zscore": peak_z, "white_tophat": 0.3, "otsu": 0.0},
        channel_hits={"zscore": True, "white_tophat": False, "otsu": False},
    )


def _seg(degraded=False) -> SegmentationResult:
    module_id = "full_frame" if degraded else "m000"
    mask = [[True] * 100 for _ in range(100)]
    return SegmentationResult(
        frame_id="t/0001",
        panel_mask=None,  # unused by characterize
        modules=[Module.from_mask(module_id, mask)],
        confidence=0.5,
        degraded=degraded,
        backend="intensity_band",
    )


def test_small_compact_candidate_is_hotspot():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((10, 10, 8, 8), 50, 6.0)], degraded=False)
    dets = characterize_frame(scored, _seg(), _frame(), (200, 300), config)
    assert dets[0].extent == "hot-spot"
    assert dets[0].low_confidence_taxonomy is False
    assert dets[0].maps_to_heuristic is True


def test_elongated_candidate_is_partial_band():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((10, 10, 60, 8), 480, 5.0)], degraded=False)
    dets = characterize_frame(scored, _seg(), _frame(), (200, 300), config)
    assert dets[0].extent == "partial-band"


def test_mid_extent_candidate_is_multi_hotspot():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((10, 10, 24, 24), 450, 5.0)], degraded=False)
    dets = characterize_frame(scored, _seg(), _frame(), (200, 300), config)
    assert dets[0].extent == "multi-hotspot"
    assert dets[0].maps_to == "Multi-cell warm cluster (IEC: clustered hotspot)"


def test_broader_candidate_stays_diffuse_patch():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((10, 10, 40, 30), 1500, 5.0)], degraded=False)
    dets = characterize_frame(scored, _seg(), _frame(), (200, 300), config)
    assert dets[0].extent == "diffuse-patch"


def test_degraded_context_flags_low_confidence_taxonomy():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((0, 0, 6, 6), 30, 5.0, "full_frame")], degraded=True)
    dets = characterize_frame(scored, _seg(degraded=True), _frame(), (200, 300), config)
    assert dets[0].low_confidence_taxonomy is True
    assert dets[0].extent in {"hot-spot", "region", "large-region"}
    assert dets[0].location_scope == "outside_panel_scope"


def test_severity_buckets_split_on_corpus_percentiles():
    config = load_config()
    scores = [1.0, 2.0, 3.0, 4.0, 10.0]
    cuts = severity_cut_points(scores, config)  # default percentiles [50, 80]
    assert severity_bucket(1.0, cuts) == "low"
    assert severity_bucket(10.0, cuts) == "high"


def test_record_is_json_serialisable_with_web_contract_fields():
    config = load_config()
    scored = ScoredFrame("t/0001", [_candidate((10, 10, 8, 8), 50, 6.0)], degraded=False)
    dets = characterize_frame(scored, _seg(), _frame(has_rgb=True), (200, 300), config)
    record = dets[0].to_record("med")
    json.dumps(record)  # must not raise
    assert record["detection_id"] == "t__0001/m000/d00"
    assert record["polarity"] == "hot"
    assert record["rgb_tag"] == "thermal_only"
    assert record["rgb_paired"] is True
    assert record["location_scope"] == "panel_only"
    assert len(record["bbox_norm"]) == 4
    assert record["severity_bucket"] == "med"
