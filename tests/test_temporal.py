"""Tests for temporal persistence linking (temporal.py)."""

from __future__ import annotations

import pytest

from thermal_anomaly.temporal import _iou, link_detections


# ── _iou ──────────────────────────────────────────────────────────────────────

def test_iou_disjoint():
    assert _iou((0, 0, 4, 4), (10, 10, 4, 4)) == 0.0


def test_iou_identical():
    assert _iou((0, 0, 4, 4), (0, 0, 4, 4)) == pytest.approx(1.0)


def test_iou_half_overlap():
    # Box A (0,0,4,4), Box B (2,0,4,4): intersection=2×4=8, union=4×4+4×4-8=24
    result = _iou((0, 0, 4, 4), (2, 0, 4, 4))
    assert result == pytest.approx(8 / 24)


def test_iou_contained():
    # 2×2 box fully inside 4×4 box: intersection=4, union=16+4-4=16
    result = _iou((0, 0, 4, 4), (1, 1, 2, 2))
    assert result == pytest.approx(4 / 16)


# ── link_detections ───────────────────────────────────────────────────────────

def _make_det(module_id: str, bbox: list[int]) -> dict:
    return {
        "detection_id": f"{module_id}/{bbox}",
        "module_id": module_id,
        "bbox_px": bbox,
        "status": None,
    }


def _make_record(status: str, dets: list[dict]) -> dict:
    return {"status": status, "detections": dets}


def _cfg(**kw) -> dict:
    return {"iou_thresh": 0.3, "max_gap_frames": 1, **kw}


def test_single_frame_persistence_is_one():
    det = _make_det("m000", [10, 10, 20, 20])
    records = [_make_record("ok", [det])]
    link_detections(records, _cfg())
    assert det["persistence"] == 1
    assert det["track_id"] is not None


def test_consecutive_frames_same_module_same_bbox_link():
    det_a = _make_det("m000", [10, 10, 20, 20])
    det_b = _make_det("m000", [10, 10, 20, 20])
    records = [_make_record("ok", [det_a]), _make_record("ok", [det_b])]
    link_detections(records, _cfg())
    assert det_b["persistence"] == 2
    assert det_b["track_id"] == det_a["track_id"]


def test_consecutive_frames_different_modules_dont_link():
    det_a = _make_det("m000", [10, 10, 20, 20])
    det_b = _make_det("m001", [10, 10, 20, 20])
    records = [_make_record("ok", [det_a]), _make_record("ok", [det_b])]
    link_detections(records, _cfg())
    assert det_b["persistence"] == 1
    assert det_b["track_id"] != det_a["track_id"]


def test_low_iou_does_not_link():
    det_a = _make_det("m000", [0, 0, 4, 4])
    det_b = _make_det("m000", [100, 100, 4, 4])  # far away → IoU = 0
    records = [_make_record("ok", [det_a]), _make_record("ok", [det_b])]
    link_detections(records, _cfg())
    assert det_b["persistence"] == 1


def test_gap_within_max_gap_links():
    det_a = _make_det("m000", [10, 10, 20, 20])
    det_b = _make_det("m000", [10, 10, 20, 20])
    # frame 0 has det_a, frame 1 is skipped, frame 2 has det_b
    records = [
        _make_record("ok", [det_a]),
        _make_record("skipped", []),
        _make_record("ok", [det_b]),
    ]
    link_detections(records, _cfg(max_gap_frames=2))
    assert det_b["persistence"] == 2


def test_gap_exceeds_max_gap_breaks_track():
    det_a = _make_det("m000", [10, 10, 20, 20])
    det_b = _make_det("m000", [10, 10, 20, 20])
    # Two gap frames, max_gap=1 → track expires
    records = [
        _make_record("ok", [det_a]),
        _make_record("ok", []),
        _make_record("ok", []),
        _make_record("ok", [det_b]),
    ]
    link_detections(records, _cfg(max_gap_frames=1))
    assert det_b["persistence"] == 1
    assert det_b["track_id"] != det_a["track_id"]


def test_skipped_frame_ignored():
    det = _make_det("m000", [10, 10, 20, 20])
    records = [_make_record("skipped", [det])]
    link_detections(records, _cfg())
    # skipped frame is not processed; det is unchanged (no persistence/track_id added)
    assert "persistence" not in det


def test_no_bbox_gets_defaults():
    det = {"detection_id": "x", "module_id": "m000", "bbox_px": None}
    records = [_make_record("ok", [det])]
    link_detections(records, _cfg())
    assert det["persistence"] == 1
    assert det["track_id"] is None


def test_three_consecutive_frames_persistence_grows():
    dets = [_make_det("m000", [10, 10, 20, 20]) for _ in range(3)]
    records = [_make_record("ok", [d]) for d in dets]
    link_detections(records, _cfg())
    assert dets[0]["persistence"] == 1
    assert dets[1]["persistence"] == 2
    assert dets[2]["persistence"] == 3
    assert dets[0]["track_id"] == dets[1]["track_id"] == dets[2]["track_id"]
