"""Tests for the classical segmenter (S3): module extraction, fusion, and the
degraded full-frame fallback (ADR-0002)."""

from __future__ import annotations

import numpy as np

from thermal_anomaly.config import load_config
from thermal_anomaly.preprocess import PreprocessedFrame
from thermal_anomaly.segment import segment_frame


def _pre(clahe: np.ndarray) -> PreprocessedFrame:
    valid = np.ones(clahe.shape, dtype=bool)
    return PreprocessedFrame(
        frame_id="t/0001",
        faithful=clahe.astype(np.float32),
        clahe=clahe.astype(np.float32),
        valid_mask=valid,
        polarity="white_hot",
        stats={"p_lo": 0.0, "p_hi": 1.0, "median": 0.0, "mad": 1.0},
    )


def test_panels_segment_into_modules():
    config = load_config()
    # Dark field with three bright rectangular "modules" separated by gaps.
    clahe = np.full((200, 300), 0.05, dtype=np.float32)
    for x in (20, 120, 220):
        clahe[40:160, x : x + 60] = 0.9
    seg = segment_frame(_pre(clahe), config)

    assert not seg.degraded
    assert len(seg.modules) >= 1
    for module in seg.modules:
        x, y, w, h = module.bbox
        assert 0 <= x and 0 <= y and x + w <= 300 and y + h <= 200
        assert len(module.polygon) == 4
        assert len(module.face_polygon) == 4
        assert module.mask.shape == clahe.shape
        assert module.face_mask.shape == clahe.shape
        assert module.area_px == int(module.mask.sum())
        assert module.face_mask.sum() < module.mask.sum()


def test_module_face_mask_is_inset_from_full_polygon():
    config = load_config()
    clahe = np.full((160, 220), 0.05, dtype=np.float32)
    clahe[20:140, 40:180] = 0.9

    seg = segment_frame(_pre(clahe), config)

    assert not seg.degraded
    module = seg.modules[0]
    assert module.mask[20, 40]
    assert not module.face_mask[20, 40]
    assert module.face_mask[80, 110]
    assert int(seg.panel_mask.sum()) == int(sum(m.face_mask.sum() for m in seg.modules))


def test_blank_frame_falls_back_to_degraded_full_frame():
    config = load_config()
    seg = segment_frame(_pre(np.zeros((120, 160), dtype=np.float32)), config)

    assert seg.degraded
    assert len(seg.modules) == 1
    assert seg.modules[0].module_id == "full_frame"
    assert any("degraded" in note for note in seg.notes)


def test_unknown_backend_is_noted_not_fatal():
    config = load_config()
    config["segment"]["backends"] = ["intensity_band", "does_not_exist"]
    seg = segment_frame(_pre(np.full((100, 100), 0.05, dtype=np.float32)), config)
    assert any("unknown segmenter backend" in note for note in seg.notes)


def test_summary_is_serialisable():
    config = load_config()
    seg = segment_frame(_pre(np.zeros((80, 80), dtype=np.float32)), config)
    summary = seg.summary()
    assert summary["degraded"] is True
    assert set(summary) == {"backend", "confidence", "degraded", "module_count", "panel_fraction", "notes"}
