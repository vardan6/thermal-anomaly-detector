"""Tests for the hot ensemble scorer (S4): local-relative detection, mandatory
panel-gating, and per-channel score recording (ADR-0003/0004)."""

from __future__ import annotations

import numpy as np

from thermal_anomaly.config import load_config
from thermal_anomaly.preprocess import PreprocessedFrame
from thermal_anomaly.score import score_frame
from thermal_anomaly.segment import Module, SegmentationResult


def _pre(faithful: np.ndarray) -> PreprocessedFrame:
    clahe = np.clip(faithful / max(float(faithful.max()), 1.0), 0.0, 1.0).astype(np.float32)
    return PreprocessedFrame(
        frame_id="t/0001",
        faithful=faithful.astype(np.float32),
        clahe=clahe,
        valid_mask=np.ones(faithful.shape, dtype=bool),
        polarity="white_hot",
        stats={"p_lo": 0.0, "p_hi": 1.0, "median": 0.0, "mad": 1.0},
    )


def _panel_seg(shape, bbox, *, degraded=False) -> SegmentationResult:
    x, y, w, h = bbox
    mask = np.zeros(shape, dtype=bool)
    mask[y : y + h, x : x + w] = True
    module_id = "full_frame" if degraded else "m000"
    return SegmentationResult(
        frame_id="t/0001",
        panel_mask=mask,
        modules=[Module(module_id=module_id, bbox=bbox, area_px=int(mask.sum()))],
        confidence=0.5,
        degraded=degraded,
        backend="intensity_band",
    )


def test_hot_oncell_spot_is_detected():
    config = load_config()
    faithful = np.zeros((200, 300), dtype=np.float32)
    faithful[90:100, 140:150] = 8.0  # hot spot well above the local z threshold
    seg = _panel_seg((200, 300), (40, 40, 220, 120))  # panel covers the spot

    scored = score_frame(_pre(faithful), seg, config)

    assert len(scored.candidates) == 1
    cand = scored.candidates[0]
    assert cand.module_id == "m000"
    assert cand.peak_z >= config["score"]["zscore"]["z_thresh"]
    assert set(cand.channel_scores) == {"zscore", "white_tophat", "otsu"}


def test_off_panel_bright_object_is_gated_out():
    config = load_config()
    faithful = np.zeros((200, 300), dtype=np.float32)
    faithful[10:20, 10:20] = 12.0  # bright, but outside the panel area (the figure)
    seg = _panel_seg((200, 300), (100, 100, 120, 80))

    scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates == []  # panel-gating mandatory (ADR-0003)


def test_otsu_recorded_but_not_fused_by_default():
    config = load_config()
    assert "otsu" not in config["score"]["fuse_channels"]
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[55:65, 75:85] = 9.0
    seg = _panel_seg((120, 160), (20, 20, 120, 80))

    scored = score_frame(_pre(faithful), seg, config)
    assert scored.candidates  # zscore still fires
    assert "otsu" in scored.candidates[0].channel_scores  # recorded


def test_flat_frame_yields_no_candidates():
    config = load_config()
    seg = _panel_seg((100, 100), (10, 10, 80, 80))
    scored = score_frame(_pre(np.zeros((100, 100), dtype=np.float32)), seg, config)
    assert scored.candidates == []
    assert scored.summary()["candidate_count"] == 0
