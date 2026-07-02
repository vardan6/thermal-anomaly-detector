"""Tests for inject.py: inject_patch (pure numpy) and sensitivity_sweep (mocked scorer)."""

from __future__ import annotations

import dataclasses
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from thermal_anomaly.inject import SweepFrame, inject_patch, sensitivity_sweep
from thermal_anomaly.score import Candidate, ScoredFrame


# ── inject_patch ───────────────────────────────────────────────────────────────


def test_inject_patch_returns_copy():
    img = np.zeros((50, 50), dtype=np.float32)
    result = inject_patch(img, 25, 25, 5, 1.0)
    assert result is not img


def test_inject_patch_centre_raised():
    img = np.zeros((50, 50), dtype=np.float32)
    result = inject_patch(img, 25, 25, 5, 3.0)
    assert result[25, 25] == pytest.approx(3.0, rel=1e-4)


def test_inject_patch_gaussian_falloff():
    img = np.zeros((100, 100), dtype=np.float32)
    result = inject_patch(img, 50, 50, 10, 4.0)
    # Centre > 1 std away from centre should be less than peak
    assert result[50, 50] > result[50, 60]
    assert result[50, 60] > result[50, 80]


def test_inject_patch_does_not_mutate_input():
    img = np.zeros((50, 50), dtype=np.float32)
    original = img.copy()
    inject_patch(img, 25, 25, 5, 2.0)
    np.testing.assert_array_equal(img, original)


def test_inject_patch_dtype_preserved():
    img = np.zeros((50, 50), dtype=np.float32)
    result = inject_patch(img, 10, 10, 3, 1.0)
    assert result.dtype == np.float32


def test_inject_patch_additive():
    img = np.ones((50, 50), dtype=np.float32)
    result = inject_patch(img, 25, 25, 5, 2.0)
    # Background (far from patch) stays at 1.0
    assert result[0, 0] == pytest.approx(1.0, abs=1e-5)
    # Centre gets added amplitude on top of background
    assert result[25, 25] > 1.0


# ── sensitivity_sweep (mocked scorer) ─────────────────────────────────────────


def _make_sweep_frame(h: int = 60, w: int = 80) -> SweepFrame:
    """Minimal SweepFrame with a synthetic PreprocessedFrame + SegmentationResult."""
    pre = MagicMock()
    pre.faithful = np.zeros((h, w), dtype=np.float32)
    pre.frame_id = "test/frame"
    pre.shape = (h, w)

    module = MagicMock()
    module.bbox = (5, 5, w - 10, h - 10)
    module.module_id = "m0"
    module.mask = np.ones((h, w), dtype=bool)

    seg = MagicMock()
    seg.modules = [module]
    seg.degraded = False
    seg.panel_mask = np.ones((h, w), dtype=bool)

    # dataclasses.replace needs a real dataclass; patch __class__ for replace
    pre.__class__ = _FakePre
    return SweepFrame(pre=pre, seg=seg)


@dataclasses.dataclass(frozen=True)
class _FakePre:
    """Stand-in so dataclasses.replace() works in sweep tests."""

    faithful: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((60, 80), dtype=np.float32))
    frame_id: str = "test/frame"
    clahe: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((60, 80), dtype=np.float32))
    valid_mask: np.ndarray = dataclasses.field(default_factory=lambda: np.ones((60, 80), dtype=bool))
    polarity: str = "white_hot"
    stats: dict = dataclasses.field(default_factory=dict)

    @property
    def shape(self):
        return self.faithful.shape


def _make_frame_and_config() -> tuple[SweepFrame, dict[str, Any]]:
    h, w = 60, 80
    pre = _FakePre(faithful=np.zeros((h, w), dtype=np.float32))

    module = MagicMock()
    module.bbox = (5, 5, w - 10, h - 10)
    module.module_id = "m0"
    module.mask = np.ones((h, w), dtype=bool)

    seg = MagicMock()
    seg.modules = [module]
    seg.degraded = False

    frame = SweepFrame(pre=pre, seg=seg)
    config = {
        "inject": {"patch_radius_px": 8, "amplitudes": [1.0, 3.0], "random_seed": 0, "min_detectable_rate": 0.5},
        "score": {"signal": "faithful", "fuse_channels": ["zscore"], "zscore": {"z_thresh": 3.5},
                  "white_tophat": {"kernel": 9, "thresh": 0.18},
                  "min_candidate_area_frac": 0.00003, "max_candidate_area_frac": 0.25},
    }
    return frame, config


def _silent_scorer(pre, seg, config) -> ScoredFrame:
    """Scorer that never detects anything."""
    return ScoredFrame(frame_id=pre.frame_id, candidates=[], degraded=False)


def _always_detect_scorer(pre, seg, config) -> ScoredFrame:
    """Scorer that always returns one candidate covering most of the frame."""
    h, w = pre.shape
    cand = Candidate(
        module_id="m0",
        bbox=(0, 0, w, h),
        centroid=(w // 2, h // 2),
        area_px=h * w,
        peak_z=5.0,
        mean_z=4.0,
        channel_scores={},
        channel_hits={},
    )
    return ScoredFrame(frame_id=pre.frame_id, candidates=[cand], degraded=False)


def test_sweep_silent_scorer_zero_detections():
    frame, config = _make_frame_and_config()
    results = sensitivity_sweep([frame], _silent_scorer, config, [1.0, 3.0])
    for row in results:
        assert row["detection_rate"] == 0.0
        assert row["detected"] == 0


def test_sweep_always_detect_all_detected():
    frame, config = _make_frame_and_config()
    results = sensitivity_sweep([frame], _always_detect_scorer, config, [1.0, 3.0])
    for row in results:
        assert row["detection_rate"] == pytest.approx(1.0)
        assert row["detected"] == row["total"]


def test_sweep_result_structure():
    frame, config = _make_frame_and_config()
    results = sensitivity_sweep([frame], _silent_scorer, config, [2.0, 5.0])
    assert len(results) == 2
    for i, row in enumerate(results):
        assert "amplitude" in row
        assert "detected" in row
        assert "total" in row
        assert "detection_rate" in row
        assert row["amplitude"] == [2.0, 5.0][i]


def test_sweep_multiple_frames():
    frame, config = _make_frame_and_config()
    results = sensitivity_sweep([frame, frame, frame], _always_detect_scorer, config, [1.0])
    assert results[0]["total"] == 3
    assert results[0]["detected"] == 3


def test_sweep_reproducible_with_seed():
    frame, config = _make_frame_and_config()
    rng1 = np.random.default_rng(99)
    rng2 = np.random.default_rng(99)
    r1 = sensitivity_sweep([frame], _silent_scorer, config, [1.0], rng=rng1)
    r2 = sensitivity_sweep([frame], _silent_scorer, config, [1.0], rng=rng2)
    assert r1 == r2
