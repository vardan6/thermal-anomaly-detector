"""Tests for the preprocess chain (S2): two signals, robust stats, polarity,
masking, and the keyed disk cache."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from thermal_anomaly.config import load_config
from thermal_anomaly.loader import ThermalFrame
from thermal_anomaly.preprocess import FrameDecodeError, preprocess_frame


def _write_frame(path, array) -> ThermalFrame:
    cv2.imwrite(str(path), array.astype(np.uint8))
    return ThermalFrame(frame_id="t/0001", thermal_path=path, rgb_path=None)


def _white_hot_scene(rng) -> np.ndarray:
    """Mostly-cool background with a small hot blob (right-skewed = white-hot)."""
    img = rng.integers(20, 60, size=(64, 80), dtype=np.uint8).astype(np.float32)
    img[28:36, 36:44] = 230.0  # hot patch
    return img


def test_emits_two_signals_with_shapes(tmp_path):
    config = load_config()
    frame = _write_frame(tmp_path / "f.png", _white_hot_scene(np.random.default_rng(0)))
    pre = preprocess_frame(frame, config)

    assert pre.faithful.shape == pre.clahe.shape == (64, 80)
    assert pre.faithful.dtype == np.float32 and pre.clahe.dtype == np.float32
    assert 0.0 <= pre.clahe.min() and pre.clahe.max() <= 1.0
    assert {"p_lo", "p_hi", "median", "mad"} <= pre.stats.keys()


def test_polarity_auto_detects_white_hot(tmp_path):
    config = load_config()
    config["preprocess"]["polarity"] = "auto"
    frame = _write_frame(tmp_path / "f.png", _white_hot_scene(np.random.default_rng(1)))
    assert preprocess_frame(frame, config).polarity == "white_hot"


def test_polarity_auto_detects_black_hot(tmp_path):
    config = load_config()
    config["preprocess"]["polarity"] = "auto"
    # Inverted scene: mostly bright with a small dark blob (left-skewed).
    scene = 255 - _white_hot_scene(np.random.default_rng(2))
    frame = _write_frame(tmp_path / "f.png", scene)
    pre = preprocess_frame(frame, config)
    assert pre.polarity == "black_hot"
    # After normalization the former dark blob is the hot (high) region.
    assert pre.faithful[28:36, 36:44].mean() > pre.faithful.mean()


def test_border_is_masked_invalid(tmp_path):
    config = load_config()
    frame = _write_frame(tmp_path / "f.png", _white_hot_scene(np.random.default_rng(3)))
    pre = preprocess_frame(frame, config)
    assert not pre.valid_mask[0, 0]  # corner is border → masked
    assert pre.valid_mask[32, 40]  # center stays valid
    assert 0.0 < pre.valid_mask.mean() < 1.0


def test_keyed_cache_round_trips(tmp_path):
    config = load_config()
    cache_dir = tmp_path / "cache"
    frame = _write_frame(tmp_path / "f.png", _white_hot_scene(np.random.default_rng(4)))

    first = preprocess_frame(frame, config, cache_dir)
    assert any(cache_dir.glob("*.npz"))
    second = preprocess_frame(frame, config, cache_dir)  # cache hit

    assert np.array_equal(first.faithful, second.faithful)
    assert np.array_equal(first.clahe, second.clahe)
    assert first.stats == second.stats


def test_config_change_invalidates_cache(tmp_path):
    config = load_config()
    cache_dir = tmp_path / "cache"
    frame = _write_frame(tmp_path / "f.png", _white_hot_scene(np.random.default_rng(5)))

    preprocess_frame(frame, config, cache_dir)
    config["preprocess"]["clahe"]["clip_limit"] = 4.0  # different config → different key
    preprocess_frame(frame, config, cache_dir)
    assert len(list(cache_dir.glob("*.npz"))) == 2


def test_undecodable_frame_raises(tmp_path):
    config = load_config()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    frame = ThermalFrame(frame_id="t/bad", thermal_path=bad, rgb_path=None)
    with pytest.raises(FrameDecodeError):
        preprocess_frame(frame, config)


def test_missing_frame_raises_decode_error(tmp_path):
    """A frame whose file does not exist must raise FrameDecodeError, not OSError.
    This exercises the OSError→FrameDecodeError conversion in _decode_gray (no cache)
    and in _cache_key (with cache_dir), ensuring ADR-0002 log-and-skip is honoured."""
    config = load_config()
    missing = tmp_path / "never_written.png"
    frame = ThermalFrame(frame_id="t/missing", thermal_path=missing, rgb_path=None)

    with pytest.raises(FrameDecodeError):
        preprocess_frame(frame, config)

    with pytest.raises(FrameDecodeError):
        preprocess_frame(frame, config, tmp_path / "cache")
