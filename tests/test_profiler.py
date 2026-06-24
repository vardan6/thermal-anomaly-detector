"""Tests for the no-reference IQA profiler (S7): grading + structured warnings,
and the contract that profiling never gates (advisory-only, ADR-0002)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from thermal_anomaly.config import load_config
from thermal_anomaly.loader import ThermalFrame
from thermal_anomaly.profiler import profile_frame


def _write_png(tmp_path: Path, name: str, image: np.ndarray) -> ThermalFrame:
    path = tmp_path / name
    cv2.imwrite(str(path), image)
    return ThermalFrame(frame_id=name.removesuffix(".png"), thermal_path=path, rgb_path=None)


def _config() -> dict:
    return load_config()


def test_sharp_high_contrast_frame_grades_good(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)  # rich texture
    frame = _write_png(tmp_path, "sharp.png", image)

    result = profile_frame(frame, _config())

    assert result.readable
    assert result.grades["sharpness"] == "good"
    assert result.grades["contrast"] == "good"
    assert result.grades["size"] == "good"
    assert result.worst_grade in {"good", "fair"}
    assert result.summary()["readable"] is True


def test_blurred_flat_frame_grades_poor_and_warns(tmp_path):
    image = np.full((128, 128), 120, dtype=np.uint8)  # flat: no edges, no contrast
    frame = _write_png(tmp_path, "flat.png", image)

    result = profile_frame(frame, _config())

    assert result.grades["sharpness"] == "poor"
    assert result.grades["contrast"] == "poor"
    assert result.worst_grade == "poor"
    metrics_warned = {w["metric"] for w in result.warnings}
    assert {"sharpness", "contrast"} <= metrics_warned
    assert all(w["stage"] == "profile" for w in result.warnings)


def test_saturated_frame_warns_on_saturation(tmp_path):
    image = np.full((128, 128), 255, dtype=np.uint8)  # fully clipped
    frame = _write_png(tmp_path, "sat.png", image)

    result = profile_frame(frame, _config())

    assert result.grades["saturation"] == "poor"
    assert any(w["metric"] == "saturation" for w in result.warnings)


def test_tiny_frame_grades_poor_on_size(tmp_path):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    frame = _write_png(tmp_path, "tiny.png", image)

    result = profile_frame(frame, _config())

    assert result.grades["size"] == "poor"
    assert any(w["metric"] == "size" for w in result.warnings)


def test_unreadable_frame_is_advisory_not_fatal(tmp_path):
    missing = ThermalFrame(
        frame_id="missing", thermal_path=tmp_path / "nope.png", rgb_path=None
    )

    result = profile_frame(missing, _config())

    assert result.readable is False
    assert result.metrics == {}
    assert result.warnings and result.warnings[0]["metric"] == "readability"
