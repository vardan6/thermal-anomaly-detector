"""Tests for frame discovery and RGB pairing (Stage 0, loader.py).

RGB is the primary segmentation source (ADR-0009), so pairing is track-scoped:
match a thermal frame's stem within its own track dir, never across tracks, and
fail loud on ambiguity rather than silently guessing (roadmap: harden RGB pairing).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from thermal_anomaly.loader import AmbiguousRgbPairingError, ThermalSource

CONFIG = {
    "thermal_extensions": [".png"],
    "rgb_extensions": [".jpg", ".jpeg"],
    "rgb_dir_names": ["rgb", "visible", "rgb_images"],
}


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _track(tmp: Path, name: str, stem: str) -> None:
    """Create a track `<name>` with a paired thermal/rgb frame `<stem>`."""
    _touch(tmp / name / "thermal" / f"{stem}.png")
    _touch(tmp / name / "rgb" / f"{stem}.jpg")


def test_pairs_within_track(tmp_path):
    _track(tmp_path, "92", "20260618_182612_756")
    frames = ThermalSource(tmp_path, CONFIG).frames()

    assert len(frames) == 1
    frame = frames[0]
    assert frame.has_rgb
    assert frame.rgb_path.name == "20260618_182612_756.jpg"
    assert frame.rgb_path.parent.name == "rgb"


def test_pairs_thermal_in_nested_subdir(tmp_path):
    # Thermal under `thermal/tt/`, RGB under the track's `rgb/` — still one track.
    _touch(tmp_path / "92" / "thermal" / "tt" / "shot.png")
    _touch(tmp_path / "92" / "rgb" / "shot.jpg")
    frames = ThermalSource(tmp_path, CONFIG).frames()

    assert frames[0].rgb_path == tmp_path / "92" / "rgb" / "shot.jpg"


def test_same_stem_in_different_tracks_does_not_cross_pair(tmp_path):
    # Both tracks reuse the same stem; each thermal must pair to its own RGB.
    _track(tmp_path, "92", "frame01")
    _track(tmp_path, "93", "frame01")
    frames = ThermalSource(tmp_path, CONFIG).frames()

    assert len(frames) == 2
    for frame in frames:
        # frame_id is `<track>/thermal/frame01`; RGB must be under the same track.
        track = frame.thermal_path.parent.parent.name
        assert frame.rgb_path.parent.parent.name == track


def test_ambiguous_pairing_within_track_fails_loud(tmp_path):
    # Two recognised RGB dirs in one track both hold the same stem → ambiguous.
    _touch(tmp_path / "92" / "thermal" / "dup.png")
    _touch(tmp_path / "92" / "rgb" / "dup.jpg")
    _touch(tmp_path / "92" / "visible" / "dup.jpg")

    with pytest.raises(AmbiguousRgbPairingError) as excinfo:
        ThermalSource(tmp_path, CONFIG).frames()
    assert len(excinfo.value.candidates) == 2
    assert "dup" in str(excinfo.value)


def test_thermal_without_rgb_is_unpaired(tmp_path):
    _touch(tmp_path / "92" / "thermal" / "lonely.png")
    frames = ThermalSource(tmp_path, CONFIG).frames()

    assert len(frames) == 1
    assert not frames[0].has_rgb
    assert frames[0].rgb_path is None
