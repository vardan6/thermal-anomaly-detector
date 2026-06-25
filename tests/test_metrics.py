"""Tests for metrics.py: FP-rate stats, pairwise agreement, method scorecard."""

from __future__ import annotations

import pytest

from thermal_anomaly.metrics import fp_rate_stats, method_scorecard, pairwise_agreement, rgb_tag_stats, sensitivity_stats


def _manifest(variant_id: str, frames: list[dict]) -> dict:
    """Minimal manifest fixture."""
    return {
        "variant_id": variant_id,
        "config": {"score": {"fuse_channels": [variant_id]}},
        "frames": frames,
    }


def _ok(frame_id: str, n_detections: int = 0) -> dict:
    return {"frame_id": frame_id, "status": "ok", "detections": [{}] * n_detections}


def _skipped(frame_id: str) -> dict:
    return {"frame_id": frame_id, "status": "skipped", "detections": []}


# ── fp_rate_stats ──────────────────────────────────────────────────────────────


def test_fp_rate_empty_manifest():
    stats = fp_rate_stats(_manifest("m", []))
    assert stats == {"mean": 0.0, "median": 0.0, "p95": 0.0, "total": 0, "ok_frames": 0}


def test_fp_rate_skipped_frames_excluded():
    m = _manifest("m", [_skipped("f1"), _skipped("f2")])
    stats = fp_rate_stats(m)
    assert stats["ok_frames"] == 0
    assert stats["total"] == 0


def test_fp_rate_basic():
    # 4 ok frames: 0, 1, 2, 3 detections
    m = _manifest("m", [_ok("f1", 0), _ok("f2", 1), _ok("f3", 2), _ok("f4", 3)])
    stats = fp_rate_stats(m)
    assert stats["ok_frames"] == 4
    assert stats["total"] == 6
    assert stats["mean"] == pytest.approx(1.5)
    assert stats["median"] == pytest.approx(1.5)  # (1+2)/2


def test_fp_rate_p95_clips_to_last():
    # 2 frames: p95_idx = min(int(2*0.95), 1) = min(1, 1) = 1 → counts[1] = 10
    m = _manifest("m", [_ok("f1", 0), _ok("f2", 10)])
    stats = fp_rate_stats(m)
    assert stats["p95"] == 10.0


def test_fp_rate_skipped_mixed_with_ok():
    frames = [_ok("f1", 5), _skipped("f2"), _ok("f3", 3)]
    stats = fp_rate_stats(_manifest("m", frames))
    assert stats["ok_frames"] == 2
    assert stats["total"] == 8


# ── pairwise_agreement ─────────────────────────────────────────────────────────


def _two_manifests():
    """Two variants with 4 shared frames."""
    a = _manifest(
        "zscore",
        [_ok("f1", 1), _ok("f2", 0), _ok("f3", 1), _ok("f4", 0)],
    )
    b = _manifest(
        "tophat",
        [_ok("f1", 1), _ok("f2", 1), _ok("f3", 0), _ok("f4", 0)],
    )
    return a, b


def test_pairwise_agreement_keys_sorted():
    a, b = _two_manifests()
    result = pairwise_agreement({"tophat": b, "zscore": a})
    assert ("tophat", "zscore") in result


def test_pairwise_agreement_values():
    a, b = _two_manifests()
    result = pairwise_agreement({"zscore": a, "tophat": b})
    rec = result[("tophat", "zscore")]
    # f1: both fired; f2: only tophat; f3: only zscore; f4: neither
    assert rec["shared_frames"] == 4
    assert rec["both_fired"] == 1
    assert rec["either_fired"] == 3
    assert rec["agreement_rate"] == pytest.approx(1 / 3, rel=1e-3)


def test_pairwise_agreement_both_silent():
    # Neither method fires on any frame → agreement_rate defaults to 1.0
    a = _manifest("a", [_ok("f1", 0), _ok("f2", 0)])
    b = _manifest("b", [_ok("f1", 0), _ok("f2", 0)])
    result = pairwise_agreement({"a": a, "b": b})
    assert result[("a", "b")]["agreement_rate"] == 1.0


def test_pairwise_agreement_single_method():
    a = _manifest("a", [_ok("f1", 1)])
    result = pairwise_agreement({"a": a})
    assert result == {}


# ── method_scorecard ───────────────────────────────────────────────────────────


def test_scorecard_sorted_by_fp_mean():
    noisy = _manifest("noisy", [_ok(f"f{i}", 5) for i in range(10)])
    quiet = _manifest("default", [_ok(f"f{i}", 1) for i in range(10)])
    rows = method_scorecard({"noisy": noisy, "default": quiet})
    assert rows[0]["method"] == "default"
    assert rows[1]["method"] == "noisy"


def test_scorecard_default_variant_has_no_agreement_with_itself():
    m = _manifest("default", [_ok("f1", 2)])
    rows = method_scorecard({"default": m})
    assert rows[0]["agreement_with_default"] is None


def test_scorecard_non_default_gets_agreement():
    a = _manifest("default", [_ok("f1", 1), _ok("f2", 0)])
    b = _manifest("zscore", [_ok("f1", 1), _ok("f2", 1)])
    rows = method_scorecard({"default": a, "zscore": b})
    z_row = next(r for r in rows if r["method"] == "zscore")
    assert z_row["agreement_with_default"] is not None
    assert 0.0 <= z_row["agreement_with_default"] <= 1.0


def test_scorecard_ms_per_frame_null_until_tracked():
    m = _manifest("default", [_ok("f1", 0)])
    rows = method_scorecard({"default": m})
    assert rows[0]["ms_per_frame"] is None


# ── rgb_tag_stats ──────────────────────────────────────────────────────────────


def _det(rgb_tag: str = "thermal_only") -> dict:
    return {"rgb_tag": rgb_tag}


def _ok_with_dets(frame_id: str, detections: list[dict], *, rgb_path: str | None = None) -> dict:
    frame: dict = {"frame_id": frame_id, "status": "ok", "detections": detections}
    if rgb_path is not None:
        frame["rgb_path"] = rgb_path
    return frame


def test_rgb_tag_stats_empty():
    stats = rgb_tag_stats(_manifest("m", []))
    assert stats["thermal_only"] == 0
    assert stats["visible_in_both"] == 0
    assert stats["total_detections"] == 0
    assert stats["visible_fraction"] == 0.0


def test_rgb_tag_stats_all_thermal_only():
    frames = [
        _ok_with_dets("f1", [_det("thermal_only"), _det("thermal_only")]),
        _ok_with_dets("f2", [_det("thermal_only")]),
    ]
    stats = rgb_tag_stats(_manifest("m", frames))
    assert stats["thermal_only"] == 3
    assert stats["visible_in_both"] == 0
    assert stats["total_detections"] == 3
    assert stats["visible_fraction"] == 0.0


def test_rgb_tag_stats_mixed():
    frames = [
        _ok_with_dets("f1", [_det("thermal_only"), _det("visible_in_both")], rgb_path="f1.jpg"),
        _ok_with_dets("f2", [_det("visible_in_both")]),
    ]
    stats = rgb_tag_stats(_manifest("m", frames))
    assert stats["thermal_only"] == 1
    assert stats["visible_in_both"] == 2
    assert stats["total_detections"] == 3
    assert stats["visible_fraction"] == pytest.approx(2 / 3, rel=1e-3)


def test_rgb_tag_stats_rgb_paired_frames_counted():
    frames = [
        _ok_with_dets("f1", [], rgb_path="f1.jpg"),
        _ok_with_dets("f2", []),
        _ok_with_dets("f3", [], rgb_path="f3.jpg"),
        {"frame_id": "f4", "status": "skipped", "detections": []},
    ]
    stats = rgb_tag_stats(_manifest("m", frames))
    assert stats["rgb_paired_frames"] == 2  # only ok frames with rgb_path


def test_rgb_tag_stats_skipped_frames_excluded():
    frames = [
        {"frame_id": "f1", "status": "skipped", "detections": [_det("visible_in_both")]},
        _ok_with_dets("f2", [_det("thermal_only")]),
    ]
    stats = rgb_tag_stats(_manifest("m", frames))
    assert stats["visible_in_both"] == 0
    assert stats["thermal_only"] == 1


# ── sensitivity_stats ──────────────────────────────────────────────────────────


def _sweep_row(amplitude: float, rate: float, min_rate: float = 0.5) -> dict:
    detected = int(rate * 10)
    return {
        "amplitude": amplitude,
        "detected": detected,
        "total": 10,
        "detection_rate": rate,
        "min_detectable_rate": min_rate,
    }


def test_sensitivity_stats_empty():
    stats = sensitivity_stats([])
    assert stats["min_detectable_amplitude"] is None
    assert stats["auc"] == 0.0
    assert stats["n_amplitudes"] == 0


def test_sensitivity_stats_none_detectable():
    rows = [_sweep_row(1.0, 0.2), _sweep_row(2.0, 0.4)]
    stats = sensitivity_stats(rows)
    assert stats["min_detectable_amplitude"] is None


def test_sensitivity_stats_min_detectable():
    rows = [_sweep_row(1.0, 0.2), _sweep_row(2.0, 0.5), _sweep_row(3.0, 0.9)]
    stats = sensitivity_stats(rows)
    assert stats["min_detectable_amplitude"] == pytest.approx(2.0)


def test_sensitivity_stats_auc_monotone():
    rows = [_sweep_row(0.0, 0.0), _sweep_row(1.0, 0.5), _sweep_row(2.0, 1.0)]
    stats = sensitivity_stats(rows)
    # trapezoids: 0.5*(0+0.5)*1 + 0.5*(0.5+1.0)*1 = 0.25 + 0.75 = 1.0
    assert stats["auc"] == pytest.approx(1.0, rel=1e-3)


def test_sensitivity_stats_unsorted_input():
    rows = [_sweep_row(3.0, 0.9), _sweep_row(1.0, 0.2), _sweep_row(2.0, 0.6)]
    stats = sensitivity_stats(rows)
    # Should sort by amplitude; min_detectable at 2.0
    assert stats["min_detectable_amplitude"] == pytest.approx(2.0)
