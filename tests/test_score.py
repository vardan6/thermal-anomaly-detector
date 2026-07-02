"""Tests for the hot ensemble scorer (S4): local-relative detection, mandatory
panel-gating, and per-channel score recording (ADR-0003/0004)."""

from __future__ import annotations

import numpy as np
import pytest

from thermal_anomaly.config import load_config
from thermal_anomaly.preprocess import PreprocessedFrame
from thermal_anomaly.score import _module_for, score_frame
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


def _panel_seg(shape, bbox, *, degraded=False, face_inset_px=0) -> SegmentationResult:
    x, y, w, h = bbox
    mask = np.zeros(shape, dtype=bool)
    mask[y : y + h, x : x + w] = True
    face_mask = mask.copy()
    inset = max(int(face_inset_px), 0)
    if inset > 0 and w > inset * 2 and h > inset * 2:
        face_mask = np.zeros(shape, dtype=bool)
        face_mask[y + inset : y + h - inset, x + inset : x + w - inset] = True
    module_id = "full_frame" if degraded else "m000"
    return SegmentationResult(
        frame_id="t/0001",
        panel_mask=face_mask,
        modules=[Module.from_mask(module_id, mask, face_mask=face_mask)],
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


def test_border_only_hot_ring_is_excluded_from_face_scoring():
    config = load_config()
    faithful = np.zeros((160, 220), dtype=np.float32)
    faithful[20:140, 40:180] = 0.5
    faithful[20:24, 40:180] = 8.0
    faithful[136:140, 40:180] = 8.0
    faithful[20:140, 40:44] = 8.0
    faithful[20:140, 176:180] = 8.0
    seg = _panel_seg((160, 220), (40, 20, 140, 120), face_inset_px=4)

    scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates == []


def test_otsu_recorded_but_not_fused_by_default():
    config = load_config()
    assert "otsu" not in config["score"]["fuse_channels"]
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[55:65, 75:85] = 9.0
    seg = _panel_seg((120, 160), (20, 20, 120, 80))

    scored = score_frame(_pre(faithful), seg, config)
    assert scored.candidates  # zscore still fires
    assert "otsu" in scored.candidates[0].channel_scores  # recorded


def test_module_for_gap_centroid_picks_nearest_not_first():
    # Centroid falls in the gap between two modules; must pick the closer one,
    # not blindly return modules[0] (backlog fix D).
    left_mask = np.zeros((40, 100), dtype=bool)
    right_mask = np.zeros((40, 100), dtype=bool)
    left_mask[:, :40] = True
    right_mask[:, 60:] = True
    left = Module.from_mask("m000", left_mask)
    right = Module.from_mask("m001", right_mask)
    # centroid at (55, 20) — gap between x=40 and x=60, closer to right (dist 5 vs 35)
    assert _module_for((55, 20), [left, right]) == "m001"
    # centroid at (45, 20) — closer to left (dist 15 vs 25)
    assert _module_for((45, 20), [left, right]) == "m000"


def test_flat_frame_yields_no_candidates():
    config = load_config()
    seg = _panel_seg((100, 100), (10, 10, 80, 80))
    scored = score_frame(_pre(np.zeros((100, 100), dtype=np.float32)), seg, config)
    assert scored.candidates == []
    assert scored.summary()["candidate_count"] == 0


# --- PatchCore ---

def _patchcore_config(**overrides):
    """Config with patchcore in fuse_channels (off by default, opt-in)."""
    import copy
    cfg = copy.deepcopy(load_config())
    cfg["score"]["fuse_channels"] = ["patchcore"]
    cfg["score"]["patchcore"].update(overrides)
    return cfg


def _cell_grid_config(**overrides):
    """Config with cell_grid in fuse_channels (off by default, opt-in)."""
    import copy
    cfg = copy.deepcopy(load_config())
    cfg["score"]["fuse_channels"] = ["cell_grid"]
    cfg["score"]["cell_grid"].update(overrides)
    return cfg


def test_patchcore_off_by_default():
    cfg = load_config()
    assert "patchcore" not in cfg["score"]["fuse_channels"]


def test_patchcore_not_run_unless_fused():
    """PatchCore is skipped (not in channel_scores) when not in fuse_channels."""
    config = load_config()
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[55:65, 75:85] = 9.0
    seg = _panel_seg((120, 160), (20, 20, 120, 80))

    scored = score_frame(_pre(faithful), seg, config)
    assert scored.candidates
    assert "patchcore" not in scored.candidates[0].channel_scores


def _write_patchcore_bank(path, faithful: np.ndarray, bbox, *, patch_size: int) -> None:
    x, y, w, h = bbox
    patches: list[np.ndarray] = []
    for yy in range(y, y + h - patch_size + 1, patch_size):
        for xx in range(x, x + w - patch_size + 1, patch_size):
            patches.append(faithful[yy : yy + patch_size, xx : xx + patch_size].ravel().astype(np.float32))
    bank = np.array(patches, dtype=np.float32)
    np.savez_compressed(path, patches=bank, patch_size=np.int32(patch_size))


def test_patchcore_warns_and_noops_without_bank():
    config = _patchcore_config(patch_size=8, anomaly_thresh=0.4, bank_path=None)
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[55:65, 75:85] = 9.0
    seg = _panel_seg((120, 160), (10, 10, 140, 100))

    with pytest.warns(RuntimeWarning, match="bank_path"):
        scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates == []


def test_patchcore_detects_isolated_hot_spot_against_held_out_bank(tmp_path):
    """Held-out normal bank + anomalous frame: PatchCore must score the novel patch high."""
    patch_size = 8
    bbox = (10, 10, 140, 100)
    bank_path = tmp_path / "normal-bank.npz"
    normal = np.zeros((120, 160), dtype=np.float32)
    _write_patchcore_bank(bank_path, normal, bbox, patch_size=patch_size)

    config = _patchcore_config(
        patch_size=patch_size,
        bank_size=64,
        anomaly_thresh=0.4,
        bank_path=str(bank_path),
    )
    faithful = normal.copy()
    faithful[55:65, 75:85] = 9.0
    seg = _panel_seg((120, 160), bbox)

    scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates
    assert any(c.channel_hits.get("patchcore") for c in scored.candidates)


def test_patchcore_flat_panel_no_false_positives_with_held_out_bank(tmp_path):
    patch_size = 8
    bbox = (5, 5, 90, 90)
    bank_path = tmp_path / "flat-bank.npz"
    faithful = np.full((100, 100), 0.5, dtype=np.float32)
    _write_patchcore_bank(bank_path, faithful, bbox, patch_size=patch_size)

    config = _patchcore_config(
        patch_size=patch_size,
        bank_size=64,
        anomaly_thresh=0.5,
        bank_path=str(bank_path),
    )
    seg = _panel_seg((100, 100), bbox)

    scored = score_frame(_pre(faithful), seg, config)
    assert scored.candidates == []


# --- Cell-grid ---

def test_cell_grid_off_by_default():
    cfg = load_config()
    assert "cell_grid" not in cfg["score"]["fuse_channels"]


def test_cell_grid_not_run_unless_fused():
    config = load_config()
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[50:70, 70:95] = 2.0
    seg = _panel_seg((120, 160), (10, 10, 140, 100))

    scored = score_frame(_pre(faithful), seg, config)
    assert "cell_grid" not in scored.candidates[0].channel_scores


def test_cell_grid_detects_mild_warm_cell():
    config = _cell_grid_config(target_tile_px=16, z_thresh=1.5)
    faithful = np.zeros((120, 160), dtype=np.float32)
    faithful[44:68, 60:86] = 1.5  # weak warm rectangular region
    seg = _panel_seg((120, 160), (10, 10, 140, 100))

    scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates
    assert any(c.channel_hits.get("cell_grid") for c in scored.candidates)


def test_cell_grid_detects_multi_cell_cluster():
    config = _cell_grid_config(target_tile_px=14, z_thresh=1.5)
    faithful = np.zeros((140, 200), dtype=np.float32)
    faithful[50:95, 70:130] = 1.8  # broader adjacent warm-cell block
    seg = _panel_seg((140, 200), (20, 20, 160, 100))

    scored = score_frame(_pre(faithful), seg, config)

    assert scored.candidates
    assert any("cell_grid" in c.channel_scores for c in scored.candidates)
