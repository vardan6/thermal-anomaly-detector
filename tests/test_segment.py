"""Tests for the classical segmenter contract: module extraction, fusion, and
loud degraded handling."""

from __future__ import annotations

import numpy as np

from thermal_anomaly.config import load_config
from thermal_anomaly.preprocess import PreprocessedFrame
from thermal_anomaly.register import RegistrationResult
from thermal_anomaly.score import score_frame
import thermal_anomaly.segment as segment_mod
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


def _classical_config() -> dict:
    config = load_config()
    config["segment"]["backend"] = "classical_thermal"
    return config


def _sam_config() -> dict:
    config = load_config()
    config["segment"]["backend"] = "sam_rgb"
    return config


def _registration(
    *,
    rgb_size: tuple[int, int] = (300, 200),
    thermal_size: tuple[int, int] = (150, 100),
    converged: bool = True,
) -> RegistrationResult:
    H = np.array(
        [
            [thermal_size[0] / rgb_size[0], 0.0, 0.0],
            [0.0, thermal_size[1] / rgb_size[1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return RegistrationResult(
        H=H,
        method="test",
        converged=converged,
        thermal_size=thermal_size,
        rgb_size=rgb_size,
        notes=[] if converged else ["test non-converged"],
    )


def test_panels_segment_into_modules():
    config = _classical_config()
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
    config = _classical_config()
    clahe = np.full((160, 220), 0.05, dtype=np.float32)
    clahe[20:140, 40:180] = 0.9

    seg = segment_frame(_pre(clahe), config)

    assert not seg.degraded
    module = seg.modules[0]
    assert module.mask[20, 40]
    assert not module.face_mask[20, 40]
    assert module.face_mask[80, 110]
    assert int(seg.panel_mask.sum()) == int(sum(m.face_mask.sum() for m in seg.modules))


def test_accepted_instance_does_not_degrade_on_low_confidence():
    config = _classical_config()
    config["segment"]["min_confidence"] = 0.95
    clahe = np.full((160, 220), 0.05, dtype=np.float32)
    clahe[20:140, 40:180] = 0.9

    seg = segment_frame(_pre(clahe), config)

    assert len(seg.modules) == 1
    assert seg.confidence < config["segment"]["min_confidence"]
    assert not seg.degraded
    assert seg.panel_mask.any()


def test_blank_frame_skips_without_full_frame_by_default():
    config = _classical_config()
    seg = segment_frame(_pre(np.zeros((120, 160), dtype=np.float32)), config)

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("skipped" in note for note in seg.notes)


def test_primary_skip_produces_no_scoring_candidates():
    config = _classical_config()
    clahe = np.zeros((120, 160), dtype=np.float32)
    pre = _pre(clahe)

    seg = segment_frame(pre, config)
    scored = score_frame(pre, seg, config)

    assert seg.degraded
    assert not seg.panel_mask.any()
    assert scored.candidates == []


def test_blank_frame_uses_full_frame_when_classical_fallback_allowed():
    config = _classical_config()
    config["segment"]["classical_fallback_allowed"] = True
    seg = segment_frame(_pre(np.zeros((120, 160), dtype=np.float32)), config)

    assert seg.degraded
    assert len(seg.modules) == 1
    assert seg.modules[0].module_id == "full_frame"
    assert seg.panel_mask.all()
    assert any("zero accepted instances" in note for note in seg.notes)
    assert any("explicit classical fallback allowed" in note for note in seg.notes)


def test_unknown_backend_is_noted_not_fatal():
    config = _classical_config()
    config["segment"]["backends"] = ["intensity_band", "does_not_exist"]
    seg = segment_frame(_pre(np.full((100, 100), 0.05, dtype=np.float32)), config)
    assert any("unknown segmenter backend" in note for note in seg.notes)


def test_summary_is_serialisable():
    config = _classical_config()
    seg = segment_frame(_pre(np.zeros((80, 80), dtype=np.float32)), config)
    summary = seg.summary()
    assert summary["degraded"] is True
    assert set(summary) == {"backend", "confidence", "degraded", "module_count", "panel_fraction", "notes"}


def test_sam_rgb_transfers_inset_instances_to_thermal(monkeypatch):
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    sam_mask = np.zeros((200, 300), dtype=bool)
    sam_mask[40:140, 60:180] = True
    traces = []

    def fake_sam(rgb_image, cfg):
        assert rgb_image is rgb
        assert cfg["segment"]["sam"]["model"] == "checkpoints/sam2_b.pt"
        return [{"mask": sam_mask, "score": 0.9}]

    monkeypatch.setattr(segment_mod, "run_sam_rgb_instances", fake_sam)
    pre = _pre(np.zeros((100, 150), dtype=np.float32))

    seg = segment_frame(pre, config, tracer=traces.append, rgb_image=rgb, registration=_registration())

    assert not seg.degraded
    assert seg.backend == "sam_rgb"
    assert len(seg.modules) == 1
    module = seg.modules[0]
    assert module.mask.shape == pre.shape
    assert module.face_mask.shape == pre.shape
    assert seg.panel_mask.any()
    assert int(seg.panel_mask.sum()) == int(module.face_mask.sum())
    assert int(module.face_mask.sum()) < int(module.mask.sum())
    assert module.mask[20, 30]
    assert not module.face_mask[20, 30]
    assert module.face_mask[45, 60]
    q1 = seg.summary()["sam_rgb_q1"]
    assert q1["mask_count"] == 1
    assert q1["area_fraction_distribution"]["count"] == 1
    assert q1["area_fraction_distribution"]["values"] == [q1["area_fraction_distribution"]["median"]]
    assert q1["area_fraction_spread"] == 0.0
    assert q1["percent_masks_passing_quad_plausibility"] == 100.0
    assert q1["quad_plausibility"] == {"passing_count": 1, "total_count": 1, "per_mask": [True]}
    assert q1["iou_to_hand_marked_panels"] is None
    assert traces[-1]["values"]["sam_rgb_q1"] == q1
    assert "raw_instance_count" not in traces[-1]["values"]


def test_sam_rgb_q1_labels_image_exemplar_prompt_when_not_text(monkeypatch):
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    sam_mask = np.zeros((200, 300), dtype=bool)
    sam_mask[40:140, 60:180] = True
    monkeypatch.setattr(
        segment_mod,
        "run_sam_rgb_instances",
        lambda _rgb_image, _cfg: [{"mask": sam_mask, "score": 0.9}],
    )

    seg = segment_frame(_pre(np.zeros((100, 150), dtype=np.float32)), config, rgb_image=rgb, registration=_registration())

    assert seg.summary()["sam_rgb_q1"]["prompt"] == "image-exemplar"


def test_sam_rgb_loud_skips_when_rgb_missing():
    config = _sam_config()
    traces = []
    seg = segment_frame(
        _pre(np.zeros((100, 150), dtype=np.float32)),
        config,
        tracer=traces.append,
        registration=_registration(),
    )

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("missing paired RGB" in note for note in seg.notes)
    q1 = seg.summary()["sam_rgb_q1"]
    assert q1["mask_count"] == 0
    assert q1["area_fraction_spread"] == 0.0
    assert q1["area_fraction_distribution"]["count"] == 0
    assert q1["percent_masks_passing_quad_plausibility"] == 0.0
    assert q1["quad_plausibility"] == {"passing_count": 0, "total_count": 0, "per_mask": []}
    assert q1["iou_to_hand_marked_panels"] is None
    assert traces[-1]["values"]["sam_rgb_q1"] == q1


def test_sam_rgb_loud_skips_when_registration_missing():
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    seg = segment_frame(_pre(np.zeros((100, 150), dtype=np.float32)), config, rgb_image=rgb)

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("missing registration" in note for note in seg.notes)


def test_sam_rgb_loud_skips_when_registration_not_converged():
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    seg = segment_frame(
        _pre(np.zeros((100, 150), dtype=np.float32)),
        config,
        rgb_image=rgb,
        registration=_registration(converged=False),
    )

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("non-converged" in note for note in seg.notes)


def test_sam_rgb_loud_skips_when_model_unavailable(monkeypatch):
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)

    def unavailable(_rgb_image, _cfg):
        raise RuntimeError("checkpoint missing")

    monkeypatch.setattr(segment_mod, "run_sam_rgb_instances", unavailable)

    seg = segment_frame(
        _pre(np.zeros((100, 150), dtype=np.float32)),
        config,
        rgb_image=rgb,
        registration=_registration(),
    )

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("SAM model unavailable" in note for note in seg.notes)


def test_sam_rgb_loud_skips_when_no_instances_are_accepted(monkeypatch):
    config = _sam_config()
    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    tiny = np.zeros((200, 300), dtype=bool)
    tiny[10:12, 10:12] = True
    monkeypatch.setattr(
        segment_mod,
        "run_sam_rgb_instances",
        lambda _rgb_image, _cfg: [{"mask": tiny, "score": 0.9}],
    )

    traces = []
    seg = segment_frame(
        _pre(np.zeros((100, 150), dtype=np.float32)),
        config,
        tracer=traces.append,
        rgb_image=rgb,
        registration=_registration(),
    )

    assert seg.degraded
    assert seg.modules == []
    assert not seg.panel_mask.any()
    assert any("zero accepted instances" in note for note in seg.notes)
    q1 = seg.summary()["sam_rgb_q1"]
    assert q1["mask_count"] == 0
    assert q1["area_fraction_distribution"]["values"] == []
    assert q1["percent_masks_passing_quad_plausibility"] == 0.0
    assert traces[-1]["values"]["sam_rgb_q1"] == q1
    assert "raw_instance_count" not in traces[-1]["values"]
