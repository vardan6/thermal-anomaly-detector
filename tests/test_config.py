from __future__ import annotations

import json

import pytest

from thermal_anomaly.config import ConfigError, load_config


def test_loader_extension_sets_must_be_disjoint(tmp_path):
    cfg = tmp_path / "overlap.json"
    cfg.write_text(
        json.dumps(
            {
                "loader": {
                    "thermal_extensions": [".png", ".jpg"],
                    "rgb_extensions": [".jpg", ".jpeg"],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc:
        load_config(cfg)

    assert "must be disjoint" in str(exc.value)
    assert ".jpg" in str(exc.value)


def test_patchcore_bank_path_validates_and_loads(tmp_path):
    cfg = tmp_path / "patchcore-bank.json"
    cfg.write_text(
        json.dumps({"score": {"patchcore": {"bank_path": "banks/normal-bank.npz"}}}),
        encoding="utf-8",
    )

    loaded = load_config(cfg)

    assert loaded["score"]["patchcore"]["bank_path"] == "banks/normal-bank.npz"


def test_sam_config_surface_validates():
    loaded = load_config()
    segment = loaded["segment"]
    sam = loaded["segment"]["sam"]

    assert segment["backend"] == "classical_thermal"
    assert segment["classical_fallback_allowed"] is False
    assert sam["model"].startswith("checkpoints/")
    assert sam["model"].endswith(".pt")
    assert sam["failure_policy"] == "skip_frame"


def test_segment_backend_is_single_primary_choice(tmp_path):
    cfg = tmp_path / "bad-segment-backend.json"
    cfg.write_text(
        json.dumps({"segment": {"backend": ["intensity_band", "geometric"]}}),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc:
        load_config(cfg)

    assert "is not of type 'string'" in str(exc.value)


def test_classical_thermal_backend_keeps_full_frame_fallback_explicit(tmp_path):
    cfg = tmp_path / "classical-segment-without-fallback.json"
    cfg.write_text(
        json.dumps(
            {
                "segment": {
                    "backend": "classical_thermal",
                    "classical_fallback_allowed": False,
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_config(cfg)
    assert loaded["segment"]["backend"] == "classical_thermal"
    assert loaded["segment"]["classical_fallback_allowed"] is False

    cfg = tmp_path / "classical-segment-backend.json"
    cfg.write_text(
        json.dumps(
            {
                "segment": {
                    "backend": "classical_thermal",
                    "classical_fallback_allowed": True,
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_config(cfg)

    assert loaded["segment"]["backend"] == "classical_thermal"
    assert loaded["segment"]["classical_fallback_allowed"] is True


def test_sam_model_must_be_checkpoint_pt_path(tmp_path):
    cfg = tmp_path / "bad-sam-model.json"
    cfg.write_text(
        json.dumps({"segment": {"sam": {"model": "models/sam2_b.pth"}}}),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc:
        load_config(cfg)

    assert "does not match" in str(exc.value)
