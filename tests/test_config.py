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
