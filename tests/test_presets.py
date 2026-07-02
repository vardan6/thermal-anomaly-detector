from pathlib import Path

from thermal_anomaly.config import load_config


def test_all_presets_load_against_schema():
    preset_dir = Path(__file__).resolve().parents[1] / "presets"
    preset_files = sorted(preset_dir.glob("*.json"))
    assert preset_files

    for preset in preset_files:
        config = load_config(preset)
        assert config["score"]["fuse_channels"], preset.name
