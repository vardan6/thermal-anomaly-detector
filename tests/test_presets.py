from pathlib import Path

from thermal_anomaly.config import load_config


def test_all_presets_load_against_schema():
    preset_dir = Path(__file__).resolve().parents[1] / "presets"
    preset_files = sorted(preset_dir.glob("*.json"))
    assert preset_files

    for preset in preset_files:
        config = load_config(preset)
        assert config["score"]["fuse_channels"], preset.name


def test_sam_q1_presets_cover_required_prompt_modes():
    preset_dir = Path(__file__).resolve().parents[1] / "presets"

    solar = load_config(preset_dir / "sam-q1-solar-panel.json")
    photovoltaic = load_config(preset_dir / "sam-q1-photovoltaic-module.json")
    exemplar = load_config(preset_dir / "sam-q1-image-exemplar.json")

    assert solar["segment"]["backend"] == "sam_rgb"
    assert solar["segment"]["sam"]["prompt_mode"] == "text"
    assert solar["segment"]["sam"]["text_prompts"] == ["solar panel"]
    assert solar["output"]["sample_count"] == 5

    assert photovoltaic["segment"]["sam"]["prompt_mode"] == "text"
    assert photovoltaic["segment"]["sam"]["text_prompts"] == ["photovoltaic module"]
    assert photovoltaic["output"]["sample_count"] == 5

    assert exemplar["segment"]["backend"] == "sam_rgb"
    assert exemplar["segment"]["sam"]["prompt_mode"] == "box_exemplar"
    assert exemplar["segment"]["sam"]["text_prompts"] == []
    assert exemplar["output"]["sample_count"] == 5
