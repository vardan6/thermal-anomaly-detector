"""Tests for the capabilities manifest (S8 `--describe`, design §5): the manifest
is derived from the schema + bundled config, exposes method-bearing steps, and is
emitted as valid JSON by the CLI."""

from __future__ import annotations

import json

from thermal_anomaly import __version__
from thermal_anomaly.cli import main
from thermal_anomaly.config import load_config, load_schema
from thermal_anomaly.registry import (
    DESCRIBE_VERSION,
    METHOD_KEYS,
    _RESEARCH_STUBS,
    describe_capabilities,
    method_choices,
)


def test_manifest_top_level_shape():
    m = describe_capabilities()
    assert m["tool"] == "thermal-anomaly"
    assert m["tool_version"] == __version__
    assert m["describe_version"] == DESCRIBE_VERSION
    assert {s["name"] for s in m["steps"]} == set(load_schema()["properties"])


def test_method_bearing_steps_expose_methods():
    steps = {s["name"]: s for s in describe_capabilities()["steps"]}
    for name in METHOD_KEYS:
        assert "methods" in steps[name]
    # Steps without a method list must not advertise one.
    assert "methods" not in steps["preprocess"]


def test_methods_reflect_enum_and_enabled_defaults():
    config = load_config()
    score = next(s for s in describe_capabilities()["steps"] if s["name"] == "score")
    by_name = {m["name"]: m["enabled_by_default"] for m in score["methods"]}
    enabled = set(config["score"]["fuse_channels"])
    # otsu is in the enum but off by default (ADR-0003); the fused ones are on.
    assert by_name["otsu"] is False
    for channel in enabled:
        assert by_name[channel] is True


def test_params_carry_defaults_and_skip_method_key():
    score = next(s for s in describe_capabilities()["steps"] if s["name"] == "score")
    paths = {p["path"] for p in score["params"]}
    assert "fuse_channels" not in paths  # surfaced as methods, not a param
    by_path = {p["path"]: p for p in score["params"]}
    # Nested params are flattened to dotted paths with their bundled default.
    assert by_path["zscore.z_thresh"]["default"] == load_config()["score"]["zscore"]["z_thresh"]
    assert by_path["zscore.z_thresh"]["type"] == "number"

    segment = next(s for s in describe_capabilities()["steps"] if s["name"] == "segment")
    segment_paths = {p["path"] for p in segment["params"]}
    assert "backend" not in segment_paths
    assert "classical_fallback_allowed" in segment_paths


def test_methods_have_implemented_field():
    steps = {s["name"]: s for s in describe_capabilities()["steps"]}
    for step_name in METHOD_KEYS:
        for m in steps[step_name]["methods"]:
            assert "implemented" in m, f"method {m['name']} in {step_name} missing 'implemented'"


def test_schema_methods_are_implemented():
    """All methods enumerated in the schema must be implemented=True."""
    steps = {s["name"]: s for s in describe_capabilities()["steps"]}
    for step_name in METHOD_KEYS:
        enum = method_choices(step_name)
        by_name = {m["name"]: m for m in steps[step_name]["methods"]}
        for name in enum:
            assert by_name[name]["implemented"] is True, f"{step_name}.{name} should be implemented"


def test_segment_backend_is_single_primary_surface():
    steps = {s["name"]: s for s in describe_capabilities()["steps"]}
    by_name = {m["name"]: m for m in steps["segment"]["methods"]}

    assert "sam_rgb" in method_choices("segment")
    assert "classical_thermal" in method_choices("segment")
    assert by_name["sam_rgb"]["implemented"] is True
    assert by_name["sam_rgb"]["enabled_by_default"] is False
    assert by_name["classical_thermal"]["implemented"] is True
    assert by_name["classical_thermal"]["enabled_by_default"] is True
    assert "sam" not in by_name


def test_research_stubs_are_not_implemented():
    """Research-only method stubs appear in --describe with implemented=False."""
    steps = {s["name"]: s for s in describe_capabilities()["steps"]}
    for step_name, stubs in _RESEARCH_STUBS.items():
        by_name = {m["name"]: m for m in steps[step_name]["methods"]}
        for stub in stubs:
            assert stub in by_name, f"stub {stub} missing from {step_name} methods"
            assert by_name[stub]["implemented"] is False
            assert by_name[stub]["enabled_by_default"] is False


def test_cli_describe_prints_valid_json(capsys):
    rc = main(["--describe"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["describe_version"] == DESCRIBE_VERSION
    assert out["steps"]


def test_cli_no_command_without_describe_exits_nonzero(capsys):
    try:
        main([])
    except SystemExit as exc:  # argparse error path
        assert exc.code != 0
    else:
        raise AssertionError("expected argparse to exit when no command given")
