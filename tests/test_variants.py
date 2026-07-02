"""Tests for the variant runner (`--methods`, design §2): variant resolution,
output-dir layout, config substitution (shared upstream untouched), and the
unknown-method error path. Also covers P3-2 config identity and P3-3 preset
save (--label, --save-config, config_hash in manifest)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pytest

from thermal_anomaly.cli import (
    DEFAULT_VARIANT_ID,
    MANIFEST_SCHEMA_VERSION,
    Variant,
    _config_hash,
    _resolve_variants,
)
from thermal_anomaly.config import ConfigError, load_config


def _args(methods):
    return argparse.Namespace(methods=methods)


def test_no_methods_is_single_default_at_root(tmp_path):
    config = load_config()
    variants = _resolve_variants(_args(None), config, tmp_path)
    assert len(variants) == 1
    v = variants[0]
    assert v.variant_id == DEFAULT_VARIANT_ID
    assert v.out_dir == tmp_path  # unchanged single-run behavior: outputs at root
    assert v.fuse_channels == config["score"]["fuse_channels"]


def test_methods_fan_out_into_subdirs_plus_default(tmp_path):
    config = load_config()
    variants = _resolve_variants(_args("zscore,white_tophat"), config, tmp_path)
    ids = [v.variant_id for v in variants]
    assert ids == ["zscore", "white_tophat", DEFAULT_VARIANT_ID]
    by_id = {v.variant_id: v for v in variants}
    # Each requested method is a single-channel variant under its own subdir.
    assert by_id["zscore"].fuse_channels == ["zscore"]
    assert by_id["zscore"].out_dir == tmp_path / "zscore"
    # The default ensemble carries the bundled fusion, under <out>/default/.
    assert by_id[DEFAULT_VARIANT_ID].fuse_channels == config["score"]["fuse_channels"]
    assert by_id[DEFAULT_VARIANT_ID].out_dir == tmp_path / DEFAULT_VARIANT_ID


def test_duplicate_methods_collapse(tmp_path):
    variants = _resolve_variants(_args("zscore,zscore"), load_config(), tmp_path)
    assert [v.variant_id for v in variants] == ["zscore", DEFAULT_VARIANT_ID]


def test_unknown_method_raises_configerror(tmp_path):
    with pytest.raises(ConfigError) as exc:
        _resolve_variants(_args("zscore,bogus"), load_config(), tmp_path)
    assert "bogus" in str(exc.value)


def test_variant_config_substitutes_fusion_without_mutating_base():
    config = load_config()
    original = list(config["score"]["fuse_channels"])
    v = Variant("otsu", ["otsu"], Path("/tmp/out"))
    vcfg = v.config(config)
    assert vcfg["score"]["fuse_channels"] == ["otsu"]
    assert config["score"]["fuse_channels"] == original  # shared base untouched
    # Non-score sections are shared by reference (cheap; never mutated).
    assert vcfg["segment"] is config["segment"]


# --- P3-2: config identity ---

def test_config_hash_is_stable_and_hex():
    config = load_config()
    h1 = _config_hash(config)
    h2 = _config_hash(config)
    assert h1 == h2
    assert len(h1) == 64
    assert all(c in "0123456789abcdef" for c in h1)


def test_config_hash_changes_with_config():
    config = load_config()
    mutated = copy.deepcopy(config)
    mutated["score"]["zscore"]["z_thresh"] = 999.0
    assert _config_hash(config) != _config_hash(mutated)


def test_variant_config_hashes_diverge_with_distinct_effective_configs(tmp_path):
    config = load_config()
    variants = _resolve_variants(_args("zscore,white_tophat"), config, tmp_path)
    hashes = {_config_hash(variant.config(config)) for variant in variants}
    assert len(hashes) == len(variants)


def test_manifest_schema_version():
    assert MANIFEST_SCHEMA_VERSION == 5


# --- P3-3: preset save (--save-config) ---

def test_save_config_writes_valid_json(tmp_path):
    from thermal_anomaly.cli import main
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    save_path = tmp_path / "preset.json"
    # Empty img dir → 0 frames; --save-config fires before the pipeline loop.
    rc = main([
        "run", "--input", str(img_dir),
        "--out", str(tmp_path / "out"),
        "--save-config", str(save_path),
    ])
    assert rc == 0
    assert save_path.exists()
    saved = json.loads(save_path.read_text(encoding="utf-8"))
    assert "score" in saved and "preprocess" in saved
    # Saved config must round-trip through the hash function.
    assert len(_config_hash(saved)) == 64
