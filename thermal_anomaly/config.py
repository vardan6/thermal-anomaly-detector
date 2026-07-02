"""Configuration loading and validation (design §4, ADR-0005).

`config.json` + `config.schema.json` are the canonical source of truth. The
loader also accepts YAML (parsed to the same object). The bundled config enables
zero-config runs; a user config is shallow-merged over the defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = _PACKAGE_DIR / "config.json"
SCHEMA_PATH = _PACKAGE_DIR / "config.schema.json"


class ConfigError(Exception):
    """Raised for any config load or validation failure (clean user-facing message)."""


def _read_structured(path: Path) -> dict[str, Any]:
    """Parse JSON or YAML by suffix (both yield the same object model)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}: {path}")
    return data


def load_schema() -> dict[str, Any]:
    return _read_structured(SCHEMA_PATH)


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursive shallow-per-section merge: user values override defaults."""
    merged = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate_loader_extensions(config: dict[str, Any]) -> None:
    """Thermal and RGB suffixes must be disjoint so discovery stays unambiguous."""
    loader = config.get("loader", {})
    thermal = {str(ext).lower() for ext in loader.get("thermal_extensions", [])}
    rgb = {str(ext).lower() for ext in loader.get("rgb_extensions", [])}
    overlap = sorted(thermal & rgb)
    if overlap:
        raise ConfigError(
            "Config loader error: thermal_extensions and rgb_extensions must be disjoint; "
            f"overlap: {', '.join(overlap)}"
        )


def load_config(user_config: Path | None = None) -> dict[str, Any]:
    """Return the effective config: bundled defaults with an optional user
    config merged over them, validated against the JSON Schema."""
    try:
        config = _read_structured(DEFAULT_CONFIG_PATH)
        if user_config is not None:
            try:
                over = _read_structured(Path(user_config))
            except FileNotFoundError:
                raise ConfigError(f"Config file not found: {user_config}") from None
            except (json.JSONDecodeError, ValueError) as exc:
                raise ConfigError(f"Config parse error in {user_config}: {exc}") from exc
            except yaml.YAMLError as exc:
                raise ConfigError(f"Config YAML error in {user_config}: {exc}") from exc
            config = _merge(config, over)
        jsonschema.validate(instance=config, schema=load_schema())
    except jsonschema.ValidationError as exc:
        raise ConfigError(f"Config schema error: {exc.message}") from exc
    _validate_loader_extensions(config)
    return config
