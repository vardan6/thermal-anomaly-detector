"""Capabilities registry (design §2/§5/§7, ADR-0006): exports the pipeline's
steps × methods × params × defaults as a JSON-serialisable manifest.

This is the `--describe` web-readiness contract — it backs the future column
board (column = step, checkbox = method) and config-form generation. There is
one source of truth for every fact here: parameter shape/constraints/docs come
from `config.schema.json`, defaults come from the bundled `config.json`, and the
selectable method lists are the enum members of each method-bearing step. Nothing
is hand-duplicated, so the manifest cannot drift from the validated config.

Round 1 runs the default ensemble only; this manifest makes the latent
`preprocess × segmenter × scorer` choice space explicit for the variant runner
and the UI without changing the run path.
"""

from __future__ import annotations

from typing import Any

from . import __version__
from .config import load_config, load_schema

DESCRIBE_VERSION = 2

# Steps whose method set is user-selectable. Multi-select keys store an array in
# config/schema; single-primary keys store a scalar enum. Other steps are a
# single fixed pipeline (no method choice in round 1).
METHOD_KEYS: dict[str, str] = {
    "segment": "backend",
    "score": "fuse_channels",
}

# Research-only methods not yet implemented: surfaced in --describe with
# implemented=False so the column board can render a "research only" badge.
# These are never selectable via --methods; they appear after schema methods.
_RESEARCH_STUBS: dict[str, list[str]] = {
    "score": ["anomalib_patchcore", "padim", "autoencoder", "saliency"],
}

# JSON-Schema keywords surfaced verbatim as form constraints when present.
_CONSTRAINT_KEYS = (
    "enum",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
)


def _enum_values(schema: dict[str, Any]) -> list[str]:
    """Read method enums from either a direct enum or the schema's first-class refs."""
    if "enum" in schema:
        return list(schema["enum"])
    items = schema.get("items", {})
    if "enum" in items:
        return list(items["enum"])
    for branch in items.get("anyOf", []):
        ref = branch.get("$ref")
        if ref == "#/$defs/coreScorer":
            defs = load_schema().get("$defs", {})
            return list(defs.get("coreScorer", {}).get("enum", []))
    return []


def _enabled_values(value: Any) -> set[str]:
    """Normalize a scalar method choice or multi-select list to enabled names."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {item for item in value if isinstance(item, str)}
    return set()


def _leaf_param(path: str, prop: dict[str, Any], default: Any) -> dict[str, Any]:
    """A single tunable parameter: dotted path, type, default, doc, constraints."""
    param: dict[str, Any] = {
        "path": path,
        "type": prop.get("type"),
        "default": default,
        "description": prop.get("description", ""),
    }
    for key in _CONSTRAINT_KEYS:
        if key in prop:
            param[key] = prop[key]
    return param


def _walk_params(
    properties: dict[str, Any],
    config: dict[str, Any],
    *,
    skip: str | None = None,
    prefix: str = "",
) -> list[dict[str, Any]]:
    """Flatten a step's schema properties into leaf params (dotted paths),
    skipping the method-list key (surfaced separately as `methods`)."""
    params: list[dict[str, Any]] = []
    for name, prop in properties.items():
        if prefix == "" and name == skip:
            continue
        path = f"{prefix}{name}"
        default = config.get(name) if isinstance(config, dict) else None
        # An object with declared sub-properties is a param group: recurse.
        # An object with only additionalProperties (e.g. maps_to) is a leaf map.
        if prop.get("type") == "object" and "properties" in prop:
            params.extend(
                _walk_params(
                    prop["properties"],
                    default if isinstance(default, dict) else {},
                    prefix=f"{path}.",
                )
            )
        else:
            params.append(_leaf_param(path, prop, default))
    return params


def method_choices(step: str) -> list[str]:
    """Every selectable method name for a method-bearing step (the schema enum) —
    the authoritative choice list for `--methods` validation and the column board."""
    key = METHOD_KEYS[step]
    schema = load_schema()["properties"][step]["properties"][key]
    return _enum_values(schema)


def _step_methods(step: str, step_schema: dict[str, Any], step_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Selectable methods for a method-bearing step, with default-on and implemented state.
    Schema methods are implemented=True; research stubs are implemented=False."""
    key = METHOD_KEYS[step]
    enum = _enum_values(step_schema["properties"][key])
    enabled = _enabled_values(step_config.get(key))
    methods = [
        {"name": name, "enabled_by_default": name in enabled, "implemented": True}
        for name in enum
    ]
    for stub in _RESEARCH_STUBS.get(step, []):
        methods.append({"name": stub, "enabled_by_default": False, "implemented": False})
    return methods


def describe_capabilities(
    config: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the capabilities manifest from the schema (shape) and config
    (defaults). Pass neither argument to describe the bundled defaults."""
    config = load_config() if config is None else config
    schema = load_schema() if schema is None else schema

    steps: list[dict[str, Any]] = []
    for name, step_schema in schema.get("properties", {}).items():
        step_config = config.get(name, {})
        step: dict[str, Any] = {
            "name": name,
            "description": step_schema.get("description", ""),
            "params": _walk_params(
                step_schema.get("properties", {}),
                step_config,
                skip=METHOD_KEYS.get(name),
            ),
        }
        if name in METHOD_KEYS:
            step["methods"] = _step_methods(name, step_schema, step_config)
        steps.append(step)

    return {
        "tool": "thermal-anomaly",
        "tool_version": __version__,
        "describe_version": DESCRIBE_VERSION,
        "config_schema": "config.schema.json",
        "steps": steps,
    }
