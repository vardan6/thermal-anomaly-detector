#!/usr/bin/env python3
"""Validate the A2b correspondence evidence-pack structure."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


EXPECTED_BANDS = {"near", "mid", "far"}
EXPECTED_SIDES = {"left", "right"}
MISSING_STATUS = "missing_hitl_click"
USABLE_STATUSES = {"completed", "usable"}
DEFAULT_PACK = Path(__file__).with_name("a2b-panel-face-correspondence-pack.json")
USAGE = "usage: validate_a2b_correspondence_pack.py [--summary-json PATH] [pack.json]"


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def repo_root_for(path: Path) -> Path:
    for parent in [path.resolve().parent, *path.resolve().parents]:
        if (parent / ".git").exists():
            return parent
    return Path.cwd()


def resolve_pack_path(argv: list[str]) -> Path:
    path, _summary_path = parse_args(argv)
    return path


def parse_args(argv: list[str]) -> tuple[Path, Path | None]:
    pack_paths: list[str] = []
    summary_path: Path | None = None
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "--summary-json":
            index += 1
            if index >= len(argv):
                raise ValueError(USAGE)
            summary_path = Path(argv[index])
        elif arg.startswith("--summary-json="):
            summary_path = Path(arg.split("=", 1)[1])
        elif arg.startswith("-"):
            raise ValueError(USAGE)
        else:
            pack_paths.append(arg)
        index += 1

    if len(pack_paths) > 1:
        raise ValueError(USAGE)
    return (Path(pack_paths[0]) if pack_paths else DEFAULT_PACK, summary_path)


def require_mapping(value: Any, label: str, errors: list[str]) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    errors.append(f"{label} must be an object")
    return {}


def require_list(value: Any, label: str, errors: list[str]) -> list[Any]:
    if isinstance(value, list):
        return value
    errors.append(f"{label} must be a list")
    return []


def sorted_repr(values: set[Any]) -> list[str]:
    return sorted(repr(value) for value in values)


def validate_geometry(pack: dict[str, Any], errors: list[str]) -> dict[str, dict[str, float]]:
    geometry = require_mapping(pack.get("image_geometry_px"), "image_geometry_px", errors)
    result: dict[str, dict[str, float]] = {}

    for image_kind in ("rgb", "thermal"):
        image_geometry = require_mapping(
            geometry.get(image_kind), f"image_geometry_px.{image_kind}", errors
        )
        width = image_geometry.get("width")
        height = image_geometry.get("height")
        if not is_number(width) or width <= 0:
            errors.append(f"image_geometry_px.{image_kind}.width must be a positive number")
        if not is_number(height) or height <= 0:
            errors.append(f"image_geometry_px.{image_kind}.height must be a positive number")
        if is_number(width) and is_number(height) and width > 0 and height > 0:
            result[image_kind] = {"width": float(width), "height": float(height)}

    return result


def validate_frame_path(frame: dict[str, Any], key: str, frame_id: str, root: Path, errors: list[str]) -> None:
    value = frame.get(key)
    if not isinstance(value, str) or not value:
        errors.append(f"{frame_id}: {key} must be a non-empty path string")
        return

    path = Path(value)
    candidate = path if path.is_absolute() else root / path
    if not candidate.exists():
        errors.append(f"{frame_id}: {key} does not exist: {value}")


def validate_coordinate(
    value: Any,
    label: str,
    geometry: dict[str, float],
    errors: list[str],
) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 2 or not all(is_number(item) for item in value):
        errors.append(f"{label} must be a 2-number coordinate array")
        return None

    x = float(value[0])
    y = float(value[1])
    if not 0 <= x < geometry["width"] or not 0 <= y < geometry["height"]:
        errors.append(
            f"{label} must be inside image geometry "
            f"0<=x<{geometry['width']:g}, 0<=y<{geometry['height']:g}; found [{x:g}, {y:g}]"
        )
    return [value[0], value[1]]


def validate_slot(
    slot: Any,
    frame_id: str,
    index: int,
    geometry: dict[str, dict[str, float]],
    errors: list[str],
) -> list[Any] | None:
    label = f"{frame_id}: correspondence_slots[{index}]"
    slot_data = require_mapping(slot, label, errors)
    if not slot_data:
        return None

    for key in ("slot_id", "depth_band", "side", "status", "feature_kind"):
        if key not in slot_data:
            errors.append(f"{label}: missing {key}")

    slot_id = slot_data.get("slot_id", f"<slot {index}>")
    slot_label = f"{frame_id}: slot {slot_id}"

    if slot_data.get("depth_band") not in EXPECTED_BANDS:
        errors.append(f"{slot_label}: depth_band must be one of {sorted(EXPECTED_BANDS)}")
    if slot_data.get("side") not in EXPECTED_SIDES:
        errors.append(f"{slot_label}: side must be one of {sorted(EXPECTED_SIDES)}")
    if not isinstance(slot_data.get("slot_id"), str) or not slot_data.get("slot_id"):
        errors.append(f"{label}: slot_id must be a non-empty string")
    if not isinstance(slot_data.get("feature_kind"), str) or not slot_data.get("feature_kind"):
        errors.append(f"{slot_label}: feature_kind must be a non-empty string")

    status = slot_data.get("status")
    rgb_xy = slot_data.get("rgb_xy_px")
    thermal_xy = slot_data.get("thermal_xy_px")

    if status == MISSING_STATUS:
        if rgb_xy is not None or thermal_xy is not None:
            errors.append(f"{slot_label}: missing_hitl_click requires null rgb_xy_px and thermal_xy_px")
        return None

    if status not in USABLE_STATUSES:
        errors.append(
            f"{slot_label}: status must be {MISSING_STATUS!r}, "
            f"{' or '.join(repr(status) for status in sorted(USABLE_STATUSES))}"
        )
        return None

    rgb = validate_coordinate(rgb_xy, f"{slot_label}: rgb_xy_px", geometry["rgb"], errors)
    thermal = validate_coordinate(
        thermal_xy, f"{slot_label}: thermal_xy_px", geometry["thermal"], errors
    )
    if rgb is None or thermal is None:
        return None
    return [rgb[0], rgb[1], thermal[0], thermal[1]]


def has_completed_coordinates(slot: Any) -> bool:
    if not isinstance(slot, dict) or slot.get("status") not in USABLE_STATUSES:
        return False
    rgb_xy = slot.get("rgb_xy_px")
    thermal_xy = slot.get("thermal_xy_px")
    return (
        isinstance(rgb_xy, list)
        and len(rgb_xy) == 2
        and all(is_number(item) for item in rgb_xy)
        and isinstance(thermal_xy, list)
        and len(thermal_xy) == 2
        and all(is_number(item) for item in thermal_xy)
    )


def timing_is_complete(frame: Any) -> bool:
    if not isinstance(frame, dict):
        return False
    timing = frame.get("bounded_offset")
    return isinstance(timing, dict) and is_number(timing.get("offset_bound_ms"))


def completed_timing_count(frames: list[Any]) -> int:
    return sum(1 for frame in frames if timing_is_complete(frame))


def build_summary(
    frames: list[Any],
    per_frame: list[dict[str, Any]],
    errors: list[str],
) -> dict[str, Any]:
    return {
        "total_frame_count": len(frames),
        "total_completed_correspondence_count": sum(
            frame["completed_correspondence_count"] for frame in per_frame
        ),
        "completed_timing_count": completed_timing_count(frames),
        "frames": per_frame,
        "overall_ready": bool(per_frame) and all(frame["ready"] for frame in per_frame) and not errors,
        "validation_error_count": len(errors),
    }


def write_summary_json(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> int:
    errors: list[str] = []
    try:
        path, summary_path = parse_args(sys.argv)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    try:
        pack = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"failed to read {path}: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"failed to parse {path}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(pack, dict):
        print("pack must be a JSON object", file=sys.stderr)
        return 1

    root = repo_root_for(path)
    if pack.get("method") != "correspondences":
        errors.append("pack.method must be 'correspondences'")

    geometry = validate_geometry(pack, errors)
    frames = require_list(pack.get("frames"), "frames", errors)
    if len(frames) != 5:
        errors.append(f"expected 5 frames, found {len(frames)}")

    completed_count = 0
    per_frame_summary: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(frames):
        frame_data = require_mapping(frame, f"frames[{frame_index}]", errors)
        if not frame_data:
            per_frame_summary.append(
                {
                    "frame_id": f"<invalid frame at index {frame_index}>",
                    "completed_correspondence_count": 0,
                    "timing_complete": False,
                    "ready": False,
                }
            )
            continue

        frame_id = frame_data.get("frame_id", f"<missing frame_id at index {frame_index}>")
        if not isinstance(frame_data.get("frame_id"), str) or not frame_data.get("frame_id"):
            errors.append(f"frames[{frame_index}]: frame_id must be a non-empty string")

        validate_frame_path(frame_data, "rgb_path", str(frame_id), root, errors)
        validate_frame_path(frame_data, "thermal_path", str(frame_id), root, errors)

        slots = require_list(frame_data.get("correspondence_slots"), f"{frame_id}: correspondence_slots", errors)
        if not 8 <= len(slots) <= 12:
            errors.append(f"{frame_id}: expected 8-12 slots, found {len(slots)}")

        slot_mappings = [slot for slot in slots if isinstance(slot, dict)]
        bands = {slot.get("depth_band") for slot in slot_mappings}
        sides = {slot.get("side") for slot in slot_mappings}
        if bands != EXPECTED_BANDS:
            errors.append(f"{frame_id}: expected bands {sorted_repr(EXPECTED_BANDS)}, found {sorted_repr(bands)}")
        if sides != EXPECTED_SIDES:
            errors.append(f"{frame_id}: expected sides {sorted_repr(EXPECTED_SIDES)}, found {sorted_repr(sides)}")

        timing = require_mapping(frame_data.get("bounded_offset"), f"{frame_id}: bounded_offset", errors)
        if "status" not in timing or "offset_bound_ms" not in timing:
            errors.append(f"{frame_id}: bounded_offset must include status and offset_bound_ms")

        target = require_mapping(
            frame_data.get("register_config_target"), f"{frame_id}: register_config_target", errors
        )
        if target.get("method") != "correspondences":
            errors.append(f"{frame_id}: register_config_target.method must be 'correspondences'")
        target_correspondences = require_list(
            target.get("correspondences"),
            f"{frame_id}: register_config_target.correspondences",
            errors,
        )

        expected_correspondences: list[list[Any]] = []
        if "rgb" in geometry and "thermal" in geometry:
            for slot_index, slot in enumerate(slots):
                correspondence = validate_slot(slot, str(frame_id), slot_index, geometry, errors)
                if correspondence is not None:
                    expected_correspondences.append(correspondence)

        frame_completed_count = sum(1 for slot in slots if has_completed_coordinates(slot))
        frame_timing_complete = timing_is_complete(frame_data)
        per_frame_summary.append(
            {
                "frame_id": str(frame_id),
                "completed_correspondence_count": frame_completed_count,
                "timing_complete": frame_timing_complete,
                "ready": frame_timing_complete and frame_completed_count >= 8,
            }
        )
        completed_count += len(expected_correspondences)
        if target_correspondences != expected_correspondences:
            errors.append(
                f"{frame_id}: register_config_target.correspondences must exactly match "
                "completed/usable slots as [rgb_x, rgb_y, thermal_x, thermal_y]"
            )

    if summary_path is not None:
        summary = build_summary(frames, per_frame_summary, errors)
        try:
            write_summary_json(summary_path, summary)
        except OSError as exc:
            print(f"failed to write {summary_path}: {exc}", file=sys.stderr)
            return 1

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    slot_count = sum(
        len(frame.get("correspondence_slots", []))
        for frame in frames
        if isinstance(frame, dict) and isinstance(frame.get("correspondence_slots"), list)
    )
    print(
        f"ok: {len(frames)} frames, {slot_count} slots, "
        f"{completed_count} completed, {completed_timing_count(frames)} timing-complete"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
