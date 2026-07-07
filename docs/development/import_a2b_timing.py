#!/usr/bin/env python3
"""Import bounded timing evidence into the A2b correspondence pack."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any


DEFAULT_PACK = Path(__file__).with_name("a2b-panel-face-correspondence-pack.json")
ALLOWED_BOUNDED_OFFSET_FIELDS = {"status", "offset_bound_ms", "motion_px_at_bound", "evidence"}
NUMBER_OR_NULL_FIELDS = {"offset_bound_ms", "motion_px_at_bound"}
STRING_FIELDS = {"status", "evidence"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge observed bounded timing evidence into the A2b correspondence pack.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Input JSON formats:
  Mapping form:
    {
      "thermal/20260618_182612_756": {
        "status": "bounded_by_capture_metadata",
        "offset_bound_ms": 33.3,
        "motion_px_at_bound": 1.2,
        "evidence": "Observed capture metadata bound for this frame pair."
      }
    }

  Pack-like form:
    {
      "frames": [
        {
          "frame_id": "thermal/20260618_182612_756",
          "bounded_offset": {
            "offset_bound_ms": 33.3,
            "motion_px_at_bound": null
          }
        }
      ]
    }

Only supplied bounded_offset fields are merged. This helper records observed
evidence; it does not assert that timing evidence is complete.
""",
    )
    parser.add_argument(
        "--pack",
        type=Path,
        default=DEFAULT_PACK,
        help=f"Pack JSON path. Default: {DEFAULT_PACK}",
    )
    parser.add_argument("--timing", type=Path, required=True, help="Input timing JSON to merge.")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output pack path. Default: update --pack in place.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report changes without writing output."
    )
    return parser.parse_args()


def load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"failed to read {label} {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse {label} {path}: {exc}") from exc


def require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_bounded_offset(value: Any, label: str) -> dict[str, Any]:
    bounded_offset = require_mapping(value, label)
    unknown_fields = sorted(set(bounded_offset) - ALLOWED_BOUNDED_OFFSET_FIELDS)
    if unknown_fields:
        raise ValueError(f"{label} has unknown field(s): {', '.join(unknown_fields)}")

    for field in NUMBER_OR_NULL_FIELDS:
        if field in bounded_offset and bounded_offset[field] is not None and not is_number(
            bounded_offset[field]
        ):
            raise ValueError(f"{label}.{field} must be a number or null")

    for field in STRING_FIELDS:
        if field in bounded_offset and not isinstance(bounded_offset[field], str):
            raise ValueError(f"{label}.{field} must be a string")

    return bounded_offset


def normalize_timing(data: Any) -> dict[str, dict[str, Any]]:
    root = require_mapping(data, "timing JSON")
    if "frames" in root:
        return normalize_frames(root["frames"])
    return normalize_mapping(root)


def normalize_mapping(root: dict[str, Any]) -> dict[str, dict[str, Any]]:
    updates: dict[str, dict[str, Any]] = {}
    for frame_id, bounded_offset in root.items():
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("timing frame_id keys must be non-empty strings")
        updates[frame_id] = validate_bounded_offset(
            bounded_offset, f"timing[{frame_id!r}].bounded_offset"
        )
    return updates


def normalize_frames(frames: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(frames, list):
        raise ValueError("timing.frames must be a list")

    updates: dict[str, dict[str, Any]] = {}
    for frame_index, frame_value in enumerate(frames):
        frame = require_mapping(frame_value, f"timing.frames[{frame_index}]")
        frame_id = frame.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(f"timing.frames[{frame_index}].frame_id must be a non-empty string")
        if "bounded_offset" not in frame:
            raise ValueError(f"timing.frames[{frame_index}].bounded_offset is required")
        updates[frame_id] = validate_bounded_offset(
            frame["bounded_offset"], f"timing.frames[{frame_index}].bounded_offset"
        )
    return updates


def frame_index(pack: dict[str, Any]) -> dict[str, dict[str, Any]]:
    frames = pack.get("frames")
    if not isinstance(frames, list):
        raise ValueError("pack.frames must be a list")

    index: dict[str, dict[str, Any]] = {}
    for frame_number, frame_value in enumerate(frames):
        frame = require_mapping(frame_value, f"pack.frames[{frame_number}]")
        frame_id = frame.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(f"pack.frames[{frame_number}].frame_id must be a non-empty string")
        index[frame_id] = frame
    return index


def merge_timing(pack: dict[str, Any], updates: dict[str, dict[str, Any]]) -> int:
    frames = frame_index(pack)
    changed_frames = 0

    for frame_id, update in updates.items():
        if frame_id not in frames:
            raise ValueError(f"unknown frame_id: {frame_id}")

        frame = frames[frame_id]
        bounded_offset = require_mapping(frame.get("bounded_offset"), f"{frame_id}: bounded_offset")
        before = copy.deepcopy(bounded_offset)
        bounded_offset.update(update)

        if bounded_offset != before:
            changed_frames += 1

    return changed_frames


def main() -> int:
    args = parse_args()
    out_path = args.out or args.pack

    try:
        pack = require_mapping(load_json(args.pack, "pack"), "pack JSON")
        updates = normalize_timing(load_json(args.timing, "timing"))
        changed_frames = merge_timing(pack, updates)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"dry run: would update {changed_frames} frame timing record(s) in {out_path}")
        return 0

    try:
        out_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"failed to write {out_path}: {exc}", file=sys.stderr)
        return 1

    print(f"updated {changed_frames} frame timing record(s) in {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
