#!/usr/bin/env python3
"""Import completed A2b HITL click data into the correspondence pack."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any


DEFAULT_PACK = Path(__file__).with_name("a2b-panel-face-correspondence-pack.json")
USABLE_STATUSES = {"completed", "usable"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge completed A2b HITL click coordinates into the correspondence pack.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Input JSON formats:
  Mapping form:
    {
      "thermal/20260618_182612_756": {
        "near_left_1": {
          "rgb_xy_px": [123, 456],
          "thermal_xy_px": [78, 90],
          "status": "completed",
          "feature_kind": "panel_corner_or_grid_intersection"
        }
      }
    }

  Pack-like form:
    {
      "frames": [
        {
          "frame_id": "thermal/20260618_182612_756",
          "correspondence_slots": [
            {
              "slot_id": "near_left_1",
              "rgb_xy_px": [123, 456],
              "thermal_xy_px": [78, 90],
              "status": "completed"
            }
          ]
        }
      ]
    }

  Click-sheet export form:
    [
      {
        "frame_id": "thermal/20260618_182612_756",
        "slot_id": "near_left_1",
        "rgb_xy_px": [123, 456],
        "thermal_xy_px": [78, 90]
      }
    ]

When status is omitted and both coordinates are present, status defaults to
"completed". This helper checks ID matches and coordinate shape only; use
validate_a2b_correspondence_pack.py for full pack validation.
""",
    )
    parser.add_argument(
        "--pack",
        type=Path,
        default=DEFAULT_PACK,
        help=f"Pack JSON path. Default: {DEFAULT_PACK}",
    )
    parser.add_argument("--clicks", type=Path, required=True, help="Input click JSON to merge.")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output pack path. Default: update --pack in place.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing output.")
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


def normalize_clicks(data: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if isinstance(data, list):
        return normalize_records(data)

    root = require_mapping(data, "clicks JSON")
    if "frames" in root:
        return normalize_frames(root["frames"])
    return normalize_mapping(root)


def normalize_mapping(root: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    updates: dict[str, dict[str, dict[str, Any]]] = {}
    for frame_id, frame_value in root.items():
        frame_slots = require_mapping(frame_value, f"clicks[{frame_id!r}]")
        updates[str(frame_id)] = {}
        for slot_id, slot_value in frame_slots.items():
            updates[str(frame_id)][str(slot_id)] = require_mapping(
                slot_value, f"clicks[{frame_id!r}][{slot_id!r}]"
            )
    return updates


def normalize_frames(frames: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(frames, list):
        raise ValueError("clicks.frames must be a list")

    updates: dict[str, dict[str, dict[str, Any]]] = {}
    for frame_index, frame_value in enumerate(frames):
        frame = require_mapping(frame_value, f"clicks.frames[{frame_index}]")
        frame_id = frame.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(f"clicks.frames[{frame_index}].frame_id must be a non-empty string")

        slots = frame.get("correspondence_slots")
        if isinstance(slots, dict):
            slot_items = slots.items()
        elif isinstance(slots, list):
            slot_items = []
            for slot_index, slot_value in enumerate(slots):
                slot = require_mapping(
                    slot_value, f"clicks.frames[{frame_index}].correspondence_slots[{slot_index}]"
                )
                slot_id = slot.get("slot_id")
                if not isinstance(slot_id, str) or not slot_id:
                    raise ValueError(
                        f"clicks.frames[{frame_index}].correspondence_slots[{slot_index}].slot_id "
                        "must be a non-empty string"
                    )
                slot_items.append((slot_id, slot))
        else:
            raise ValueError(
                f"clicks.frames[{frame_index}].correspondence_slots must be a list or object"
            )

        frame_updates = updates.setdefault(frame_id, {})
        for slot_id, slot_value in slot_items:
            frame_updates[str(slot_id)] = require_mapping(
                slot_value, f"clicks.frames[{frame_index}].correspondence_slots[{slot_id!r}]"
            )
    return updates


def normalize_records(records: list[Any]) -> dict[str, dict[str, dict[str, Any]]]:
    updates: dict[str, dict[str, dict[str, Any]]] = {}
    for record_index, record_value in enumerate(records):
        record = require_mapping(record_value, f"clicks[{record_index}]")
        frame_id = record.get("frame_id")
        slot_id = record.get("slot_id")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(f"clicks[{record_index}].frame_id must be a non-empty string")
        if not isinstance(slot_id, str) or not slot_id:
            raise ValueError(f"clicks[{record_index}].slot_id must be a non-empty string")
        updates.setdefault(frame_id, {})[slot_id] = record
    return updates


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_coordinate(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list) or len(value) != 2 or not all(is_number(item) for item in value):
        raise ValueError(f"{label} must be a 2-number coordinate array")
    return value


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


def slot_index(frame: dict[str, Any], frame_id: str) -> dict[str, dict[str, Any]]:
    slots = frame.get("correspondence_slots")
    if not isinstance(slots, list):
        raise ValueError(f"{frame_id}: correspondence_slots must be a list")

    index: dict[str, dict[str, Any]] = {}
    for slot_number, slot_value in enumerate(slots):
        slot = require_mapping(slot_value, f"{frame_id}: correspondence_slots[{slot_number}]")
        slot_id = slot.get("slot_id")
        if not isinstance(slot_id, str) or not slot_id:
            raise ValueError(
                f"{frame_id}: correspondence_slots[{slot_number}].slot_id must be a non-empty string"
            )
        index[slot_id] = slot
    return index


def merge_clicks(
    pack: dict[str, Any], updates: dict[str, dict[str, dict[str, Any]]]
) -> tuple[int, int]:
    frames = frame_index(pack)
    changed_slots = 0

    for frame_id, frame_updates in updates.items():
        if frame_id not in frames:
            raise ValueError(f"unknown frame_id: {frame_id}")
        slots = slot_index(frames[frame_id], frame_id)

        for slot_id, update in frame_updates.items():
            if slot_id not in slots:
                raise ValueError(f"{frame_id}: unknown slot_id: {slot_id}")
            slot = slots[slot_id]
            before = copy.deepcopy(slot)

            for key in ("rgb_xy_px", "thermal_xy_px"):
                if key in update:
                    slot[key] = validate_coordinate(update[key], f"{frame_id}/{slot_id}: {key}")

            if "feature_kind" in update:
                feature_kind = update["feature_kind"]
                if not isinstance(feature_kind, str) or not feature_kind:
                    raise ValueError(f"{frame_id}/{slot_id}: feature_kind must be a non-empty string")
                slot["feature_kind"] = feature_kind

            if "status" in update:
                status = update["status"]
                if status not in USABLE_STATUSES:
                    raise ValueError(
                        f"{frame_id}/{slot_id}: status must be one of {sorted(USABLE_STATUSES)}"
                    )
                slot["status"] = status
            elif slot.get("rgb_xy_px") is not None and slot.get("thermal_xy_px") is not None:
                slot["status"] = "completed"

            if slot != before:
                changed_slots += 1

    correspondence_count = recompute_correspondences(pack)
    return changed_slots, correspondence_count


def recompute_correspondences(pack: dict[str, Any]) -> int:
    total = 0
    for frame in frame_index(pack).values():
        frame_id = str(frame.get("frame_id"))
        target = require_mapping(
            frame.get("register_config_target"), f"{frame_id}: register_config_target"
        )
        target["method"] = "correspondences"
        correspondences = []
        for slot in slot_index(frame, frame_id).values():
            if slot.get("status") in USABLE_STATUSES:
                rgb = slot.get("rgb_xy_px")
                thermal = slot.get("thermal_xy_px")
                if isinstance(rgb, list) and isinstance(thermal, list):
                    correspondences.append([rgb[0], rgb[1], thermal[0], thermal[1]])
        target["correspondences"] = correspondences
        total += len(correspondences)
    return total


def main() -> int:
    args = parse_args()
    out_path = args.out or args.pack

    try:
        pack = require_mapping(load_json(args.pack, "pack"), "pack JSON")
        updates = normalize_clicks(load_json(args.clicks, "clicks"))
        changed_slots, correspondence_count = merge_clicks(pack, updates)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            f"dry run: would update {changed_slots} slot(s) and write "
            f"{correspondence_count} register correspondence(s) to {out_path}"
        )
        return 0

    try:
        out_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"failed to write {out_path}: {exc}", file=sys.stderr)
        return 1

    print(
        f"updated {changed_slots} slot(s) and wrote "
        f"{correspondence_count} register correspondence(s) to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
