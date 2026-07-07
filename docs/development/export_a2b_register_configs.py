#!/usr/bin/env python3
"""Export A2b registration configs from the HITL correspondence pack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PACK = SCRIPT_DIR / "a2b-panel-face-correspondence-pack.json"
DEFAULT_OUT = SCRIPT_DIR / "a2b-register-configs.json"
MIN_READY_CORRESPONDENCES = 8
UNUSABLE_STATUSES = {
    "missing",
    "missing_hitl_click",
    "needs_hitl",
    "pending",
    "rejected",
    "invalid",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-frame A2b correspondence registration configs."
    )
    parser.add_argument(
        "--pack",
        type=Path,
        default=DEFAULT_PACK,
        help=f"Input correspondence pack JSON (default: {DEFAULT_PACK})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSON path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print JSON to stdout instead of writing --out.",
    )
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help=(
            "Fail without writing or printing unless every frame has "
            "bounded timing and at least 8 usable correspondences."
        ),
    )
    return parser.parse_args()


def is_coordinate_pair(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(coord, int | float) and not isinstance(coord, bool) for coord in value)
    )


def is_usable_slot(slot: dict[str, Any]) -> bool:
    if not is_coordinate_pair(slot.get("rgb_xy_px")):
        return False
    if not is_coordinate_pair(slot.get("thermal_xy_px")):
        return False

    status = slot.get("status")
    if isinstance(status, str) and status.strip().lower() in UNUSABLE_STATUSES:
        return False
    return True


def export_correspondence(slot: dict[str, Any]) -> list[Any]:
    rgb_x, rgb_y = slot["rgb_xy_px"]
    thermal_x, thermal_y = slot["thermal_xy_px"]
    return [rgb_x, rgb_y, thermal_x, thermal_y]


def export_frame(frame: dict[str, Any]) -> dict[str, Any]:
    correspondences = [
        export_correspondence(slot)
        for slot in frame.get("correspondence_slots", [])
        if isinstance(slot, dict) and is_usable_slot(slot)
    ]

    bounded_offset = frame.get("bounded_offset", {})
    output: dict[str, Any] = {
        "thermal_path": frame.get("thermal_path"),
        "rgb_path": frame.get("rgb_path"),
        "register": {
            "method": "correspondences",
            "correspondences": correspondences,
        },
        "bounded_offset": bounded_offset,
    }

    warnings = []
    frame_id = frame.get("frame_id", "<missing frame_id>")
    if len(correspondences) < 4:
        warnings.append(
            f"{frame_id}: fewer than 4 completed correspondences "
            f"({len(correspondences)} found)"
        )
    if not isinstance(bounded_offset, dict) or bounded_offset.get("offset_bound_ms") is None:
        warnings.append(f"{frame_id}: bounded_offset.offset_bound_ms is null or missing")
    if warnings:
        output["warnings"] = warnings

    return output


def export_pack(pack: dict[str, Any]) -> dict[str, Any]:
    frames = pack.get("frames", [])
    if not isinstance(frames, list):
        raise ValueError("pack.frames must be a list")

    exported: dict[str, Any] = {}
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("each pack frame must be an object")
        frame_id = frame.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("each pack frame must include a non-empty frame_id")
        exported[frame_id] = export_frame(frame)
    return exported


def readiness_warnings(exported: dict[str, Any]) -> list[str]:
    warnings = []
    for frame_id, frame in exported.items():
        problems = []
        bounded_offset = frame.get("bounded_offset")
        if not isinstance(bounded_offset, dict) or bounded_offset.get("offset_bound_ms") is None:
            problems.append("bounded_offset.offset_bound_ms is null or missing")

        correspondences = frame.get("register", {}).get("correspondences", [])
        correspondence_count = len(correspondences) if isinstance(correspondences, list) else 0
        if correspondence_count < MIN_READY_CORRESPONDENCES:
            problems.append(
                f"{correspondence_count} usable correspondences "
                f"(<{MIN_READY_CORRESPONDENCES})"
            )

        if problems:
            warnings.append(f"{frame_id}: not ready: {'; '.join(problems)}")
    return warnings


def main() -> int:
    args = parse_args()
    pack = json.loads(args.pack.read_text(encoding="utf-8"))
    if not isinstance(pack, dict):
        raise ValueError("pack root must be an object")

    exported = export_pack(pack)
    if args.require_ready:
        warnings = readiness_warnings(exported)
        if warnings:
            print("A2b registration configs are not ready:", file=sys.stderr)
            for warning in warnings:
                print(f"- {warning}", file=sys.stderr)
            return 1

    serialized = json.dumps(exported, indent=2, sort_keys=True)

    if args.stdout:
        print(serialized)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
