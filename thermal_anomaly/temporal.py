"""Multi-frame detection persistence (design §8 degraded-fallback path).

Disabled by default (temporal.enabled = false). After per-frame scoring and
characterisation, detections within the same solar module that overlap
sufficiently across consecutive frames are linked into tracks; each detection
receives a ``persistence`` count (≥ 1) and a ``track_id`` string.

ECC/homography alignment (design §8 primary path) is deferred — the design
flags it as the riskiest component and requires validation on real data first.
Module-ID + IoU matching is the design's stated degraded fallback.
"""

from __future__ import annotations

import uuid
from typing import Any


def _iou(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    """Intersection-over-Union of two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def link_detections(frame_records: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
    """In-place: attach ``persistence`` (int ≥ 1) and ``track_id`` (str) to
    every detection dict in *frame_records* (already-serialised, in frame order).

    A detection continues an active track when:
    - same ``module_id``, AND
    - bbox IoU with the track's last bbox ≥ ``iou_thresh``, AND
    - track was last seen within ``max_gap_frames`` frames.

    Unlinked detections start a new track.  Frames with status != 'ok' are
    skipped (they have no detections by construction).
    """
    iou_thresh = float(cfg.get("iou_thresh", 0.3))
    max_gap = int(cfg.get("max_gap_frames", 1))
    cap = int(cfg.get("persistence_cap", 5))

    # track_id -> {module_id, last_frame_idx, bbox (tuple), persistence}
    active: dict[str, dict[str, Any]] = {}

    for frame_idx, record in enumerate(frame_records):
        if record.get("status") != "ok":
            continue

        # Expire tracks not seen recently
        stale = [
            tid for tid, t in active.items()
            if frame_idx - t["last_frame_idx"] > max_gap
        ]
        for tid in stale:
            del active[tid]

        for det in record.get("detections", []):
            module_id = det.get("module_id", "")
            raw_bbox = det.get("bbox_px")
            if raw_bbox is None:
                det.setdefault("persistence", 1)
                det.setdefault("track_id", None)
                continue

            bbox = tuple(int(v) for v in raw_bbox)

            # Find the best matching active track in this module
            best_tid: str | None = None
            best_iou = -1.0
            for tid, track in active.items():
                if track["module_id"] != module_id:
                    continue
                score = _iou(bbox, track["bbox"])
                if score >= iou_thresh and score > best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is not None:
                track = active[best_tid]
                track["last_frame_idx"] = frame_idx
                track["bbox"] = bbox
                track["persistence"] = min(track["persistence"] + 1, cap)
                det["persistence"] = track["persistence"]
                det["track_id"] = best_tid
            else:
                tid = uuid.uuid4().hex[:8]
                active[tid] = {
                    "module_id": module_id,
                    "last_frame_idx": frame_idx,
                    "bbox": bbox,
                    "persistence": 1,
                }
                det["persistence"] = 1
                det["track_id"] = tid
