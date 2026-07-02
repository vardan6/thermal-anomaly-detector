"""Evaluation metrics for the research platform (evaluation-strategy.md §3).

Pillar 1 — FP-rate per frame: the primary signal on a label-scarce corpus where
nearly every frame is normal.  A good detector stays quiet.

Pillar 3 — Inter-method frame-level agreement: a spot flagged by multiple methods
is more credible; a single-method hit on a normal-heavy corpus is likely noise.

Scorecard — one table combining FP-rate, agreement, and timing so method selection
is reading a table, not re-running by hand.
"""

from __future__ import annotations

from typing import Any


def persistence_stats(manifest: dict[str, Any]) -> dict[str, Any]:
    """Distribution of detection persistence counts across ok frames.

    Returns counts of detections with persistence >= 2 (seen in more than one
    consecutive frame) plus mean/max persistence and total detections.
    persistence=1 means the detection appeared in exactly one frame (no temporal
    link); values > 1 indicate the detection re-appeared across frames.
    """
    counts: list[int] = []
    for frame in manifest.get("frames", []):
        if frame.get("status") != "ok":
            continue
        for det in frame.get("detections", []):
            counts.append(int(det.get("persistence", 1)))
    if not counts:
        return {
            "total_detections": 0,
            "persistent_count": 0,
            "persistent_fraction": 0.0,
            "mean_persistence": 0.0,
            "max_persistence": 0,
        }
    persistent = sum(1 for c in counts if c >= 2)
    return {
        "total_detections": len(counts),
        "persistent_count": persistent,
        "persistent_fraction": round(persistent / len(counts), 4),
        "mean_persistence": round(sum(counts) / len(counts), 3),
        "max_persistence": max(counts),
    }


def rgb_tag_stats(manifest: dict[str, Any]) -> dict[str, Any]:
    """Count rgb_tag values across all detections in ok frames.

    Returns: thermal_only, visible_in_both, rgb_paired_frames, total_detections.
    rgb_paired_frames counts ok frames that had a paired RGB (whether or not they
    produced detections) — the base for interpreting cross-check coverage.
    """
    thermal_only = 0
    visible_in_both = 0
    rgb_paired_frames = 0
    for frame in manifest.get("frames", []):
        if frame.get("status") != "ok":
            continue
        if frame.get("rgb_path") is not None:
            rgb_paired_frames += 1
        for det in frame.get("detections", []):
            tag = det.get("rgb_tag", "thermal_only")
            if tag == "visible_in_both":
                visible_in_both += 1
            else:
                thermal_only += 1
    total = thermal_only + visible_in_both
    return {
        "thermal_only": thermal_only,
        "visible_in_both": visible_in_both,
        "total_detections": total,
        "rgb_paired_frames": rgb_paired_frames,
        "visible_fraction": round(visible_in_both / total, 4) if total else 0.0,
    }


def sensitivity_stats(sweep_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise a sensitivity sweep (evaluation-strategy.md Pillar 2).

    min_detectable_amplitude: smallest amplitude whose detection_rate >=
    min_detectable_rate; None when no amplitude reaches the threshold.
    auc: trapezoidal area under the detection-rate curve (amplitudes as x-axis).
    """
    if not sweep_results:
        return {"min_detectable_amplitude": None, "auc": 0.0, "n_amplitudes": 0}

    sorted_results = sorted(sweep_results, key=lambda r: r["amplitude"])
    # Read threshold from first row (set by sensitivity_sweep caller); fall back to 0.5
    threshold = float(sorted_results[0].get("min_detectable_rate") or 0.5)
    min_detectable: float | None = None
    for row in sorted_results:
        if row["detection_rate"] >= threshold:
            min_detectable = float(row["amplitude"])
            break

    # Trapezoidal AUC over the raw amplitude axis (unnormalised)
    auc = 0.0
    for i in range(1, len(sorted_results)):
        dx = sorted_results[i]["amplitude"] - sorted_results[i - 1]["amplitude"]
        dy_avg = (sorted_results[i]["detection_rate"] + sorted_results[i - 1]["detection_rate"]) / 2.0
        auc += dx * dy_avg

    return {
        "min_detectable_amplitude": min_detectable,
        "auc": round(auc, 4),
        "n_amplitudes": len(sorted_results),
    }


def fp_rate_stats(manifest: dict[str, Any]) -> dict[str, Any]:
    """Detection-count-per-frame statistics for one variant run.

    Only considers frames with status 'ok'.  Skipped frames are excluded
    because they have no detections by construction and would dilute the mean.
    """
    ok_frames = [f for f in manifest.get("frames", []) if f.get("status") == "ok"]
    counts = sorted(len(f.get("detections", [])) for f in ok_frames)
    if not counts:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "total": 0, "ok_frames": 0}
    n = len(counts)
    mean = sum(counts) / n
    mid = n // 2
    median = float(counts[mid]) if n % 2 else (counts[mid - 1] + counts[mid]) / 2.0
    p95 = float(counts[min(int(n * 0.95), n - 1)])
    return {
        "mean": round(mean, 3),
        "median": round(median, 3),
        "p95": p95,
        "total": sum(counts),
        "ok_frames": n,
    }


def _frame_hit_map(manifest: dict[str, Any]) -> dict[str, bool]:
    """frame_id → True if ≥1 detection, for ok frames only."""
    return {
        f["frame_id"]: bool(f.get("detections"))
        for f in manifest.get("frames", [])
        if f.get("status") == "ok"
    }


def pairwise_agreement(
    manifests: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Frame-level pairwise detection agreement between all method pairs.

    For each pair (a, b) in alphabetical order:
    - shared_frames: frames present in both variants
    - both_fired: frames where both detected ≥1 candidate
    - either_fired: frames where at least one detected
    - agreement_rate: both_fired / either_fired (Jaccard on fired-frames)

    agreement_rate = 1.0 when either_fired = 0 (both methods silent = perfect
    agreement on normality).
    """
    hit_maps = {vid: _frame_hit_map(m) for vid, m in manifests.items()}
    methods = sorted(hit_maps)
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1 :]:
            shared = set(hit_maps[a]) & set(hit_maps[b])
            both = sum(1 for fid in shared if hit_maps[a][fid] and hit_maps[b][fid])
            either = sum(1 for fid in shared if hit_maps[a][fid] or hit_maps[b][fid])
            result[(a, b)] = {
                "shared_frames": len(shared),
                "both_fired": both,
                "either_fired": either,
                "agreement_rate": round(both / either, 3) if either else 1.0,
            }
    return result


def method_scorecard(
    manifests: dict[str, dict[str, Any]],
    default_variant: str = "default",
) -> list[dict[str, Any]]:
    """Build the method scorecard (evaluation-strategy.md §4).

    One row per variant. Sorted by fp_per_frame_mean ascending (quietest first).
    Columns: method, fused_channels, fp/frame mean/p95, total detections,
    ok_frames, agreement_with_default (Jaccard vs 'default' variant when present),
    ms_per_frame (null until per-variant timing is tracked in the manifest).
    """
    agreement = pairwise_agreement(manifests)

    def _agree_with_default(vid: str) -> float | None:
        if vid == default_variant or default_variant not in manifests:
            return None
        key = (min(vid, default_variant), max(vid, default_variant))
        rec = agreement.get(key)
        return rec["agreement_rate"] if rec else None

    rows = []
    for vid, manifest in manifests.items():
        fp = fp_rate_stats(manifest)
        cfg = manifest.get("config", {}).get("score", {})
        rows.append(
            {
                "method": vid,
                "fused_channels": cfg.get("fuse_channels", []),
                "fp_per_frame_mean": fp["mean"],
                "fp_per_frame_p95": fp["p95"],
                "total_detections": fp["total"],
                "ok_frames": fp["ok_frames"],
                "agreement_with_default": _agree_with_default(vid),
                "ms_per_frame": None,
            }
        )
    rows.sort(key=lambda r: r["fp_per_frame_mean"])
    return rows
