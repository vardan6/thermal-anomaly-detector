"""Score stage — default hot ensemble, panel-gated (design §1 `score`,
ADR-0003/0004).

Detection is **hot/one-sided** and **local-relative**: three classical channels
run over the segmented panel area, never the whole brightest frame.

- ``zscore`` — robust upper-tail z-score computed **per module** (local median /
  MAD on the preprocessed signal). This is the workhorse: it flags pixels that
  are hot *relative to their own module's neighbours* (ADR-0003), so the bright
  figure / sunlit grass off-panel never competes.
- ``white_tophat`` — morphological white top-hat on the CLAHE layer surfaces
  small distinct bright spots smaller than the structuring element.
- ``otsu`` — per-region Otsu, **recorded but not fused by default** (ADR-0003:
  unreliable at this contrast; a parameter-free anti-overfit hedge kept for the
  comparison harness, gated behind ``fuse_channels``).

Channels are **OR-fused** over the configured ``fuse_channels`` and intersected
with the panel mask (**gating is mandatory**); per-channel scores are recorded on
every candidate (high recall, filter later). The ``Scorer`` interface mirrors
``PanelSegmenter`` so methods self-register for the future capabilities manifest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .preprocess import PreprocessedFrame
from .segment import Module, SegmentationResult


@dataclass(frozen=True)
class Candidate:
    """One panel-gated hot candidate (connected component of the fused mask)."""

    bbox: tuple[int, int, int, int]  # x, y, w, h in pixels
    centroid: tuple[int, int]  # x, y in pixels
    area_px: int
    module_id: str
    peak_z: float  # strongest local z-score in the candidate (severity intensity axis)
    mean_z: float
    channel_scores: dict[str, float]  # per-channel peak score (high recall record)
    channel_hits: dict[str, bool]  # which channels fired inside the candidate


@dataclass(frozen=True)
class ScoredFrame:
    """All hot candidates for one frame, with the degraded-context flag."""

    frame_id: str
    candidates: list[Candidate]
    degraded: bool
    fused_channels: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the run manifest."""
        peak = max((c.peak_z for c in self.candidates), default=0.0)
        return {
            "candidate_count": len(self.candidates),
            "peak_z": round(float(peak), 4),
            "degraded_context": self.degraded,
            "fused_channels": self.fused_channels,
        }


class Scorer(ABC):
    """Interface mirrored from `PanelSegmenter` (design §1). Backends self-describe
    via ``name`` so the future capabilities manifest/registry can enumerate them."""

    name: str

    @abstractmethod
    def channel(
        self, pre: PreprocessedFrame, seg: SegmentationResult, cfg: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(hit_mask, score_map)`` over the frame for this channel."""


def _module_pixels(signal: np.ndarray, panel: np.ndarray, module: Module) -> tuple[np.ndarray, np.ndarray]:
    """Boolean region mask (panel ∩ module bbox) and the signal sample within it."""
    x, y, w, h = module.bbox
    region = np.zeros(signal.shape, dtype=bool)
    region[y : y + h, x : x + w] = panel[y : y + h, x : x + w]
    return region, signal[region]


class ZScoreScorer(Scorer):
    name = "zscore"

    def channel(self, pre, seg, cfg):
        signal = _signal(pre, cfg)
        z_thresh = float(cfg["zscore"]["z_thresh"])
        hit = np.zeros(signal.shape, dtype=bool)
        score = np.zeros(signal.shape, dtype=np.float32)
        for module in seg.modules:
            region, sample = _module_pixels(signal, seg.panel_mask, module)
            if sample.size == 0:
                continue
            median = float(np.median(sample))
            mad = float(np.median(np.abs(sample - median)))
            scale = mad if mad > 0 else 1.0
            z = (signal - median) / scale  # upper-tail only (hot, ADR-0003)
            local_z = np.where(region, np.clip(z, 0.0, None), 0.0).astype(np.float32)
            score = np.maximum(score, local_z)
            hit |= region & (z >= z_thresh)
        return hit, score


class WhiteTopHatScorer(Scorer):
    name = "white_tophat"

    def channel(self, pre, seg, cfg):
        c = cfg["white_tophat"]
        # CLAHE layer ([0,1]) gives a stable range for an absolute top-hat threshold.
        u8 = (np.clip(pre.clahe, 0.0, 1.0) * 255.0).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(c["kernel"]), int(c["kernel"])))
        tophat = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, k).astype(np.float32) / 255.0
        score = np.where(seg.panel_mask, tophat, 0.0).astype(np.float32)
        hit = seg.panel_mask & (tophat >= float(c["thresh"]))
        return hit, score


class OtsuScorer(Scorer):
    name = "otsu"

    def channel(self, pre, seg, cfg):
        signal = _signal(pre, cfg)
        hit = np.zeros(signal.shape, dtype=bool)
        score = np.zeros(signal.shape, dtype=np.float32)
        for module in seg.modules:
            region, sample = _module_pixels(signal, seg.panel_mask, module)
            if sample.size < 2:
                continue
            lo, hi = float(sample.min()), float(sample.max())
            span = hi - lo if hi > lo else 1.0
            u8 = np.clip((signal - lo) / span * 255.0, 0, 255).astype(np.uint8)
            thresh, _ = cv2.threshold(
                u8[region], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            above = region & (u8 > thresh)
            hit |= above
            score = np.maximum(score, np.where(above, (u8.astype(np.float32) / 255.0), 0.0))
        return hit, score


class PatchCoreScorer(Scorer):
    """Thin PatchCore-style memory-bank scorer (design §1 score, off-by-default).

    Extracts patches from the panel area, builds a randomly-subsampled memory
    bank, then scores each position by its L2 distance to the nearest bank patch
    (normalised to [0,1] by the 99th-percentile distance).  Anomaly = far from
    every normal panel patch.  A full `anomalib` integration is preferred when a
    pretrained backbone is warranted; this version is backbone-free (raw pixels).
    """

    name = "patchcore"

    def channel(self, pre, seg, cfg):
        c = cfg.get("patchcore", {})
        patch_size = int(c.get("patch_size", 8))
        bank_size = int(c.get("bank_size", 256))
        thresh = float(c.get("anomaly_thresh", 0.5))

        signal = _signal(pre, cfg)
        h, w = signal.shape
        panel = seg.panel_mask
        half = patch_size // 2
        stride = max(1, patch_size // 2)

        patches: list[np.ndarray] = []
        positions: list[tuple[int, int]] = []
        for y in range(half, h - half, stride):
            for x in range(half, w - half, stride):
                if not panel[y, x]:
                    continue
                patch = signal[y - half : y + half, x - half : x + half]
                if patch.shape != (patch_size, patch_size):
                    continue
                patches.append(patch.ravel())
                positions.append((y, x))

        if not patches:
            return np.zeros(signal.shape, dtype=bool), np.zeros(signal.shape, dtype=np.float32)

        patches_arr = np.array(patches, dtype=np.float32)
        rng = np.random.default_rng(42)
        n = len(patches_arr)
        idx = rng.choice(n, size=min(bank_size, n), replace=False)
        bank = patches_arr[idx]

        nn_dists = cdist(patches_arr, bank, metric="euclidean").min(axis=1)
        p99 = float(np.percentile(nn_dists, 99))
        norm = np.clip(nn_dists / p99, 0.0, 1.0) if p99 > 0 else np.zeros_like(nn_dists)

        score = np.zeros(signal.shape, dtype=np.float32)
        hit = np.zeros(signal.shape, dtype=bool)
        for (y, x), d in zip(positions, norm):
            y0, y1 = max(0, y - half), min(h, y + half)
            x0, x1 = max(0, x - half), min(w, x + half)
            score[y0:y1, x0:x1] = np.maximum(score[y0:y1, x0:x1], d)
            if d >= thresh:
                hit[y0:y1, x0:x1] = True

        score = np.where(panel, score, 0.0).astype(np.float32)
        hit &= panel
        return hit, score


_BACKENDS: dict[str, Scorer] = {
    b.name: b for b in (ZScoreScorer(), WhiteTopHatScorer(), OtsuScorer(), PatchCoreScorer())
}

# Lightweight backends always run (cheap enough to record even when not fused).
_LIGHTWEIGHT: frozenset[str] = frozenset({"zscore", "white_tophat", "otsu"})


def _signal(pre: PreprocessedFrame, cfg: dict[str, Any]) -> np.ndarray:
    """The preprocess signal that drives scoring (``faithful`` default, ADR-0003)."""
    return pre.clahe if cfg.get("signal") == "clahe" else pre.faithful


def _module_for(centroid: tuple[int, int], modules: list[Module]) -> str:
    """Module whose bbox contains the candidate centroid (panel-gating identity).
    When the centroid falls in an inter-module gap, pick the nearest module by
    bbox-center distance instead of defaulting to modules[0]."""
    cx, cy = centroid
    for m in modules:
        x, y, w, h = m.bbox
        if x <= cx < x + w and y <= cy < y + h:
            return m.module_id
    if not modules:
        return "full_frame"
    def _dist(m: Module) -> float:
        x, y, w, h = m.bbox
        return (cx - (x + w / 2)) ** 2 + (cy - (y + h / 2)) ** 2
    return min(modules, key=_dist).module_id


def score_frame(
    pre: PreprocessedFrame, seg: SegmentationResult, config: dict[str, Any]
) -> ScoredFrame:
    """Run the configured channels, OR-fuse (panel-gated), and extract hot
    candidates with per-channel scores recorded (design §1, ADR-0003/0004)."""
    cfg = config["score"]
    total = pre.faithful.size
    min_area = float(cfg["min_candidate_area_frac"]) * total
    max_area = float(cfg["max_candidate_area_frac"]) * total

    fuse = list(cfg["fuse_channels"])
    hits: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    for name, backend in _BACKENDS.items():
        if name not in _LIGHTWEIGHT and name not in fuse:
            continue  # skip expensive optional backends unless they are fused
        hits[name], scores[name] = backend.channel(pre, seg, cfg)

    fused = np.zeros(pre.faithful.shape, dtype=bool)
    for name in fuse:
        fused |= hits[name]
    fused &= seg.panel_mask  # gating is mandatory (ADR-0003)

    z_map = scores["zscore"]
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fused.astype(np.uint8), connectivity=8
    )
    candidates: list[Candidate] = []
    for label in range(1, n):  # 0 is background
        x, y, w, h, area = (int(v) for v in stats[label])
        if not (min_area <= area <= max_area):
            continue
        blob = labels == label
        cx, cy = (int(round(v)) for v in centroids[label])
        z_vals = z_map[blob]
        peak_z = float(z_vals.max()) if z_vals.size else 0.0
        mean_z = float(z_vals.mean()) if z_vals.size else 0.0
        candidates.append(
            Candidate(
                bbox=(x, y, w, h),
                centroid=(cx, cy),
                area_px=area,
                module_id=_module_for((cx, cy), seg.modules),
                peak_z=round(peak_z, 4),
                mean_z=round(mean_z, 4),
                channel_scores={
                    name: round(float(scores[name][blob].max()), 4) if scores[name][blob].size else 0.0
                    for name in scores
                },
                channel_hits={name: bool(hits[name][blob].any()) for name in hits},
            )
        )

    return ScoredFrame(
        frame_id=pre.frame_id,
        candidates=candidates,
        degraded=seg.degraded,
        fused_channels=fuse,
    )
