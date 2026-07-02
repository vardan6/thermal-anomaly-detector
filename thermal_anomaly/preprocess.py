"""Preprocess stage — fixed, all-on, config-driven chain (design §1 `preprocess`,
ADR-0003).

Every frame runs the same sequence, with every parameter read from config or
derived from per-image robust stats (no magic literals):

    decode/channelize → polarity-normalize (white/black-hot) → overlay/border
    mask → robust clip (P1–P99) → robust normalize (median/MAD) → denoise → CLAHE

The stage emits a **two-signal** result (ADR-0003):

- ``faithful`` — robust-normalized, denoised signal in median/MAD units; the
  default input for scoring.
- ``clahe`` — a CLAHE-enhanced parallel layer in ``[0, 1]`` that surfaces the
  faint diffuse warm patches for viz and optional detection input.

Results are memoised in a **keyed disk cache** (``hash(source bytes +
preprocess-config + code-version)``) so a config or code change auto-invalidates
the cache. Decoding is advisory-and-continuing: an undecodable frame raises
``FrameDecodeError`` for the caller to log-and-skip (ADR-0002), never the batch.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from . import __version__
from .loader import ThermalFrame


class FrameDecodeError(Exception):
    """A frame could not be decoded; the caller logs-and-skips it (ADR-0002)."""


@dataclass(frozen=True)
class PreprocessedFrame:
    """Two-signal preprocess output plus the per-image stats used to build it."""

    frame_id: str
    faithful: np.ndarray  # float32, robust-normalized (median/MAD units), denoised
    clahe: np.ndarray  # float32 in [0, 1], CLAHE-enhanced parallel layer
    valid_mask: np.ndarray  # bool, True where signal is panel-candidate (not overlay/border)
    polarity: str  # resolved polarity: "white_hot" | "black_hot"
    stats: dict[str, float]  # robust stats recorded for transparency/reporting

    @property
    def shape(self) -> tuple[int, int]:
        return self.faithful.shape  # type: ignore[return-value]

    def summary(self) -> dict[str, Any]:
        """Compact, serialisable record for the run manifest."""
        return {
            "polarity": self.polarity,
            "valid_fraction": round(float(self.valid_mask.mean()), 4),
            "stats": {k: round(v, 4) for k, v in self.stats.items()},
        }


PreprocessTraceFn = Callable[[dict[str, Any]], None]


# --- individual steps (pure; each reads only config + array) ----------------


def _decode_gray_bytes(raw: bytes, label: Path) -> np.ndarray:
    """Decode pre-read bytes to a single-channel float32 array."""
    data = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FrameDecodeError(f"Could not decode frame: {label}")
    return img.astype(np.float32)


def _decode_gray(path: Path) -> np.ndarray:
    """Decode a frame to a single-channel float32 array (channelize)."""
    # imdecode from bytes keeps us off OS-specific path handling (ADR-0007).
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FrameDecodeError(f"Could not read frame: {path}") from exc
    return _decode_gray_bytes(raw, path)


def _resolve_polarity(gray: np.ndarray, polarity: str) -> str:
    """Resolve white/black-hot. ``auto`` uses distribution skew: thermal scenes
    are mostly cool background with a small hot tail, so white-hot frames are
    right-skewed (hot = bright) and black-hot frames are left-skewed."""
    if polarity in {"white_hot", "black_hot"}:
        return polarity
    if polarity != "auto":
        raise ValueError(f"Unknown polarity setting: {polarity!r}")
    centered = gray - gray.mean()
    std = float(centered.std())
    if std == 0.0:
        return "white_hot"
    skew = float((centered**3).mean() / (std**3))
    return "white_hot" if skew >= 0 else "black_hot"


def _polarity_normalize(gray: np.ndarray, polarity: str) -> np.ndarray:
    """Return a white-hot signal (hot = high) regardless of source polarity."""
    return (255.0 - gray) if polarity == "black_hot" else gray


def _mask(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Mask overlay/border pixels as invalid: a border ring (camera framing /
    burned-in scale bars live at the edges) plus saturated extremes (pure
    white/black timestamps and colour bars)."""
    h, w = gray.shape
    valid = np.ones((h, w), dtype=bool)

    bf = float(cfg["border_fraction"])
    by, bx = int(round(h * bf)), int(round(w * bf))
    if by:
        valid[:by, :] = False
        valid[-by:, :] = False
    if bx:
        valid[:, :bx] = False
        valid[:, -bx:] = False

    lo = float(cfg["overlay_saturation_low"])
    hi = float(cfg["overlay_saturation_high"])
    valid &= (gray > lo) & (gray < hi)
    return valid


def _robust_clip(gray: np.ndarray, valid: np.ndarray, percentiles: list[float]) -> tuple[np.ndarray, float, float]:
    """Clip to [P_lo, P_hi] computed over valid pixels (per-image, no literals)."""
    sample = gray[valid] if valid.any() else gray.ravel()
    p_lo, p_hi = (float(v) for v in np.percentile(sample, percentiles))
    if p_hi <= p_lo:  # degenerate flat region — keep a unit span to avoid /0
        p_hi = p_lo + 1.0
    return np.clip(gray, p_lo, p_hi), p_lo, p_hi


def _robust_normalize(clipped: np.ndarray, valid: np.ndarray, mad_scale: float) -> tuple[np.ndarray, float, float]:
    """Center on the median and scale by MAD (median/MAD units) over valid pixels."""
    sample = clipped[valid] if valid.any() else clipped.ravel()
    median = float(np.median(sample))
    mad = float(np.median(np.abs(sample - median)))
    scale = mad_scale * mad
    if scale == 0.0:  # flat region — avoid divide-by-zero, leave centered signal
        scale = 1.0
    return (clipped - median) / scale, median, mad


def _denoise(signal: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Edge-preserving denoise so faint patches survive (bilateral on float32).
    sigma_color_norm is in the units of the MAD-normalized signal (≈±0.67 per MAD)."""
    return cv2.bilateralFilter(
        signal.astype(np.float32),
        d=int(cfg["diameter"]),
        sigmaColor=float(cfg["sigma_color_norm"]),
        sigmaSpace=float(cfg["sigma_space"]),
    )


def _clahe(signal: np.ndarray, valid: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """CLAHE-enhanced parallel layer in [0, 1] (ADR-0003): rescale the normalized
    signal to uint8 over its valid-pixel range, equalise, return float."""
    sample = signal[valid] if valid.any() else signal.ravel()
    lo, hi = float(sample.min()), float(sample.max())
    span = hi - lo if hi > lo else 1.0
    u8 = np.clip((signal - lo) / span, 0.0, 1.0)
    u8 = (u8 * 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(cfg["clip_limit"]),
        tileGridSize=tuple(int(v) for v in cfg["tile_grid"]),
    )
    return clahe.apply(u8).astype(np.float32) / 255.0


# --- cache ------------------------------------------------------------------


def _cache_key(source_bytes: bytes, cfg: dict[str, Any]) -> str:
    """``hash(source bytes + preprocess-config + code-version)`` (design §1)."""
    h = hashlib.sha256()
    h.update(source_bytes)
    h.update(json.dumps(cfg, sort_keys=True).encode("utf-8"))
    h.update(__version__.encode("utf-8"))
    return h.hexdigest()


def _load_cached(path: Path, frame_id: str) -> PreprocessedFrame | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return PreprocessedFrame(
                frame_id=frame_id,
                faithful=data["faithful"],
                clahe=data["clahe"],
                valid_mask=data["valid_mask"].astype(bool),
                polarity=str(data["polarity"]),
                stats={k: float(v) for k, v in zip(data["stat_keys"], data["stat_vals"])},
            )
    except (OSError, KeyError, ValueError):
        return None  # corrupt/old cache entry → recompute


def _store_cached(path: Path, pre: PreprocessedFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f"{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.savez_compressed(
                handle,
                faithful=pre.faithful,
                clahe=pre.clahe,
                valid_mask=pre.valid_mask,
                polarity=pre.polarity,
                stat_keys=np.array(list(pre.stats.keys())),
                stat_vals=np.array(list(pre.stats.values()), dtype=np.float64),
            )
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _emit_trace(
    tracer: PreprocessTraceFn | None,
    *,
    step_id: str,
    name: str,
    description: str,
    rationale: str,
    values: dict[str, Any],
    artifacts: dict[str, np.ndarray] | None = None,
) -> None:
    """Emit one stage-owned trace record when a demo collector is attached."""
    if tracer is None:
        return
    tracer(
        {
            "stage": "preprocess",
            "step_id": step_id,
            "name": name,
            "description": description,
            "rationale": rationale,
            "values": values,
            "artifacts": artifacts or {},
        }
    )


# --- public entry point -----------------------------------------------------


def preprocess_frame(
    frame: ThermalFrame,
    config: dict[str, Any],
    cache_dir: Path | None = None,
    tracer: PreprocessTraceFn | None = None,
) -> PreprocessedFrame:
    """Run the fixed preprocess chain for one frame, using the keyed disk cache
    when ``cache_dir`` is given. Raises ``FrameDecodeError`` on an undecodable
    frame (caller logs-and-skips, ADR-0002)."""
    cfg = config["preprocess"]

    try:
        source_bytes = frame.thermal_path.read_bytes()
    except OSError as exc:
        raise FrameDecodeError(f"Could not read frame: {frame.thermal_path}") from exc

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{_cache_key(source_bytes, cfg)}.npz"
        cached = _load_cached(cache_path, frame.frame_id)
        if cached is not None:
            return cached

    gray = _decode_gray_bytes(source_bytes, frame.thermal_path)
    _emit_trace(
        tracer,
        step_id="decode_gray",
        name="Decode gray image",
        description="Decode the source image bytes into one grayscale thermal frame.",
        rationale="Every later preprocess step runs on the decoded grayscale thermal signal.",
        values={"shape": list(gray.shape), "dtype": str(gray.dtype)},
        artifacts={"decoded_gray": gray},
    )
    polarity = _resolve_polarity(gray, cfg["polarity"])
    white_hot = _polarity_normalize(gray, polarity)
    _emit_trace(
        tracer,
        step_id="polarity_normalize",
        name="Resolve hot polarity",
        description="Normalize the frame so hotter regions always map to higher values.",
        rationale="Downstream clipping, normalization, and scoring assume a white-hot signal.",
        values={"requested_polarity": cfg["polarity"], "resolved_polarity": polarity},
        artifacts={"white_hot_signal": white_hot},
    )
    valid = _mask(white_hot, cfg)
    _emit_trace(
        tracer,
        step_id="mask_valid_region",
        name="Mask overlays and borders",
        description="Drop border pixels and saturated overlay regions from valid analysis.",
        rationale="Burned-in overlays and framing edges should not influence robust statistics.",
        values={"valid_fraction": round(float(valid.mean()), 4)},
        artifacts={"valid_mask": valid.astype(np.uint8) * 255},
    )
    clipped, p_lo, p_hi = _robust_clip(white_hot, valid, cfg["clip_percentiles"])
    _emit_trace(
        tracer,
        step_id="robust_clip",
        name="Clip robust intensity range",
        description="Clip the white-hot signal to percentiles computed over valid pixels.",
        rationale="This suppresses extreme tails before robust normalization.",
        values={"p_lo": round(p_lo, 4), "p_hi": round(p_hi, 4)},
        artifacts={"clipped_signal": clipped},
    )
    normalized, median, mad = _robust_normalize(clipped, valid, float(cfg["mad_scale"]))
    _emit_trace(
        tracer,
        step_id="robust_normalize",
        name="Normalize by median and MAD",
        description="Center the clipped signal and scale it into robust local intensity units.",
        rationale="Relative anomaly strength is measured against each frame's own baseline spread.",
        values={"median": round(median, 4), "mad": round(mad, 4), "mad_scale": float(cfg["mad_scale"])},
        artifacts={"normalized_signal": normalized},
    )
    faithful = _denoise(normalized, cfg["denoise"])
    _emit_trace(
        tracer,
        step_id="denoise",
        name="Edge-preserving denoise",
        description="Apply bilateral denoising to the robust-normalized signal.",
        rationale="Noise is reduced while keeping hotspot boundaries and faint warm patches intact.",
        values={
            "diameter": int(cfg["denoise"]["diameter"]),
            "sigma_color_norm": float(cfg["denoise"]["sigma_color_norm"]),
            "sigma_space": float(cfg["denoise"]["sigma_space"]),
        },
        artifacts={"faithful_signal": faithful},
    )
    clahe = _clahe(faithful, valid, cfg["clahe"])
    _emit_trace(
        tracer,
        step_id="clahe",
        name="Build CLAHE parallel layer",
        description="Create a contrast-enhanced visualization layer from the denoised signal.",
        rationale="The CLAHE branch exposes faint diffuse warmth for inspection and optional scoring.",
        values={
            "clip_limit": float(cfg["clahe"]["clip_limit"]),
            "tile_grid": [int(v) for v in cfg["clahe"]["tile_grid"]],
        },
        artifacts={"clahe_signal": clahe},
    )

    pre = PreprocessedFrame(
        frame_id=frame.frame_id,
        faithful=faithful.astype(np.float32),
        clahe=clahe.astype(np.float32),
        valid_mask=valid,
        polarity=polarity,
        stats={"p_lo": p_lo, "p_hi": p_hi, "median": median, "mad": mad},
    )
    if cache_path is not None:
        _store_cached(cache_path, pre)
    return pre
