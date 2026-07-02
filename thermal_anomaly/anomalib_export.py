"""Helpers for the research-only anomalib dataset export flow.

This slice prepares segmented panel/module crops in anomalib's Folder dataset
layout so PatchCore/PaDiM can be trained against the current corpus without
re-implementing anomalib's own data conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .loader import ThermalSource
from .preprocess import FrameDecodeError, preprocess_frame
from .segment import Module, SegmentationResult, segment_frame

EXPORT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ExportCrop:
    crop_id: str
    frame_id: str
    module_id: str
    path: str
    bbox_px: list[int]
    area_px: int
    degraded: bool

    def to_record(self) -> dict[str, Any]:
        return {
            "crop_id": self.crop_id,
            "frame_id": self.frame_id,
            "module_id": self.module_id,
            "path": self.path,
            "bbox_px": self.bbox_px,
            "area_px": self.area_px,
            "degraded": self.degraded,
        }


def _safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def _crop_to_rgb(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Render one float crop to a 3-channel uint8 image for anomalib."""
    sample = signal[mask] if mask.any() else signal.ravel()
    lo = float(sample.min())
    hi = float(sample.max())
    span = hi - lo if hi > lo else 1.0
    prepared = signal.copy()
    prepared[~mask] = lo
    gray = (np.clip((prepared - lo) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _write_crop(
    good_dir: Path,
    frame_id: str,
    module: Module,
    seg: SegmentationResult,
    faithful: np.ndarray,
) -> ExportCrop:
    x, y, w, h = module.bbox
    crop_signal = faithful[y : y + h, x : x + w]
    crop_mask = module.mask[y : y + h, x : x + w]
    crop_id = f"{_safe_name(frame_id)}__{module.module_id}"
    rel_path = f"good/{crop_id}.png"
    out_path = good_dir / f"{crop_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), _crop_to_rgb(crop_signal, crop_mask))
    if not ok:
        raise OSError(f"Could not write anomalib crop: {out_path}")
    return ExportCrop(
        crop_id=crop_id,
        frame_id=frame_id,
        module_id=module.module_id,
        path=rel_path,
        bbox_px=[x, y, w, h],
        area_px=module.area_px,
        degraded=seg.degraded,
    )


def _data_config(dataset_root: Path, dataset_name: str, worker_count: int) -> dict[str, Any]:
    return {
        "class_path": "anomalib.data.Folder",
        "init_args": {
            "name": dataset_name,
            "root": str(dataset_root.resolve()),
            "normal_dir": "good",
            "train_batch_size": 16,
            "eval_batch_size": 16,
            "num_workers": max(1, worker_count),
            "test_split_mode": "synthetic",
            "test_split_ratio": 0.2,
            "val_split_mode": "same_as_test",
            "val_split_ratio": 0.5,
        },
    }


def export_folder_dataset(
    input_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Export panel/module crops in anomalib Folder layout plus metadata."""
    source = ThermalSource(input_dir, config["loader"])
    frames = source.frames()
    cache_dir = Path(config["output"]["cache_dir"])
    dataset_root = out_dir / "dataset"
    good_dir = dataset_root / "good"

    crops: list[ExportCrop] = []
    warnings: list[dict[str, str]] = []
    skipped = 0
    degraded_frames = 0
    for frame in frames:
        try:
            pre = preprocess_frame(frame, config, cache_dir)
        except FrameDecodeError as exc:
            skipped += 1
            warnings.append({"frame_id": frame.frame_id, "message": str(exc)})
            continue

        seg = segment_frame(pre, config)
        degraded_frames += int(seg.degraded)
        for module in seg.modules:
            crops.append(_write_crop(good_dir, frame.frame_id, module, seg, pre.faithful))

    dataset_name = f"thermal_panels_{out_dir.name}"
    data_cfg = _data_config(dataset_root, dataset_name, int(config["runtime"]["process_count"]))
    data_cfg_path = out_dir / "data.yaml"
    data_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data_cfg_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    manifest = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(source.root),
        "dataset_dir": str(dataset_root),
        "data_config": str(data_cfg_path),
        "counts": {
            "frames": len(frames),
            "skipped": skipped,
            "degraded_frames": degraded_frames,
            "crops": len(crops),
        },
        "warnings": warnings,
        "crops": [crop.to_record() for crop in crops],
    }
    manifest_path = out_dir / "export.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
