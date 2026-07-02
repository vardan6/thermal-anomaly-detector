"""Research-only anomalib train/predict integration.

This module keeps anomalib outside the core scorer path: it exports panel/module
cuts, trains an external anomalib model on those crops, then converts crop-level
predictions back into this project's run manifest contract so compare/report can
consume the result unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from . import __version__, report
from .anomalib_export import export_folder_dataset
from .characterize import severity_bucket, severity_cut_points
from .loader import ThermalSource

MANIFEST_SCHEMA_VERSION = 5

MODEL_VARIANTS = {
    "patchcore": "anomalib_patchcore",
    "padim": "padim",
}


class AnomalibError(Exception):
    """Raised for user-facing anomalib integration failures."""


@dataclass(frozen=True)
class AnomalibPrediction:
    image_path: str
    pred_score: float
    pred_label: bool
    pred_mask: np.ndarray | None = None
    anomaly_map: np.ndarray | None = None


def _config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def _model_id(name: str) -> str:
    try:
        return MODEL_VARIANTS[name]
    except KeyError as exc:
        raise AnomalibError(f"unsupported anomalib model: {name}") from exc


def _backend_model(name: str):
    try:
        from anomalib.models import Padim, Patchcore
    except ImportError as exc:
        raise AnomalibError(
            "anomalib research extra is not installed; use `uv run --extra research ...`"
        ) from exc
    if name == "patchcore":
        return Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"])
    if name == "padim":
        return Padim(backbone="resnet18", layers=["layer1", "layer2", "layer3"])
    raise AnomalibError(f"unsupported anomalib model: {name}")


def _run_anomalib_backend(
    data_config_path: Path,
    dataset_dir: Path,
    workspace_dir: Path,
    model_name: str,
    device: str,
) -> tuple[list[AnomalibPrediction], dict[str, Any]]:
    try:
        from anomalib.data import Folder
        from anomalib.engine import Engine
    except ImportError as exc:
        raise AnomalibError(
            "anomalib research extra is not installed; use `uv run --extra research ...`"
        ) from exc

    data_cfg = yaml.safe_load(data_config_path.read_text(encoding="utf-8")) or {}
    init_args = dict(data_cfg.get("init_args") or {})
    if not init_args:
        raise AnomalibError(f"invalid anomalib data config: {data_config_path}")
    datamodule = Folder(**init_args)
    model = _backend_model(model_name)

    engine_kwargs: dict[str, Any] = {"default_root_dir": workspace_dir}
    if device == "cpu":
        engine_kwargs.update({"accelerator": "cpu", "devices": 1})

    engine = Engine(**engine_kwargs)
    engine.train(model=model, datamodule=datamodule)
    ckpt_path = engine.best_model_path
    if not ckpt_path:
        raise AnomalibError("anomalib training did not produce a checkpoint")

    outputs = engine.predict(
        model=model,
        ckpt_path=ckpt_path,
        data_path=dataset_dir / "good",
        return_predictions=True,
    )
    predictions = _collect_predictions(outputs)
    summary = {
        "model": model_name,
        "variant_id": _model_id(model_name),
        "workspace_dir": str(workspace_dir),
        "checkpoint_path": str(ckpt_path),
        "prediction_count": len(predictions),
    }
    return predictions, summary


def _to_scalar(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return float(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def _to_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return arr


def _iter_prediction_items(batch: Any) -> list[dict[str, Any]]:
    if batch is None:
        return []

    if isinstance(batch, dict):
        paths = batch.get("image_path")
        if isinstance(paths, list):
            items = []
            for idx, path in enumerate(paths):
                items.append({
                    "image_path": path,
                    "pred_score": (batch.get("pred_score") or [None] * len(paths))[idx],
                    "pred_label": (batch.get("pred_label") or [None] * len(paths))[idx],
                    "pred_mask": (batch.get("pred_mask") or [None] * len(paths))[idx],
                    "anomaly_map": (batch.get("anomaly_map") or [None] * len(paths))[idx],
                })
            return items
        if paths is not None:
            return [batch]

    image_path = getattr(batch, "image_path", None)
    if isinstance(image_path, list):
        pred_score = getattr(batch, "pred_score", None)
        pred_label = getattr(batch, "pred_label", None)
        pred_mask = getattr(batch, "pred_mask", None)
        anomaly_map = getattr(batch, "anomaly_map", None)
        items = []
        for idx, path in enumerate(image_path):
            items.append({
                "image_path": path,
                "pred_score": pred_score[idx] if pred_score is not None else None,
                "pred_label": pred_label[idx] if pred_label is not None else None,
                "pred_mask": pred_mask[idx] if pred_mask is not None else None,
                "anomaly_map": anomaly_map[idx] if anomaly_map is not None else None,
            })
        return items
    if image_path is not None:
        return [{
            "image_path": image_path,
            "pred_score": getattr(batch, "pred_score", None),
            "pred_label": getattr(batch, "pred_label", None),
            "pred_mask": getattr(batch, "pred_mask", None),
            "anomaly_map": getattr(batch, "anomaly_map", None),
        }]

    if isinstance(batch, (list, tuple)):
        items: list[dict[str, Any]] = []
        for item in batch:
            items.extend(_iter_prediction_items(item))
        return items

    return []


def _collect_predictions(outputs: Any) -> list[AnomalibPrediction]:
    predictions: list[AnomalibPrediction] = []
    for batch in outputs or []:
        for item in _iter_prediction_items(batch):
            path = item.get("image_path")
            if not path:
                continue
            score = _to_scalar(item.get("pred_score")) or 0.0
            label_raw = _to_scalar(item.get("pred_label"))
            predictions.append(
                AnomalibPrediction(
                    image_path=str(path),
                    pred_score=score,
                    pred_label=bool(label_raw) if label_raw is not None else score > 0.5,
                    pred_mask=_to_array(item.get("pred_mask")),
                    anomaly_map=_to_array(item.get("anomaly_map")),
                )
            )
    return predictions


def _mask_bbox(mask: np.ndarray | None, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = shape
    if mask is None:
        return (0, 0, width, height)
    arr = np.asarray(mask)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    coords = np.argwhere(arr > 0)
    if coords.size == 0:
        return (0, 0, width, height)
    y0, x0 = coords.min(axis=0)[:2]
    y1, x1 = coords.max(axis=0)[:2] + 1
    return (int(x0), int(y0), int(max(x1 - x0, 1)), int(max(y1 - y0, 1)))


def _extent_for_fraction(area_frac: float) -> str:
    if area_frac <= 0.1:
        return "hot-spot"
    if area_frac <= 0.5:
        return "diffuse-patch"
    return "module-wide"


def _prediction_mask(pred: AnomalibPrediction) -> np.ndarray | None:
    if pred.pred_mask is not None:
        return pred.pred_mask
    if pred.anomaly_map is not None:
        arr = np.asarray(pred.anomaly_map)
        threshold = float(arr.max()) * 0.5
        return arr >= threshold
    return None


def _convert_predictions(
    source: ThermalSource,
    export_manifest: dict[str, Any],
    predictions: list[AnomalibPrediction],
    config: dict[str, Any],
    variant_id: str,
) -> dict[str, Any]:
    crop_by_path = {
        str((Path(export_manifest["dataset_dir"]) / crop["path"]).resolve()): crop
        for crop in export_manifest.get("crops", [])
    }
    frame_by_id = {frame.frame_id: frame for frame in source.frames()}
    frame_shape_by_id: dict[str, tuple[int, int]] = {}
    for frame in frame_by_id.values():
        image = cv2.imread(str(frame.thermal_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise AnomalibError(f"could not read thermal frame during anomalib conversion: {frame.thermal_path}")
        frame_shape_by_id[frame.frame_id] = image.shape[:2]
    detections_by_frame: dict[str, list[dict[str, Any]]] = {fid: [] for fid in frame_by_id}

    scored: list[tuple[dict[str, Any], float]] = []
    for pred in predictions:
        if not pred.pred_label:
            continue
        crop = crop_by_path.get(str(Path(pred.image_path).resolve()))
        if crop is None:
            continue
        crop_x, crop_y, crop_w, crop_h = crop["bbox_px"]
        local_bbox = _mask_bbox(_prediction_mask(pred), (crop_h, crop_w))
        lx, ly, lw, lh = local_bbox
        gx, gy = crop_x + lx, crop_y + ly
        area_px = max(lw * lh, 1)
        area_frac = area_px / max(crop_w * crop_h, 1)
        extent = _extent_for_fraction(area_frac)
        frame = frame_by_id[crop["frame_id"]]
        frame_h, frame_w = frame_shape_by_id[crop["frame_id"]]
        det = {
            "detection_id": "",
            "frame_id": crop["frame_id"],
            "module_id": crop["module_id"],
            "bbox_px": [gx, gy, lw, lh],
            "bbox_norm": [
                round(gx / max(frame_w, 1), 5),
                round(gy / max(frame_h, 1), 5),
                round(lw / max(frame_w, 1), 5),
                round(lh / max(frame_h, 1), 5),
            ],
            "area_px": area_px,
            "polarity": "hot",
            "extent": extent,
            "severity_score": round(float(pred.pred_score), 4),
            "severity_bucket": "low",
            "severity_axes": {
                "intensity": round(float(pred.pred_score), 4),
                "extent": round(min(area_frac, 1.0), 4),
                "persistence": 1.0,
            },
            "location_scope": "outside_panel_scope" if crop["degraded"] else "panel_only",
            "rgb_tag": "thermal_only",
            "rgb_paired": frame.has_rgb,
            "maps_to": config["characterize"]["maps_to"].get(extent, extent),
            "maps_to_heuristic": True,
            "channel_scores": {variant_id: round(float(pred.pred_score), 4)},
            "channel_hits": {variant_id: True},
            "low_confidence_taxonomy": bool(crop["degraded"]),
            "persistence": 1,
            "track_id": None,
        }
        scored.append((det, float(pred.pred_score)))
        detections_by_frame[crop["frame_id"]].append(det)

    cuts = severity_cut_points([score for _, score in scored], config)
    for det, score in scored:
        det["severity_bucket"] = severity_bucket(score, cuts)

    frames_out: list[dict[str, Any]] = []
    degraded_frames = {
        crop["frame_id"] for crop in export_manifest.get("crops", []) if crop.get("degraded")
    }
    for frame in source.frames():
        record = frame.to_record(source.root)
        record["status"] = "ok"
        record["detections"] = detections_by_frame.get(frame.frame_id, [])
        safe_frame = _safe_name(frame.frame_id)
        for index, det in enumerate(record["detections"]):
            det["detection_id"] = f"{safe_frame}/{det['module_id']}/d{index:02d}"
        record["score"] = {
            "candidate_count": len(record["detections"]),
            "peak_z": round(max((d["severity_score"] for d in record["detections"]), default=0.0), 4),
            "degraded_context": frame.frame_id in degraded_frames,
            "fused_channels": [variant_id],
        }
        frames_out.append(record)

    now = datetime.now(timezone.utc)
    effective_config = {
        **config,
        "score": {**config["score"], "fuse_channels": [variant_id]},
        "research": {
            "anomalib": {
                "model": variant_id,
                "dataset_dir": export_manifest["dataset_dir"],
            }
        },
    }
    rgb_paired = sum(1 for frame in frame_by_id.values() if frame.has_rgb)
    detection_count = sum(len(frame["detections"]) for frame in frames_out)
    manifest = {
        "run_id": f"run_{now:%Y%m%d_%H%M%S}_anomalib",
        "variant_id": variant_id,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool_version": __version__,
        "created_utc": now.isoformat(),
        "input_dir": str(source.root),
        "config_hash": _config_hash(effective_config),
        "config_label": None,
        "status": "ok",
        "config": effective_config,
        "counts": {
            "frames": len(frames_out),
            "rgb_paired": rgb_paired,
            "thermal_only": len(frames_out) - rgb_paired,
            "skipped": int(export_manifest["counts"]["skipped"]),
            "degraded_segmentation": len(degraded_frames),
            "quality_flagged": 0,
            "detections": detection_count,
            "frames_with_detections": sum(1 for frame in frames_out if frame["detections"]),
        },
        "warnings": list(export_manifest.get("warnings", [])),
        "frames": frames_out,
    }
    return manifest


def run_anomalib_pipeline(
    input_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    model_name: str,
    *,
    device: str = "cpu",
    runner: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    variant_id = _model_id(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "export"
    export_manifest = export_folder_dataset(input_dir, export_dir, config)
    source = ThermalSource(input_dir, config["loader"])

    runner = _run_anomalib_backend if runner is None else runner
    predictions, backend_summary = runner(
        Path(export_manifest["data_config"]),
        Path(export_manifest["dataset_dir"]),
        out_dir / "workspace",
        model_name,
        device,
    )
    manifest = _convert_predictions(source, export_manifest, predictions, config, variant_id)
    backend_summary = {
        **backend_summary,
        "export_manifest": str(export_dir / "export.json"),
        "data_config": export_manifest["data_config"],
    }

    manifest_path = out_dir / config["output"]["manifest_name"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary_path = out_dir / "anomalib-summary.json"
    summary_path.write_text(json.dumps(backend_summary, indent=2) + "\n", encoding="utf-8")
    outputs = report.write_outputs(manifest, out_dir, config)
    outputs["manifest"] = manifest_path
    outputs["summary"] = summary_path
    return manifest, backend_summary, outputs
