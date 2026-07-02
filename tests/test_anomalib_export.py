from __future__ import annotations

import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import yaml

from thermal_anomaly.cli import main
from thermal_anomaly.metrics import fp_rate_stats
from thermal_anomaly.anomalib_integration import AnomalibError, AnomalibPrediction
from thermal_anomaly.config import load_schema


def _write_scene(path: Path, offset: int) -> None:
    image = np.full((120, 160), 15.0 + offset, dtype=np.float32)
    image[20:100, 20:60] = 210.0
    image[20:100, 90:130] = 220.0
    assert cv2.imwrite(str(path), image.astype("uint8"))


def test_anomalib_export_writes_folder_dataset_layout(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_scene(input_dir / "f1.png", 0)
    _write_scene(input_dir / "f2.png", 1)

    out_dir = tmp_path / "anomalib"
    rc = main(["anomalib-export", "--input", str(input_dir), "--out", str(out_dir)])
    assert rc == 0

    dataset_dir = out_dir / "dataset"
    good_dir = dataset_dir / "good"
    export_manifest = json.loads((out_dir / "export.json").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))

    crops = sorted(good_dir.glob("*.png"))
    assert crops
    assert export_manifest["counts"]["frames"] == 2
    assert export_manifest["counts"]["crops"] == len(crops)
    assert export_manifest["counts"]["skipped"] == 0
    assert data_cfg["class_path"] == "anomalib.data.Folder"
    assert data_cfg["init_args"]["normal_dir"] == "good"
    assert Path(data_cfg["init_args"]["root"]) == dataset_dir.resolve()

    first_crop = export_manifest["crops"][0]
    assert first_crop["path"].startswith("good/")
    assert first_crop["bbox_px"][2] > 0
    exported = cv2.imread(str(good_dir / Path(first_crop["path"]).name), cv2.IMREAD_COLOR)
    assert exported is not None
    assert exported.ndim == 3 and exported.shape[2] == 3


def test_anomalib_run_writes_comparable_manifest_and_artifacts(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_scene(input_dir / "f1.png", 0)
    _write_scene(input_dir / "f2.png", 1)

    def _fake_runner(data_config_path, dataset_dir, workspace_dir, model_name, device):
        del data_config_path, model_name, device
        crops = sorted((dataset_dir / "good").glob("*.png"))
        return (
            [
                AnomalibPrediction(
                    image_path=str(crops[0]),
                    pred_score=0.91,
                    pred_label=True,
                    pred_mask=np.pad(np.ones((18, 16), dtype=np.uint8), ((10, 12), (8, 12))),
                ),
                AnomalibPrediction(
                    image_path=str(crops[1]),
                    pred_score=0.07,
                    pred_label=False,
                ),
            ],
            {
                "model": "patchcore",
                "variant_id": "anomalib_patchcore",
                "workspace_dir": str(workspace_dir),
                "checkpoint_path": str(workspace_dir / "weights" / "best.ckpt"),
                "prediction_count": 2,
            },
        )

    monkeypatch.setattr("thermal_anomaly.anomalib_integration._run_anomalib_backend", _fake_runner)

    out_dir = tmp_path / "anomalib-run"
    rc = main(["anomalib-run", "--input", str(input_dir), "--out", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    detections = json.loads((out_dir / "detections.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "anomalib-summary.json").read_text(encoding="utf-8"))

    assert manifest["variant_id"] == "anomalib_patchcore"
    assert manifest["counts"]["frames"] == 2
    assert manifest["counts"]["detections"] == 1
    assert manifest["counts"]["frames_with_detections"] == 1
    assert manifest["config"]["score"]["fuse_channels"] == ["anomalib_patchcore"]
    jsonschema.validate(instance=manifest["config"], schema=load_schema())
    assert len(detections) == 1
    assert detections[0]["channel_hits"] == {"anomalib_patchcore": True}
    assert fp_rate_stats(manifest)["mean"] == 0.5
    assert Path(summary["export_manifest"]).name == "export.json"
    assert (out_dir / "report.html").exists()


def test_anomalib_run_reports_missing_backend_cleanly(tmp_path, monkeypatch, capsys):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _write_scene(input_dir / "f1.png", 0)

    def _fail_runner(*args, **kwargs):
        del args, kwargs
        raise AnomalibError("research extra missing")

    monkeypatch.setattr("thermal_anomaly.anomalib_integration._run_anomalib_backend", _fail_runner)

    rc = main(["anomalib-run", "--input", str(input_dir), "--out", str(tmp_path / "out")])
    assert rc == 1
    assert "error: research extra missing" in capsys.readouterr().err
