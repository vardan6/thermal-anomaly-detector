"""Tests for parallel frame orchestration in the CLI run loop."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from thermal_anomaly.cli import (
    DEFAULT_VARIANT_ID,
    Variant,
    _print_timing_summary,
    _process_frames,
    _sample_frame_indices,
)
from thermal_anomaly.config import load_config
from thermal_anomaly.loader import ThermalFrame


class _FakeFuture:
    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


class _FakeExecutor:
    def __init__(self, max_workers):
        self.max_workers = max_workers
        self.futures = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        future = _FakeFuture(fn(*args, **kwargs))
        self.futures.append(future)
        return future


def _write_frame(path: Path, frame_id: str, array: np.ndarray) -> ThermalFrame:
    cv2.imwrite(str(path), array.astype(np.uint8))
    return ThermalFrame(frame_id=frame_id, thermal_path=path, rgb_path=None)


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(20, 60, size=(64, 80), dtype=np.uint8).astype(np.float32)
    img[28:36, 36:44] = 230.0
    return img


def test_load_config_exposes_runtime_process_count():
    config = load_config()
    assert config["runtime"]["process_count"] == 4


def test_sample_frame_indices_spreads_samples_across_run():
    assert _sample_frame_indices(0, 6) == set()
    assert _sample_frame_indices(3, 6) == {0, 1, 2}
    assert _sample_frame_indices(6, 1) == {0}
    assert _sample_frame_indices(6, 3) == {0, 2, 5}


def test_process_frames_parallel_branch_merges_results_in_input_order(tmp_path, monkeypatch):
    frames = [
        _write_frame(tmp_path / "f1.png", "t/0001", _scene(1)),
        _write_frame(tmp_path / "f2.png", "t/0002", _scene(2)),
    ]
    config = load_config()
    config["runtime"]["process_count"] = 4
    variant = Variant(DEFAULT_VARIANT_ID, list(config["score"]["fuse_channels"]), tmp_path / "out")
    variant.out_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("thermal_anomaly.cli.ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(
        "thermal_anomaly.cli.as_completed",
        lambda futures: list(reversed(list(futures))),
    )

    extra, warnings, stage_times, workers_used = _process_frames(
        frames,
        tmp_path,
        config,
        [variant],
        tmp_path / "cache",
        sample_count=0,
    )

    assert extra["skipped"] == 0
    assert extra["quality_flagged"] >= 0
    assert workers_used == 2
    assert all(stage_times[name] >= 0.0 for name in ("preprocess", "segment", "score"))
    assert all(w["frame_id"] in {"t/0001", "t/0002"} for w in warnings)
    assert [record["frame_id"] for record in variant.records] == ["t/0001", "t/0002"]
    assert len(variant.records) == 2


def test_process_frames_writes_artifacts_for_spread_sample(tmp_path):
    frames = [
        _write_frame(tmp_path / "f1.png", "t/0001", _scene(1)),
        _write_frame(tmp_path / "f2.png", "t/0002", _scene(2)),
        _write_frame(tmp_path / "f3.png", "t/0003", _scene(3)),
    ]
    config = load_config()
    config["runtime"]["process_count"] = 1
    variant = Variant(DEFAULT_VARIANT_ID, list(config["score"]["fuse_channels"]), tmp_path / "out")
    variant.out_dir.mkdir(parents=True, exist_ok=True)

    _process_frames(
        frames,
        tmp_path,
        config,
        [variant],
        tmp_path / "cache",
        sample_count=2,
    )

    assert "artifacts" in variant.records[0]
    assert "artifacts" not in variant.records[1]
    assert "artifacts" in variant.records[2]


def test_print_timing_summary_labels_parallel_stage_numbers_as_worker_seconds(capsys):
    _print_timing_summary(
        n_processed=357,
        t_total=9.2,
        t_pipeline=8.4,
        t_report=0.8,
        stage_times={"preprocess": 11.5, "segment": 2.2, "score": 13.2},
        variant_count=1,
        workers_used=4,
    )

    out = capsys.readouterr().out
    assert "total wall" in out
    assert "wall avg" in out
    assert "frame pipeline: 8.4s wall  |  report: 0.8s wall" in out
    assert "aggregate worker-seconds" in out
    assert "(1 variant(s), 4 workers)" in out
