"""Tests for CLI fatal-error handling (backlog C): bad --input and --config
paths and content must print a clean message and exit 1, never dump tracebacks."""

from __future__ import annotations

import json

import pytest

from thermal_anomaly.cli import main


def test_bad_input_dir_exits_cleanly(tmp_path, capsys):
    rc = main(["run", "--input", str(tmp_path / "nonexistent")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_input_is_file_not_dir_exits_cleanly(tmp_path, capsys):
    f = tmp_path / "frame.png"
    f.write_bytes(b"")
    rc = main(["run", "--input", str(f)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_path_not_found_exits_cleanly(tmp_path, capsys):
    rc = main(["run", "--input", str(tmp_path), "--config", str(tmp_path / "no.json")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_bad_json_exits_cleanly(tmp_path, capsys):
    cfg = tmp_path / "bad.json"
    cfg.write_text("{not valid json", encoding="utf-8")
    rc = main(["run", "--input", str(tmp_path), "--config", str(cfg)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_config_schema_violation_exits_cleanly(tmp_path, capsys):
    cfg = tmp_path / "bad_schema.json"
    cfg.write_text(json.dumps({"loader": {"thermal_extensions": 999}}), encoding="utf-8")
    rc = main(["run", "--input", str(tmp_path), "--config", str(cfg)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err
