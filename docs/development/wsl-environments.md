# WSL Environments

This project is used from WSL against a repository stored on `/mnt/c`. The
project environment must use a stable Python interpreter path; otherwise plain
`uv run ...` can decide `.venv` is incompatible and rebuild it repeatedly.

## Required Interpreter

Use the repo's checked-in Python selection:

- `.python-version` pins `3.12.13`
- `[tool.uv] python-preference = "only-managed"` forces uv-managed Python
- `requires-python = ">=3.12,<3.13"` rejects Python 3.13/3.14 environments

That combination keeps `.venv/bin/python` pointed at uv's CPython 3.12.13
instead of whichever system Python a WSL distro happens to expose.

## UV Rule

`uv` is safe to use here, but its default behavior matters:

- plain `uv sync` and `uv run` target `.venv`
- `.venv` is the canonical project environment
- `.venv-26` is a legacy fallback only; do not use it unless active context
  explicitly says to
- project config forces `link-mode = "copy"` and `concurrent-installs = 1`
  because this repository lives on `/mnt/c`, where hardlink/clone installs and
  parallel wheel extraction can fail during large package installs

If `uv` prints `Removed virtual environment at: .venv`, it decided the existing
environment was incompatible with the current interpreter/settings and is
recreating it. In this project that usually means one of:

- `.venv` was created before the exact CPython 3.12.13 pin.
- The env was partially created by a failed install.
- The Python interpreter behind the env changed.

That removal is expected `uv` behavior, but it is expensive and risky on
`/mnt/c`; avoid it by keeping the checked-in Python pin and `tool.uv` settings
intact.

## Setup

Create or refresh the environment with:

```bash
uv sync --extra dev
```

Run commands with:

```bash
uv run python -m pytest -q
uv run thermal-anomaly --version
```

For repeated CLI use after a successful sync, skip the sync check:

```bash
uv run --frozen --no-sync thermal-anomaly --version
```

## Verification

Minimum checks:

```bash
uv run python -c "import cv2, numpy, thermal_anomaly; print('ok')"
uv run python -m pytest -q tests/test_loader.py tests/test_register.py tests/test_segment.py tests/test_trace_explain.py
```

If those pass, the environment works for imports, tests, and CLI verification.

## Syncing After Dependency Changes

When `pyproject.toml` or `uv.lock` changes:

1. Run `uv sync --extra dev`.
2. Use plain `uv run ...` or direct `.venv/bin/...` commands afterward.

## Conflict Warnings

- Do not loosen `.python-version` back to `3.12`; that can let different WSL
  contexts choose different 3.12 patch releases.
- Do not set `python-preference = "system"` here.
- If an environment gets partially recreated or looks mixed, delete that env
  directory and rebuild it from the lockfile.

## Recommendation For Agents

When a coding agent starts, it should:

1. Use plain `uv run ...` for project commands.
2. Use `uv run --frozen --no-sync ...` only after a known-good sync when avoiding
   sync checks matters.
3. Treat `.venv-26` as obsolete unless current project state says otherwise.

This keeps the common launch command stable while avoiding repeated `/mnt/c`
reinstalls.
