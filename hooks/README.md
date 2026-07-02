# Git Hooks

This repository keeps its shared git hooks in `hooks/`.

## Install

Run this once per clone:

```bash
git config core.hooksPath hooks
```

## Current hooks

- `pre-commit` runs `uv run pytest -q` from the repository root.

The hook intentionally fails fast if `uv` is not installed, because the project
already uses `uv` as the primary workflow tool.
