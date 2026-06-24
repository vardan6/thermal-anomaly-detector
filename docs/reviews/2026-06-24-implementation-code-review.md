# Review: Implementation Code And Contract Alignment

Date: 2026-06-24
Status: actionable review for next session; not an accepted ADR by itself.
Reviewed commit: `6408e24 Initial thermal anomaly detector implementation`

## Review Scope

This review checks the implemented code against the current project
requirements, design, ADRs, and implementation notes.

Primary documents reviewed:

- `docs/requirements/thermal-anomaly-detector.md`
- `docs/design/pipeline-architecture.md`
- `docs/adr/0001-decision-log.md`
- `docs/implementation-notes.md`
- `thermal_anomaly/*`
- `tests/*`
- `README.md`

Operational state checked:

- `.gitignore` was updated before the initial commit to avoid shipping local
  caches, coverage outputs, virtualenvs, input data, generated outputs, and
  agent-local files.
- Local commit created: `6408e24 Initial thermal anomaly detector implementation`.
- Push was attempted with `git push -u origin master`, but failed because no
  `origin` remote is configured.

## Executive Conclusion

The implemented pipeline broadly follows the intended first-pass architecture:
load frames, profile, preprocess, segment, score, characterize, write a manifest,
and generate CSV/HTML outputs. The most important algorithmic invariants are
mostly present in code: hot-only scoring, local module context, panel gating in
normal mode, degraded fallback, two preprocess signals, config-driven thresholds,
and corpus-level severity bucket assignment.

The main problems are contract drift and one correctness bug in the
advisory-and-continuing guarantee. Several docs describe web-readiness,
variant-runner, and output-schema features as current contracts, but the code has
only the default single-variant CLI path. That is acceptable if it is Phase 1
scope, but the docs should say so clearly or the missing contracts should be
implemented.

## Must Fix Now

Must fix now (1): #1

| # | Finding | Risk | Value | Effort | Priority | Reason |
|---|---|---|---|---|---|---|
| 1 | Missing or unreadable image files can crash the whole run instead of being logged-and-skipped. `cli.py` only catches `FrameDecodeError`, but `preprocess.py` reads file bytes in `_cache_key()` and `_decode_gray()` without converting `OSError` to `FrameDecodeError`. | high | high | low | must_fix_now | Violates ADR-0002: a bad frame must never halt the batch. |

Concrete references:

- `thermal_anomaly/preprocess.py`: `_decode_gray()` calls `path.read_bytes()`.
- `thermal_anomaly/preprocess.py`: `_cache_key()` also calls `frame.thermal_path.read_bytes()`.
- `thermal_anomaly/cli.py`: `_process_frames()` catches only `FrameDecodeError`.

Recommended fix:

- Catch `OSError` around file reads in `_decode_gray()` and `_cache_key()`.
- Raise `FrameDecodeError` with the frame path and original exception message.
- Add a test that deletes or points a `ThermalFrame` at a missing file and
  confirms the run records a skipped frame rather than crashing.

## Findings

| # | Finding | Risk | Value | Effort | Priority | Reason |
|---|---|---|---|---|---|---|
| 1 | Missing or unreadable image files can crash the whole run instead of being logged-and-skipped. | high | high | low | must_fix_now | Core runtime contract violation. |
| 2 | Web-readiness contracts are documented as current but not implemented: no `--describe`, no registry module, no `--methods`, no `variant_id`, and no `ProgressReporter`. | med | high | med | should_fix_before_phase_complete | Current docs overstate the implemented CLI/API contract. |
| 3 | Manifest schema drifts from docs: docs say `config_used` and lifecycle status values; code emits `config` and `"status": "ok"`. | med | med | low | should_fix_before_phase_complete | Future UI/report consumers will depend on stable manifest field names. |
| 4 | Per-detection contract is incomplete versus docs: no `variant_id`, no `thumbnail`, and `bbox` is pixel coordinates while normalized coordinates are stored separately as `norm_bbox`. | med | med | low | should_fix_before_phase_complete | Contract drift will compound when variant/report browsing lands. |
| 5 | Requirements say per-detection JSON output, but report output writes only CSV and HTML; detections exist inside `run.json`, not as a separate per-detection JSON artifact. | low | med | low | should_fix_before_phase_complete | Decide whether embedded manifest JSON satisfies this or add explicit JSON export. |
| 6 | Design says PNG/JPG plus value-preserving TIFF/`.npy` support, but default loader only discovers `.png`, and decode path uses OpenCV grayscale 8-bit semantics. | low | med | med | backlog | Current corpus is PNG, so this is readiness drift rather than an immediate bug. |
| 7 | README status is stale: it says only `load` plus run scaffolding is implemented, while profile/preprocess/segment/score/characterize/report are present. | low | low | low | backlog | Confuses handoff and onboarding, but does not affect runtime. |

## Finding Details

### 1. Advisory guarantee can be broken by file I/O

ADR-0002 says a single bad frame is logged-and-skipped, never the batch.
`profile_frame()` already treats unreadable frames as warnings, but
`preprocess_frame()` can raise plain `OSError` before it reaches the
`FrameDecodeError` path. The highest-risk case is `_cache_key()`, because it
reads the file before `_decode_gray()` runs.

This should be fixed before more feature work because all batch reliability
depends on it.

### 2. Web-readiness contracts are not implemented yet

The design and implementation notes list these as current contracts:

- capabilities manifest via `--describe`,
- registry and method metadata,
- `--methods a,b,c`,
- `variant_id`,
- `ProgressReporter`.

Current code exposes only:

- `thermal-anomaly run --input ...`,
- one default scoring path,
- static config/schema files,
- manifest/CSV/HTML outputs.

This is not necessarily a code flaw if Phase 1 is intentionally narrow. The
problem is documentation alignment. Either promote these as next work, or revise
the docs to say the CLI currently supports only the default single-variant path.

### 3. Manifest field names do not match the documented contract

Implementation notes describe a results manifest with `config_used` and status
values such as `pending`, `running`, `done`, and `failed`. Current code emits:

- `status: "ok"`,
- `config: <effective config>`.

Pick one contract and make code/docs/tests agree. If future web polling matters,
prefer lifecycle status values and reserve `"ok"` for a summary/outcome field.

### 4. Per-detection records are missing some documented fields

Current detection records contain the useful core data:

- stable-ish `detection_id`,
- `frame_id`,
- `module_id`,
- pixel `bbox`,
- `norm_bbox`,
- severity,
- extent,
- channel scores/hits,
- RGB tag,
- heuristic `maps_to`.

Missing or drifting from docs:

- no `variant_id`,
- no `thumbnail`,
- docs say `bbox` is normalized, while code uses pixel `bbox` and separate
  `norm_bbox`.

Recommended next-session decision: keep both pixel and normalized boxes, but name
them explicitly in the contract, for example `bbox_px` and `bbox_norm`.

### 5. Per-detection JSON is ambiguous

The requirement says output should include per-detection JSON/CSV. The current
run manifest contains per-frame detections as JSON inside `run.json`, and the
report stage writes a separate `detections.csv`, but there is no separate
`detections.json`.

Either interpretation can be valid. Make it explicit:

- If embedded `run.json` is enough, update requirements/design wording.
- If downstream tools need a flat detection artifact, add `detections.json`
  beside `detections.csv`.

### 6. Wider image format support is not present

The design mentions value-preserving TIFF and `.npy` support as cheap/readiness
work. Current config discovers only `.png`, and preprocessing decodes through
OpenCV grayscale, which is fine for the current non-radiometric PNG corpus but
not value-preserving for future 16-bit/radiometric paths.

This can remain backlog unless wider input formats become part of the next
deliverable.

### 7. README status is stale

`README.md` says:

> Implemented: `load` + run scaffolding (S1).

That no longer reflects the code. The README should say the default CLI pipeline
is implemented, with known gaps around web-readiness contracts, variant runner,
and wider input formats.

## Verification Notes

The test suite could not be verified in the current shell.

Observed environment problems:

- `uv` is not installed in PATH.
- `.venv/pyvenv.cfg` says the environment was created for Python 3.12.
- `.venv/bin/python` currently points to `/usr/bin/python3`, which is Python 3.14.4.
- `.venv/lib/python3.12/site-packages` contains Python 3.12 compiled packages.
- Running tests with Python 3.14 and Python 3.12 packages fails during collection
  with NumPy/OpenCV binary incompatibility errors.
- `.venv/bin/python -m pytest` reports `No module named pytest`.
- `.venv/bin/python -m pip` reports `No module named pip`.

The application code may still be correct, but this environment cannot prove it.
Before trusting runtime behavior, rebuild the dev environment with the intended
toolchain:

```bash
uv sync --extra dev
uv run pytest
uv run thermal-anomaly run --input input/task_images/92
```

If `uv` is unavailable, install Python 3.12 and use a clean virtualenv with:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Recommended Next-Session Order

1. Fix finding #1 first: convert preprocess file I/O failures to `FrameDecodeError`
   and add the missing skip-on-error test.
2. Rebuild the Python environment and run the full test suite.
3. Smoke-run the CLI on the provided corpus and inspect `outputs/run.json`,
   `outputs/detections.csv`, and `outputs/report.html`.
4. Decide whether web-readiness contracts are Phase 1 or Phase 2.
5. Align docs and tests around the chosen manifest/detection schema.
6. Update README status.
7. Defer TIFF/`.npy` support unless wider data support is promoted.

## Docs Impact

Accepted findings will affect:

- `docs/requirements/thermal-anomaly-detector.md`
- `docs/design/pipeline-architecture.md`
- `docs/implementation-notes.md`
- `README.md`
- possibly `thermal_anomaly/config.schema.json` if new output fields or CLI
  capabilities become configurable.

## Bottom Line

The implemented default detector is directionally aligned with the project plan,
but the batch reliability bug should be fixed before anything else. After that,
the next meaningful work is contract cleanup: make the docs, manifest schema,
per-detection schema, and CLI capabilities describe the same product.
