# Review: Implementation Code — Independent Second Pass

Date: 2026-06-24
Status: actionable review for next session; not an accepted ADR by itself.
Reviewed commit: `da04b1d` (code unchanged from `6408e24`; working tree has
uncommitted HTML-report sort change in `report.py` + `report.html.j2`).
Companion to: `docs/reviews/2026-06-24-implementation-code-review.md` (the
"first-pass" review, validated below).

## Review Scope

Independent re-review of the same surface as the first-pass review, plus a fresh
read for issues it did not raise. Documents and code read in full:

- `docs/requirements/thermal-anomaly-detector.md`, `docs/design/pipeline-architecture.md`,
  `docs/adr/0001-decision-log.md`, `docs/implementation-notes.md`, `README.md`
- `thermal_anomaly/{cli,loader,profiler,preprocess,segment,score,characterize,report,config}.py`
- `thermal_anomaly/{config.json,config.schema.json}`, `templates/report.html.j2`
- `tests/*`

Operational verification performed this pass (the first-pass review could not):

- `uv run pytest -q` → **28 passed in ~11s**. The environment is healthy; the
  first-pass "Verification Notes" (uv missing, py3.12/3.14 mismatch, pytest not
  importable) are **stale** — `uv` resolves and runs the suite fine now.
- Reproduced finding #1 directly (see below): a missing thermal file leaks
  `FileNotFoundError`, not `FrameDecodeError`.

## Executive Conclusion

The first-pass review is accurate. Every one of its seven findings is valid; I
found no false positives in it. Its priority call is right: **finding #1 is the
only true correctness bug and should be fixed first.**

I add six findings it did not raise. None are release-blockers, but two matter:
the **bilateral-denoise parameter is in the wrong unit scale** (a recall risk for
exactly the faint/diffuse regime ADR-0003 prioritizes), and the **existing
decode-error test gives false confidence** because it only covers a corrupt-but-
present file — never the missing-file path that finding #1 is about.

## Validation Of The First-Pass Findings

| # | First-pass finding | Verdict | Note |
|---|---|---|---|
| 1 | Missing/unreadable files crash the batch (OSError not converted) | **Confirmed — reproduced** | Critical. See below; existing test does not cover it. |
| 2 | Web-readiness contracts documented as current but absent (`--describe`, registry, `--methods`, `variant_id`, `ProgressReporter`) | **Confirmed** | No `registry` module exists; CLI has only `run`. Pure doc drift. |
| 3 | Manifest field drift: docs `config_used` + lifecycle status; code `config` + `status:"ok"` | **Confirmed** | `cli.py:216,217`. Also undocumented `schema_version: 4`. |
| 4 | Per-detection record missing `variant_id`, `thumbnail`; `bbox` pixel vs normalized naming | **Confirmed** | `characterize.py:62-81`; notes line 27 says `bbox` is normalized. |
| 5 | Requirements say per-detection JSON; only CSV + embedded `run.json` exist | **Confirmed** | No standalone `detections.json`. Genuinely a wording-vs-artifact decision. |
| 6 | Wider format support (TIFF/`.npy`) absent; PNG-only default, 8-bit decode | **Confirmed** | `config.json` `thermal_extensions:[".png"]`; `_decode_gray` is `IMREAD_GRAYSCALE`. Backlog is the right call. |
| 7 | README status stale ("Implemented: `load` + run scaffolding (S1)") | **Confirmed** | `README.md:27`. Whole pipeline is implemented. |

### Reinforcing finding #1 with a reproduction

```
ThermalFrame(thermal_path=Path('/no/such/file.png')) → preprocess_frame(...)
→ LEAKED FileNotFoundError: [Errno 2] No such file or directory
```

Root cause is exactly as the first-pass review states, and the order makes it
worse than described: `_cache_key()` (`preprocess.py:173`) calls
`frame.thermal_path.read_bytes()` **before** `_decode_gray()` is ever reached, so
when a cache dir is configured (always, in the CLI) the crash happens at the
cache-key step. `cli.py:147` catches only `FrameDecodeError`, so the whole batch
dies on the first missing/permission-denied file — a direct ADR-0002 violation.

**Add to the first-pass fix:** `tests/test_preprocess.py::test_undecodable_frame_raises`
only writes a corrupt-but-present file (`bad.write_bytes(b"not a png")`), which
exercises the `imdecode → None` branch, **not** the I/O branch. It therefore
gives false confidence that bad frames are handled. The new test must point a
frame at a missing path (and ideally an unreadable one) and assert the batch
records a skip — covering both `_cache_key()` and `_decode_gray()`.

## Additional Findings (not in the first-pass review)

| # | Finding | Risk | Value | Effort | Priority | Reason |
|---|---|---|---|---|---|---|
| A | Bilateral-denoise `sigma_color` is on the 8-bit scale (25.0) but is applied to the **MAD-normalized** signal (range ≈ ±10), so the filter degenerates toward a plain Gaussian blur and stops being edge-preserving. | med | high | low | should_fix_before_phase_complete | Over-smoothing the faithful signal blurs faint/diffuse patches into background and lowers their z-score — the exact recall ADR-0003 says not to lose. |
| B | The decode-error test covers only a corrupt-present file, not the missing-file path of finding #1. | med | high | low | must_fix_now (with #1) | Masks the very bug under fix; false green. |
| C | No top-level error handling in `main`/`_run`: a bad `--input`, unreadable/invalid `--config`, or schema `ValidationError` prints a raw traceback. | low | med | low | backlog | "Never halts" is about frames; fatal config errors still deserve a clean message + nonzero exit, not a stack dump. |
| D | `_module_for()` assigns a candidate whose centroid lands in an inter-module gap to `modules[0]`, then characterize uses that module's area for extent/severity. | low | low | low | backlog | Mislabels module identity and can skew the extent fraction for a boundary-spanning blob. Rare. |
| E | Redundant per-frame I/O/decode: profiler reads+decodes, `_cache_key` reads full bytes, `_decode_gray` reads+decodes again → up to 3 reads + 2 decodes per cache-miss frame (2 reads on a cache hit). | low | low | med | backlog | Fine at 357 frames, but it scales with the corpus; flag against the design's "quality over speed unless serious overhead." |
| F | RGB pairing is by bare filename stem across the entire tree (two full `rglob` walks); colliding stems in unrelated subdirs can mis-pair. | low | low | low | backlog | No impact on the current single-track corpus; latent on merged/multi-track inputs. |

### A. Denoise parameter is in the wrong unit scale (most important new item)

`preprocess.py` runs `decode → polarity → mask → robust_clip → robust_normalize
→ denoise → clahe`. By the time `_denoise()` runs, the signal is in **median/MAD
units** (`_robust_normalize`, typical magnitude a few units, hot tail maybe ~10).
`cv2.bilateralFilter` is then called with `sigmaColor=25.0` (`config.json`
`preprocess.denoise.sigma_color`). Bilateral's range kernel only preserves edges
whose intensity step is comparable to `sigmaColor`; at 25 normalized units almost
every real edge is "within color sigma," so the bilateral collapses toward an
ordinary spatial Gaussian. That contradicts the docstring intent ("edge-preserving
denoise so faint patches survive") and risks washing out the low-ΔT diffuse
patches before scoring — the precise failure ADR-0003 warns about.

This is a tuning/units issue, not a logic bug, so I cannot prove the recall loss
without the marked corpus — but it is cheap to correct and high-value to validate.
Recommended: derive `sigmaColor` from per-image robust stats (e.g. a small
multiple of the MAD, consistent with the "no magic literals / per-image stats"
invariant) rather than a fixed 8-bit-scale constant, and eyeball the faithful
signal on the user-marked frames before/after.

## What I Did Not Find Wrong (spot-checks that passed)

- **Panel-gating is genuinely mandatory** (`score.py:190` `fused &= seg.panel_mask`),
  and degraded mode still gates to the full valid mask. ADR-0003 honored.
- **Hot-only / local-relative** z-score is per-module median/MAD with upper-tail
  clipping (`score.py:106-109`); no global threshold, no cold channel.
- **Otsu computed-but-not-fused** by default and still recorded per candidate —
  matches ADR-0003/0004.
- **Preprocess cache key** hashes only the `preprocess` sub-config + source bytes
  + code version (`preprocess.py:170-176`), so segment/score retuning correctly
  does **not** invalidate the cache. Good boundary.
- **Severity buckets** are a true run-level pass over all detections
  (`cli.py:181-194`), as ADR-0001 requires.
- **`norm_bbox`** uses the correct `(width,height)` orientation from `pre.shape`.
- **CSV** header is the union of all rows' keys with base order preserved
  (`report.py:63-80`); `extrasaction="ignore"` drops nothing because every key is
  in `fieldnames`.

## Recommended Next-Session Order (merged with first-pass)

1. **Finding #1 + B together:** convert `OSError` to `FrameDecodeError` in both
   `_cache_key()` and `_decode_gray()`, and add a *missing-file* skip test (not
   just corrupt-file). Keep the existing corrupt-file test.
2. **Finding A:** make `sigma_color` per-image / MAD-relative; validate on the
   user-marked frames so the faint-patch recall is not silently degraded.
3. Decide Phase-1 vs Phase-2 for the web-readiness contracts (first-pass #2), then
   align `docs/implementation-notes.md` manifest/detection schema with the code
   (first-pass #3, #4): rename to `config`/`status` semantics actually emitted, or
   change the code; pick `bbox_px`/`bbox_norm` naming.
4. Resolve the per-detection-JSON wording (first-pass #5) and refresh README
   status (first-pass #7).
5. Backlog: findings C–F and wider input formats (first-pass #6).

## Bottom Line

The first-pass review is trustworthy and correctly prioritized — finding #1 is the
real bug and the rest is contract/doc cleanup. The two things it missed that are
worth acting on now are (B) the decode test does not actually cover the missing-file
path it claims to protect, and (A) the denoise parameter is in the wrong unit scale
and may be quietly eroding faint-patch recall. Everything else I found is backlog.
