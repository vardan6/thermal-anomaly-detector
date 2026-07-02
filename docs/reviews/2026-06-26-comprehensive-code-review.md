# Comprehensive Code Review - 2026-06-26

Scope: current working tree, compared against `activeContext.md`, `roadmap.md`,
`docs/requirements/thermal-anomaly-detector.md`,
`docs/design/pipeline-architecture.md`, ADR logs, implementation notes, and the
test suite.

Verification run:

```text
uv run pytest -q
129 passed in 18.20s
```

`pytest` was not directly on PATH in this shell, so verification used the
project-managed `uv` environment.

## Must fix now

Must fix now (2): #2, #3

| # | Finding | Risk | Value | Effort | Priority | Reason |
|---|---------|------|-------|--------|----------|--------|
| 1 | ADR-0008 / requirements require per-module polygon masks, border inset, and skipping border-clipped panels, but `Module` still carries only `bbox`; `_extract_modules()` accepts connected-component bboxes; scoring gates `panel_mask` inside bbox regions. See `docs/requirements/thermal-anomaly-detector.md:35`, `docs/requirements/thermal-anomaly-detector.md:37`, `docs/adr/0002-decision-log.md:25`, `docs/adr/0002-decision-log.md:43`, `thermal_anomaly/segment.py:33`, `thermal_anomaly/segment.py:154`, `thermal_anomaly/segment.py:209`, `thermal_anomaly/score.py:116`, `thermal_anomaly/score.py:207`. | high | high | high | should_fix_before_phase_complete | This is already the active roadmap work, not a completed-slice regression; keep it as the phase blocker before claiming the requirements are satisfied. |
| 2 | `patchcore-build` writes a normal-patch bank and tells users to configure `score.patchcore.bank_path`, but the schema rejects that property and `PatchCoreScorer` never reads it; the scorer builds its bank from the same frame it is scoring. See `thermal_anomaly/cli.py:971`, `thermal_anomaly/cli.py:1025`, `thermal_anomaly/cli.py:1029`, `thermal_anomaly/config.schema.json:193`, `thermal_anomaly/config.schema.json:196`, `thermal_anomaly/score.py:277`, `thermal_anomaly/score.py:304`, `thermal_anomaly/score.py:308`, `docs/user-guide.md:297`, `docs/user-guide.md:300`, `docs/design/pipeline-architecture.md:76`. | high | high | med | must_fix_now | The documented PatchCore workflow is unusable, and the implemented scorer is not the promised normal-memory-bank novelty detector. |
| 3 | Multi-variant `run` and `pipeline-demo` store variant-specific configs but reuse the base config hash for every variant. See `thermal_anomaly/cli.py:635`, `thermal_anomaly/cli.py:636`, `thermal_anomaly/cli.py:675`, `thermal_anomaly/cli.py:676`, `thermal_anomaly/cli.py:678`, `thermal_anomaly/cli.py:470`, `thermal_anomaly/cli.py:493`, `thermal_anomaly/cli.py:553`, `thermal_anomaly/cli.py:554`, `docs/design/pipeline-architecture.md:186`, `docs/design/pipeline-architecture.md:266`. | med | high | low | must_fix_now | Reproducibility/dedup identity is wrong: different effective configs can report the same `config_hash`. |
| 4 | `anomalib-run` writes `run.json.config.score.fuse_channels = ["anomalib_patchcore"]` and adds a top-level `research` key, but the canonical schema enum only allows in-tree scorer names and top-level `additionalProperties` is false. See `thermal_anomaly/anomalib_integration.py:356`, `thermal_anomaly/anomalib_integration.py:358`, `thermal_anomaly/anomalib_integration.py:359`, `thermal_anomaly/config.schema.json:157`, `thermal_anomaly/config.schema.json:160`, `docs/design/pipeline-architecture.md:186`. | med | med | low | should_fix_before_phase_complete | Research manifests are advertised as comparable `run.json` contracts, but their embedded config is not schema-valid. |
| 5 | Requirements list `multi-hotspot` as an extent bucket, but `_extent_bucket()` can only emit `hot-spot`, `diffuse-patch`, `partial-band`, `module-wide`, or degraded `region` / `large-region`. See `docs/requirements/thermal-anomaly-detector.md:47`, `docs/requirements/thermal-anomaly-detector.md:48`, `thermal_anomaly/characterize.py:124`, `thermal_anomaly/characterize.py:136`, `thermal_anomaly/characterize.py:138`, `thermal_anomaly/characterize.py:140`. | med | med | med | should_fix_before_phase_complete | Output taxonomy cannot satisfy the documented characterization contract for multi-hotspot candidates. |
| 6 | Tests still encode bbox-only segmentation and do not protect ADR-0008 behavior. `tests/test_segment.py:35` only checks bbox bounds; `tests/test_score.py:26` builds `SegmentationResult` from `Module(..., bbox=...)`. | med | high | med | should_fix_before_phase_complete | The most important geometry contract has no regression test; current tests would pass while preserving the known false-positive leak. |
| 7 | Loader extension handling can classify RGB files as thermal if a user config overlaps `loader.thermal_extensions` and `loader.rgb_extensions`; there is no guard to exclude files under known RGB directories from thermal discovery. See `thermal_anomaly/loader.py:93`, `thermal_anomaly/loader.py:94`, `thermal_anomaly/loader.py:107`, `docs/user-guide.md:912`. | med | low | low | backlog | Defaults avoid this by using PNG thermal and JPG/JPEG RGB, but custom configs can silently inflate frame counts and process visible images as thermal. |

## Notes

- The full test suite passes, so these are not failing-test regressions.
- The highest-risk issues are contract mismatches: the docs describe behavior that
  current code and tests do not yet enforce.
- Worktree was already dirty before review; no existing source changes were
  reverted or modified.

Recommended immediate action: fix #2 and #3 as small correctness slices, then
continue the planned ADR-0008 geometry slice for #1 and #6.

Docs impact: after fixes, update `docs/user-guide.md`, `docs/design/pipeline-architecture.md`,
`docs/requirements/thermal-anomaly-detector.md`, and `docs/pipeline-steps.md` where
they currently describe behavior that is either not implemented or no longer
represented by the schema.

## Second-pass review (2026-06-26, code-verified)

All 7 findings were re-checked against the working tree and **all 7 confirmed,
none rejected**. Verification points: `Module` carries only `bbox`
(`segment.py:38`) and scoring gates on `panel ∩ bbox` (`score.py:116`); the
PatchCore bank is built from the same frame it scores (`score.py:304`) and
`bank_path` is absent from the schema (`config.schema.json:196`); `config_hash`
is computed once from the base config and reused per variant (`cli.py:636,676`);
`anomalib` writes `fuse_channels=["anomalib_patchcore"]` + a top-level `research`
key against a root `additionalProperties:false` schema (`anomalib_integration.py:358`,
`config.schema.json:7,160`); `_extent_bucket` never emits `multi-hotspot`
(`characterize.py:124`); `tests/test_segment.py:36` asserts bbox bounds only;
`loader.py:101` discovers thermal by extension with no disjointness guard.

### Reprioritization (applied)

- **Distinguish bug vs pending plan.** #2 and #3 are bugs in shipped code and
  stay `must_fix_now`. **#1 (and #5, #6) are accepted-but-unimplemented plan** —
  ADR-0008 and the `[NOW]` requirements were accepted in the same 2026-06-26
  pass, so the code matches its pre-ADR state and nothing regressed. #1 is kept
  as `should_fix_before_phase_complete` and remains the active roadmap blocker.
- **#3 is do-first.** One-line fix (hash `variant.config(config)`, not the base
  config), silent corruption of run identity → highest leverage.

### Deepened findings

- **#2 is two problems.** (a) `bank_path` is unwired (schema + scorer). (b) The
  fallback that builds the bank from the **same frame being scored** is broken
  for novelty detection by construction: the anomaly is in its own bank, so its
  nearest-neighbour distance ≈ 0 and it scores low. Fix = wire `bank_path` **and**
  make the no-bank path warn / no-op rather than silently self-compare.
- **#7: fix the cause.** Prefer a config-load assertion that
  `thermal_extensions ∩ rgb_extensions = ∅` over directory-based exclusion — it
  kills the whole class, not one route.
- **#4: prefer a schema branch** (e.g. an explicit `research`/`x-research`
  extension namespace + a research-scorer enum) over merely relaxing
  `additionalProperties`, so research manifests stay validatable.
- **Regression tests for #3 and #2**, mirroring the #6 ask for #1: assert two
  variants with different effective configs get **different** `config_hash`, and
  that `score.patchcore.bank_path` validates and is loaded.

## Implementation slices (next steps)

Grouped by shared context so each bundle stays a single coherent working set.
These are review follow-up bundles, not roadmap checklist items. `roadmap.md`
still names the ADR-0008 prototype quad-fit slice as the next unchecked
implementation step. Suggested review-fix order: F1 → F2 → F3, while the
ADR-0008 geometry track remains F4.

**F1 — Config, manifest & schema integrity** (#3, #4, #7). Context:
`config.schema.json`, config validation, `cli.py` manifest build,
`anomalib_integration.py`, `loader.py`.
- #3: hash `variant.config(config)` per variant in `_run` and `_pipeline_demo`;
  regression test for distinct hashes across variants.
- #4: make research manifests schema-valid — add a research-scorer enum / schema
  branch for `fuse_channels` and a top-level `research` property (don't just open
  `additionalProperties`); validate the emitted `effective_config`.
- #7: assert `thermal_extensions ∩ rgb_extensions = ∅` at config load; test.
- Docs: note any schema change in `docs/user-guide.md`.

**F2 — PatchCore real memory bank** (#2). Context: `score.py` `PatchCoreScorer`,
`cli.py` `patchcore-build`, `config.schema.json` patchcore block, `user-guide.md`.
- Add `bank_path` to the schema patchcore block; load it in `PatchCoreScorer`.
- No-bank path: warn + no-op (do not self-compare the scored frame).
- Tests: `bank_path` validates and is read; built bank scores a held-out
  anomaly. Refresh user-guide PatchCore workflow.

**F3 — Characterize `multi-hotspot` bucket** (#5). Context: `characterize.py`
`_extent_bucket`, `config.schema.json` extent block, `tests/test_characterize.py`.
- Emit `multi-hotspot` (e.g. multiple disjoint hot components within a module);
  config-driven thresholds (no literals); test the new bucket.

**F4 — ADR-0008 panel geometry** (#1, #6). Already sub-sliced under
"Panel geometry" in `roadmap.md`; #6 (regression tests) folds into the
`Module`-polygon and score-on-polygon sub-slices.
