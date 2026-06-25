# Future Plans — research platform, presets & review UI

> Vision + agreed decisions + prioritised next steps for turning the detector
> into a research platform. **Durable decisions live in design §9**
> (`docs/design/pipeline-architecture.md`); **slice sequencing lives in
> `roadmap.md` (Phase 3)**. This doc is the human-facing narrative so we don't
> re-litigate it — captured from the 2026-06-24 grill. Live status is in
> `activeContext.md`. Pipeline×source×status map: `docs/pipeline-steps.md`.

## The vision (what we're building toward)

A platform to **compose, run, and compare** pipeline configurations. The user
sees the whole pipeline as a **"column board"**: one column per step
(load → profile → preprocess → segment → score → characterize → report), each
column holding the options/methods for that step as widgets (checkbox / radio /
dropdown by selection cardinality). Selecting options composes a pipeline; you
run it; you compare outputs across configs. Form factor will eventually be a web
app, but that is **deferred** — see "Front-end" below.

## Agreed decisions (2026-06-24 grill — canonical copy in design §9)

1. **The board is a renderer; its only output is a preset.** Any front-end reads
   the capabilities manifest (`thermal-anomaly --describe`, already built) and
   emits a **preset** = a config file run by `run --config`. The board never
   executes — UI stays fully decoupled from the engine.
2. **Front-end: config-file + CLI first (mandatory), web app deferred (kept open).**
   The CLI/config contract *is* the backend the web app will later talk to. We
   write zero web code now but make no decision that blocks it (stable
   `--describe`, preset, and per-run output schemas).
3. **Vocabulary: _preset_ vs _variant_.** A *preset* = a saved board state (a
   named config; may define ≥1 variant). A *variant* = one resolved
   `preprocess × segmenter × scorer` combo (design §2). No "scenario/workflow".
4. **Constraint model = declarative + minimal, extensible to a full graph.**
   Blocking rules live as *data* in the manifest/schema (one source of truth; CLI
   and any UI enforce identically — never hardcoded in a front-end). Encode only
   what exists today (the `implemented` flag + selection cardinality). The
   pipeline is otherwise fixed-all-on / OR-fused (ADR-0003), so real cross-step
   `requires`/`conflicts_with` edges don't exist yet — add them per-option only
   when a real rule appears (first ones arrive with `[FUTURE-DATA]` radiometric /
   PatchCore features). *Why minimal:* don't build a rules engine for hypothetical
   rules; "minimal" is just "full graph with zero edges", so it's not a one-way door.
5. **Not-implemented methods are shown, marked.** `--describe` will carry an
   `implemented: true|false` flag per method so a board can list research-only
   methods (PatchCore / SAM / saliency / autoencoder / radiometric) and gray them
   with a "research only" badge + tooltip. (v1's only "blocking" message.)
6. **Config identity = content hash + optional human label.** Each run/preset gets
   a hash (reproducibility, dedup) + optional label (readable dirs); output dir =
   `outputs/<label-or-hash>/`. Comparison MVP = the existing `compare` subcommand
   over those isolated dirs; auto-diff UI is later.
7. **Report scalability + anomaly-review UI are separate concerns**, not part of
   the board.

## What already exists (built; verify before re-doing)

> ⚠️ All Phase-2 work below is **UNCOMMITTED** in the working tree (HEAD =
> S-review; 61 tests pass). **Commit it before building further.**

- **Capabilities manifest** — `thermal-anomaly --describe` → JSON of
  steps × methods × params × defaults (`registry.py`). This is the data the board
  renders. *Gap: no `implemented` flag yet — only schema-enum (implemented) methods.*
- **Variant runner** — `run --methods a,b,c` runs each method single-channel + the
  default ensemble in one shared-upstream pass, into `outputs/<variant>/` with a
  `variant_id` manifest/report/CSV each. *This is the "isolated dir per config".
  Gap: dirs named by method only, no hash/label identity.*
- **Comparison** — `compare --runs <dir>` → `comparison.json` + `comparison.html`
  (FP-rate per frame, inter-method agreement, method scorecard; `metrics.py`).
- **Config + schema** — `config.json` + `config.schema.json` (single source of
  truth, validates + documents every param; YAML also accepted). ADR-0005.

## Prioritised next steps (build order — see roadmap.md Phase 3)

1. **Commit the uncommitted Phase-2 work** (it's functional; 61 tests pass). HITL.
2. **`implemented: true|false` flag in `--describe`.** Smallest slice toward the
   board; satisfies "show not-implemented, marked". AFK.
3. **Config identity (hash + optional label) + isolated output dirs.** AFK.
4. **Preset save/load** (named config files → `run --config`). AFK.
5. **Starter-config preset library** — the few configs worth testing first:
   `default-ensemble` (zscore+white_tophat), `zscore-only`, `add-otsu`,
   `clahe-signal`. (We already know zscore is the workhorse and otsu is an
   off-by-default anti-overfit hedge — ADR-0003/0004.) AFK.
6. **Report scalability fix** — static HTML hangs the browser at corpus size;
   paginate / lazy-load / cap. AFK.
7. **Anomaly-review / navigation UI** — browse, filter, triage detections. HITL (design).
8. `[FUTURE-IDEA]` **Web column-board front-end** — renders `--describe`, emits a
   preset; needs a backend executor + job state (`ProgressReporter`, design §5). HITL.

## Open questions (carried)

- Widget types per step: checkbox vs radio vs dropdown — decide per step from
  selection cardinality once the `implemented` flag + cardinality are in `--describe`.
- Blocked-widget UX: gray + tooltip vs inline message vs warning icon — defer to
  the front-end slice; the data (reason) comes from the manifest regardless.
- Comparison UX beyond the scorecard: side-by-side overlay grid (roadmap Phase 2).
- ~22 detections/frame (high-recall by design) — tune against the FP-rate metric,
  not by hand (use `compare`).
</content>
