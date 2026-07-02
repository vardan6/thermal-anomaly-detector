# Future Plans — deferred backlog and longer-horizon ideas

> This doc holds deferred work that should not stay in `roadmap.md`. Durable
> product/architecture decisions live in `docs/design/pipeline-architecture.md`
> §9. Active slice sequencing lives in `roadmap.md`; live session state lives in
> `activeContext.md`.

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

## Deferred from the roadmap

These are intentionally out of `roadmap.md` because they are not the next active
vertical slices.

- **Wider input formats.** PNG-only default + 8-bit OpenCV decode is still the
  supported path. Value-preserving 16-bit TIFF / `.npy` ingest stays deferred
  until wider data is promoted.
- **Web column-board front-end.** Render `--describe`, emit a preset, and keep
  execution/job state decoupled from the engine. This remains a later product
  step after the CLI/config workflow.

## Scope expansions

These require new data, a product decision, or both before they should re-enter
the active roadmap.

- `[FUTURE-DATA]` **Radiometric branch.** Add °C / IEC ΔT severity, 16-bit
  TIFF/`.npy` value-preserving read, and FLIR/DJI/SIYI vendor radiometric
  parsing.
- `[FUTURE-DATA]` **Saliency / region-growing refinement.** Add saliency-driven
  refinement and a SAM segmentation backend.
- `[FUTURE-IDEA]` **FastAPI web app.** Add a column-board config editor,
  run-status timeline, and output-browse pages on top of the existing CLI/output
  contracts.
- `[FUTURE-IDEA]` **Autoencoder / supervised paths.** Extend beyond the current
  classical + PatchCore research path and support the full 12-class taxonomy as
  labels.
- `[FUTURE-IDEA]` **Docker image.** Primarily for future web-app deployment.

## Front-end notes

- The board stays a renderer of `--describe`; its only output is a preset config
  for `run --config`.
- The first front-end should consume declarative constraints from the
  manifest/schema rather than hardcoding workflow rules.
- Widget choices and blocked-state UX stay open until the front-end slice is
  active.
