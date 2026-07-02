# Session capture — research-platform vision grill (2026-06-24)

> Verbatim-ish record of the session that produced design §9 + roadmap Phase 3.
> The user's requests are preserved (spelling/grammar/formatting cleaned, meaning
> unchanged). Replies are summarised to their substance. Decisions are canonical
> in design §9; vision/priority in `docs/future-plans.md`. Kept so we don't repeat
> this discussion.

---

## Request 1 — Architect the research workflow / list the pipeline steps

> I'd like to design and architect my research workflow, which is to test
> different configurations, different workflow steps and stages, and different
> methods and algorithms for an anomaly detector. First I need to list all the
> workflow steps — all the processes images pass through. For example: starting
> from finding them, how we list them, how we sort (or don't sort), what
> preprocessing is done, what initial measurements / observations / classifying
> is done, and what decisions can be made from this initial image analysis. I
> want both what's already implemented and what's only documented in research,
> design, or requirements — with its source. For each **Pipeline Step** I want to
> know its current state/source, how to call it properly, and whether it's
> implemented, in design specs, in requirement specs, or in research documents.
> Gather this into a table.

**Reply (summary).** Surveyed all code + docs and produced a pipeline×source×status
table → saved as `docs/pipeline-steps.md`. Canonical order:
`load → profile → preprocess → segment → score → characterize → report`, plus the
cross-cutting research-platform layer and the full config surface. Each row tagged
Implemented / Stub / Documented-only with code location + design/ADR/research source.

## Request 2 — Write it into a document

**Reply.** Created `docs/pipeline-steps.md` (the table above).

## Request 3 — The platform vision (the big brainstorm)

> I want a platform/application — CLI, script, or web-based. It should show the
> pipeline/workflow itself: every pipeline step containing every option we
> listed, with checkboxes or other selection types (dropdown if only one option,
> radio buttons, whatever is best — still to decide). I picture horizontally
> moving **columns**: the first column holds options for step 1 and indicates its
> status when run; the second column holds all options for step 2; and so on —
> each column a "virtual column" holding the widgets for its step.
>
> It should do **pre-checks**: if an option in the step-2 column is selected, it
> blocks certain options in the step-3 column. I should see this — a marker /
> indicator, or the widget grayed out. I want to see the full pipeline with all
> options on one page (we don't have many steps, so one page works). Selecting /
> deselecting should validate and change what's active in the next column.
>
> When an option is blocked it should also carry a **message** — e.g. selecting a
> widget in step 2 grays (or reds) widgets in the next column saying they're
> blocked. I lean toward gray + a tooltip explaining why, or a warning icon with
> a tooltip; short messages could print next to the widget. (Still brainstorming.)
>
> Some steps hold processing actions/configs; some hold algorithms / methods /
> approaches / libraries. I want to specify these and then **run the pipeline
> based on the current window state** (the selected options).
>
> I also want to **save the window state as a preset** — call it a workflow,
> pipeline scenario, pipeline config, whatever is proper. Beside presets, we
> should define the **most valuable workflow configs** to test first. We already
> know some configs must be included, some are better left off, and that only
> ~2–3 algorithms work well on this data — but we also added several more
> methods that aren't implemented yet. I want those **not-implemented** options
> shown too, marked accordingly (e.g. at the bottom of the column) as researched/
> considered but not implemented.
>
> I also want to **compare results**. Not sure how yet — maybe each config has a
> unique name (from its options, a hash, or manual), and all output for a run is
> stored in a separate isolated directory so we can later open several and
> compare (manually in the simple case, since they're already separated).
>
> Then we should revisit how output is dumped. The current HTML report works
> somewhat but isn't good — it's too large and hung my browser, so it needs
> revisiting (maybe later). And we need a proper **anomaly-review / navigation /
> reporting UI** to monitor and review the detected anomalies. Use the Grill Me /
> Grill with Docs skill to process this.

**Reply (summary).**

- *Grill skill not installed this session* — grilled directly instead.
- **It's 6 products, not one:** (1) config board, (2) constraint engine,
  (3) run isolation + identity, (4) comparison view, (5) anomaly-review UI,
  (6) output-format overhaul — plus a starter-config library. Forced prioritisation.
- **The board can't exist before the capabilities manifest** — design §5 says the
  manifest renders the board, and it's the next roadmap item. The board's only
  output is a preset config; the UI is a renderer. So build the config+CLI
  contract first; web/TUI/CLI form factor becomes a *late* decision.
- **"Show not-implemented, marked" is nearly free** if the manifest lists each
  method with an `implemented` flag → UI grays + badges automatically.
- **Pushback on the constraint engine:** the current pipeline has almost no real
  cross-step conflicts (preprocess fixed-all-on, segment OR-fuses, score fuses a
  configurable set) — the only genuine block today is "not implemented". Don't
  build a dependency-graph engine for rules that don't exist; do it declaratively
  but minimally, extensible later.
- **HTML hang is a bug, not a vision item** — pull it out as its own slice.
- **Naming:** use *preset* (saved board state) + *variant* (method combo, already
  in design §2). Don't add new vocabulary.
- **Comparison:** the user's own MVP (isolated dirs, manual side-by-side) is right;
  `run.json` already stores the full config.

### The four forks (answered)

| Fork | Decision |
|---|---|
| First slice | **Capabilities manifest (`--describe`)** — the data contract the board renders. |
| Front-end | **Config-file + CLI first (mandatory)**; web app *will* happen but is deferred / kept in mind. |
| Constraints | **Declarative + minimal**, extensible to a full graph. *(User asked the diff: minimal = `implemented` flag + cardinality only; full graph adds `requires`/`conflicts_with`/`enables` between options. Same data model — minimal is "full graph with zero edges", so not a one-way door. This project has no real edges yet.)* |
| Config identity | **Content hash + optional human label**; `outputs/<label-or-hash>/`. |

## Request 4 — Capture everything; check what's already implemented; make future-plans.md

**Reply (summary).** **Key finding:** the user was right — most of what we "decided
to build first" already exists in the working tree but is **UNCOMMITTED** (HEAD =
S-review; 61 tests pass):
`--describe`/`registry.py`, variant runner (`--methods`, `outputs/<variant>/`),
`metrics.py` + `compare`, backlog D/E/F. `roadmap.md`/`activeContext.md` were
already reconciled by a prior session; the design doc partially. Remaining **gaps**
for the UI vision: no `implemented` flag in the registry, no hash/label config
identity, no preset save/load, report doesn't scale. Captured to design §9, roadmap
Phase 3, `docs/future-plans.md`, this file, and `progress.md`.

**Next AFK slice toward the vision:** add the `implemented: true|false` flag to
`--describe`. First, commit the uncommitted Phase-2 work.
</content>
