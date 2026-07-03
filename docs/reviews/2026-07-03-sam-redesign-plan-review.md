# SAM/RGB Redesign Plan Review — 2026-07-03

Scope: current roadmap, active context, requirements/design/ADR/research docs, and
current implementation state for the SAM-on-RGB redesign. Focus is plan correctness,
doc/code drift, missing gates, and implementation risks before the SAM backend lands.

## Summary

The redesign direction is technically sound: the old thermal-only classical path is
the wrong binding constraint for this corpus, and moving segmentation to paired RGB
with a calibrated RGB→thermal transfer is the right high-leverage pivot.

The main risk is not SAM itself. The main risk is accepting a weak registration
story too early. Close-range RGB/Thermal rigs can fail under parallax unless the
scene is near-planar, the target depth is narrow, or the capture geometry is designed
to be parallax-free. This project has a ground-oblique, close-range corpus, so the
Q2 gate needs stricter, machine-readable pass/fail criteria before a SAM mask is
allowed to control scoring.

Focused verification run:

```bash
.venv/bin/pytest -q tests/test_loader.py tests/test_register.py tests/test_segment.py tests/test_trace_explain.py
```

Result: `24 passed in 3.22s`.

## Must Fix Now

Must fix now: none for code execution today, because SAM is not yet wired into
production scoring.

Must fix before the next SAM implementation slice: findings 1, 2, 3, and 4. These
are not cosmetic; they determine whether the next slice implements the right contract.

## Findings

| # | Finding | Risk | Value | Effort | Priority | Reason |
|---|---|---|---|---|---|---|
| 1 | Roadmap is stale for shipped register and RGB-pairing slices | med | high | low | should_fix_before_phase_complete | `activeContext.md` and code say register + pairing hardening shipped, while `roadmap.md` still lists both as unbuilt |
| 2 | `run` does not execute `register`, but design says pipeline order is `load → profile → preprocess → register → segment...` | med | high | med | should_fix_before_phase_complete | Future SAM code could drift between demo and production unless the contract is clarified or integrated |
| 3 | Current degraded mode still scores the full frame, directly violating ADR-0009's loud skip rule | high | high | low | should_fix_before_phase_complete | This is the historical false-positive source; tests still assert full-frame fallback |
| 4 | Q2 registration gate lacks a concrete stability harness and thresholds | high | high | med | should_fix_before_phase_complete | "near-constant H" and "few thermal px" are not enough to automate or repeat the go/no-go |
| 5 | Registration failure returns a scale-only `H`, which the design explicitly rejects as a real transfer | high | med | low | should_fix_before_phase_complete | Safe only while used for demo; dangerous if future SAM path consumes non-converged results |
| 6 | SAM backend config surface is not yet represented in schema/default config | med | high | med | should_fix_before_phase_complete | Roadmap requires `segment.sam.model`, but schema still allows only classical backends |
| 7 | Prompt A/B plan mixes SAM 3 text prompts and SAM 2.1 visual prompts but does not define one comparable result format | med | med | med | should_fix_before_phase_complete | Without a normalized mask-selection contract, the A/B can compare prompt APIs rather than segmentation quality |
| 8 | `pipeline-steps.md` canonical order and Stage 3 wording contradict ADR-0009 | med | med | low | backlog | The doc still says canonical order omits `register` and "Detection never requires segmentation" |
| 9 | Hardware/model table has a source discrepancy for SAM 3 parameter count | low | med | low | backlog | Ultralytics lists 473.6M for its benchmark table; Meta's official repo describes SAM 3 as 848M parameters |
| 10 | Research source quality is mixed; some SAM claims rely on secondary sources where official docs now exist | low | med | low | backlog | Replace Roboflow/Medium-style references with Meta/Ultralytics/arXiv where possible |
| 11 | Cleanup plan may remove useful evaluation/debug machinery too aggressively | med | med | low | backlog | Compare/metrics/anomalib paths are de-scoped, but they are still useful for measuring SAM rollout quality |

## Detail

### 1. Roadmap State Is Stale

`activeContext.md` says the register AFK build shipped: `register.py` estimates
RGB→thermal `H`, `pipeline-demo` emits a register step, and Q2 HITL review is next.
The code supports that: `thermal_anomaly/register.py` exists, tests cover it, and
`pipeline-demo` calls `_emit_register_trace()` before `segment_frame()`.

`roadmap.md` still lists "RGB↔thermal registration + demo overlay" as an unchecked
"AFK to build" item. The same drift exists for RGB pairing. The roadmap says
`loader.py` still pairs by bare stem across the whole tree, but current loader code
matches by track directory and fails loud on ambiguity; `tests/test_loader.py` covers
same-stem cross-track and ambiguous same-track cases.

Recommendation: update `roadmap.md` to mark the AFK build complete but leave the HITL
Q2 decision open. Mark RGB pairing hardening complete. The next work item should be
"Q2 gate decision + threshold/harness", not "build register".

### 2. Demo/Register Path Does Not Match Production Yet

Architecture now says the fixed pipeline is:

```text
load → profile → preprocess → register → segment → score → characterize → report
```

`pipeline-demo` does this for observability:

```python
_emit_register_trace(collector, frame, pre, variant_config)
seg = segment_frame(pre, variant_config, tracer=collector.emit)
```

Production `run` still does:

```python
pre = preprocess_frame(...)
seg = segment_frame(pre, config)
scored = score_frame(pre, seg, ...)
```

That may be acceptable during Q2 demo validation, because SAM is not in production
yet. It should be made explicit. Otherwise the docs promise a fixed all-on register
stage while production execution has no register record, no `H`, no registration
warnings, and no manifest evidence.

Recommendation: either wire a lightweight `register` result into `run` now, or state
clearly that `register` is currently a `pipeline-demo` gate artifact and becomes a
production stage only when SAM consumes it.

### 3. Loud Degraded Mode Is Still Unimplemented

ADR-0009 correctly reverses the old degraded behavior: a frame with no panels must
be flagged/skipped, not silently full-framed. Current `segment_frame()` still creates
a `full_frame` module from `pre.valid_mask` when confidence is low. `tests/test_segment.py`
still names and asserts `test_blank_frame_falls_back_to_degraded_full_frame`.

This is known in the roadmap, but it is important enough to keep near the top. If
SAM or registration fails and this branch remains reachable, the project re-enters
the exact false-positive mode the redesign is meant to eliminate.

Recommendation: before SAM masks can feed scoring, split degraded behavior into:

- `classical_fallback_allowed=true`: old fallback only for explicit no-GPU/debug mode.
- primary SAM mode: no panels or non-converged registration creates a skipped/flagged
  frame with no scoring candidates.

### 4. Q2 Gate Needs Real Thresholds And A Reproducible Harness

The docs say the Q2 gate is "corner reprojection error within a few thermal px" and
"H near-constant across the 5 frames." That is directionally right but not actionable
enough.

The gate needs a small artifact format and command, not just eyeballing overlays:

```json
{
  "frame_id": "...",
  "method": "correspondences",
  "H": [...],
  "mean_reproj_error_px": 1.7,
  "max_reproj_error_px": 3.9,
  "edge_overlap": 0.42,
  "converged": true
}
```

Then compare the 5 frames with explicit thresholds. Suggested initial gates:

- Require at least 4, preferably 6-8, panel-corner correspondences per validation frame.
- Pass per frame only if `max_reproj_error_px <= 5` and `mean_reproj_error_px <= 2`.
- Measure warped panel-mask overlap on hand-marked panel corners, not only global edge overlap.
- Compare `H` by projecting the same RGB panel corners through each candidate `H` and measuring thermal-pixel spread. Do not compare raw matrix coefficients directly.
- Treat distance/row changes as separate strata. A single `H` may be valid for one depth band and wrong for another.

External check: RGB/Thermal co-registration literature explicitly calls out parallax
as a failure mode for multi-view RGB-T systems and notes that parallax-free setups
reduce registration to planar homography only when optical geometry is constrained.
That reinforces the project's decision to validate `H` first, but it also means
"fixed rig" alone is insufficient proof.

### 5. Scale-Only Registration Fallback Is Unsafe If Consumed

`estimate_homography()` returns a non-converged result with scale-only `H` on failure.
That is useful for rendering a "bad overlay" in the demo. It must not become the
mask-transfer input for SAM scoring.

Recommendation: make the future SAM segmenter require `RegistrationResult.converged`
and acceptable reprojection metrics before warping masks. If not, return a loud skip
record. Do not let `warp_rgb_to_thermal()` consume scale-only `H` in primary mode.

### 6. SAM Backend Contract Is Still Missing From Config

The roadmap says `segment.sam.model` should point to a `checkpoints/*.pt` path and
be schema-validated. Current schema still describes `segment.backends` as an array
of only `intensity_band` and `geometric`; `registry.py` lists `sam` only as a research
stub.

Recommendation: define the SAM config before implementation:

```json
{
  "segment": {
    "backend": "sam_rgb",
    "sam": {
      "model": "checkpoints/sam2_b.pt",
      "device": "cuda",
      "prompt_mode": "box_exemplar",
      "text_prompts": ["solar panel", "photovoltaic module"],
      "confidence_threshold": 0.25,
      "min_mask_area_frac": 0.001,
      "max_mask_area_frac": 0.25
    }
  }
}
```

Also decide whether `segment.backends` remains a multi-select OR fusion or becomes
a single primary backend with explicit fallback. For SAM rollout, a single primary
backend is safer because OR-fusing failed classical masks with SAM masks can re-admit
grass/background.

### 7. SAM 2.1 vs SAM 3 Prompt A/B Needs A Normalized Output Contract

The plan correctly notes that SAM 2.1 does not do concept/text prompting in the same
way SAM 3 does. Official Meta SAM 3 docs describe text prompt support and all-instance
open-vocabulary segmentation. Ultralytics also separates SAM 3 concept segmentation
from SAM/SAM2-style visual prompts, where points/boxes/masks segment the indicated
object rather than all instances of a concept.

Recommendation: evaluate all variants through the same downstream contract:

- Input: RGB image plus optional prompt spec.
- Output: list of per-module masks in RGB pixel coordinates with scores.
- Post-filter: area, polygon/quad plausibility, mask count, sky/grass/post exclusion.
- Transfer: only after registration gate passes.

Do not compare "text prompt produced 30 masks" against "one box prompt produced one
mask" without a mask-selection/expansion step. For SAM 2.1, plan how one exemplar
box becomes all modules: repeated prompting, grid/box proposals, or SAM automatic
mask generation plus panel-shaped filtering.

### 8. Pipeline Steps Doc Has Contradictions

`docs/pipeline-steps.md` has a Stage R section, but its canonical order still omits
`register`. It also says "Detection never requires segmentation," which conflicts
with ADR-0009's mandatory panel-gating and loud skip behavior.

Recommendation: update this doc after the roadmap cleanup. The simplest wording is:

```text
Current production order: load → profile → preprocess → segment → score → characterize → report.
SAM target order: load → profile → preprocess → register → segment → score → characterize → report.
```

Then make "Detection never requires segmentation" historical/classical-only, not
the target behavior.

### 9. Hardware Table Needs Source Caveat

The design table uses Ultralytics' SAM 3 size/parameter benchmark: 3.45 GB and
473.6M parameters. Meta's official repository describes SAM 3 as 848M parameters
for the detector/tracker model. This may be a counting-scope difference, but the
doc should not present one number as universal truth.

Recommendation: keep the checkpoint size and measured local VRAM as the operational
facts. Add a note that parameter counts differ by implementation/counting scope.

### 10. Prefer Primary Sources In Research Docs

The SAM research doc is useful, but some source links are secondary. Since SAM 3 and
SAM 2.1 official docs now exist, the durable research doc should cite primary sources
for model capabilities, prompt types, checkpoint access, license, and install
requirements.

Recommended primary sources:

- Meta SAM 3 GitHub: https://github.com/facebookresearch/sam3
- SAM 3 arXiv: https://arxiv.org/abs/2511.16719
- Ultralytics SAM 3 docs: https://docs.ultralytics.com/models/sam-3
- Meta SAM 2 GitHub: https://github.com/facebookresearch/sam2

### 11. Cleanup Plan Should Keep Measurement Tools Until SAM Is Proven

The roadmap proposes removing or parking anomalib/PatchCore, variant/registry/compare,
and temporal linking after SAM is proven. Removing dead primary-path code is good,
but the evaluation/reporting tools still have value during rollout:

- `compare` and metrics can quantify FP/frame before/after SAM.
- Anomalib export may remain useful for external experiments on cleaned panel crops.
- Presets/variant machinery can compare SAM prompt modes if kept small.

Recommendation: split cleanup into "remove primary-path dead code" and "retain
evaluation/debug tools until full-corpus SAM metrics are accepted."

## External Source Notes

- Meta SAM 3 official repo says SAM 3 supports text and visual prompts and can segment
  all instances of an open-vocabulary concept; checkpoints require Hugging Face
  access; project license is SAM License.
- Ultralytics SAM 3 docs show `SAM3SemanticPredictor` examples using `sam3.pt` with
  text prompts and image exemplars, and explicitly distinguish concept segmentation
  from SAM2-style visual prompting.
- Meta SAM 2 official repo documents the SAM 2.1 checkpoint release and image
  prediction API based on interactive prompting.
- CVPR RGB-T registration work highlights multi-view parallax as a real problem
  and explains that homography-style alignment is reliable when capture geometry
  makes the modalities effectively parallax-free or planar.

## Second-Opinion Review (Opus, 2026-07-03)

I re-verified every finding against current code and docs. Verdict up front: this is
a strong, accurate review. Every code-level claim checks out (`segment.py:363-375`
full-frame fallback; `register.py:188-195` flagged scale-only `H`; `cli.py:410` `run`
skips register while `cli.py:868` demo emits it; schema enum `["intensity_band",
"geometric"]`; `registry.py` `sam` stub `implemented=False`; ADR-0009 §5 loud-skip
rule). No finding is wrong. My notes below are (a) sharpen priority, (b) one place I'd
push harder, and (c) gaps I think are missing.

### Agreements / priority tweaks

- **Findings 1, 3, 4, 6 are the real gates** — agree these block the next slice. Of
  these, **F4 is the single most important thing in the document** and F3 is the
  cheapest high-value fix. F1/F6 are bookkeeping that prevents misrouting the next
  AFK slice; do them but they're not where the risk lives.
- **F3 nuance:** this is *not a bug in current code* — it's the ADR-0002 behaviour
  that ADR-0009 §5 explicitly amends but the slice hasn't landed. The review says as
  much, but I'd sharpen the framing: the danger is purely ordering. If the SAM/register
  slices land *before* the loud-skip slice, the fallback branch stays reachable and a
  SAM/registration miss silently re-enters full-frame scoring. So **loud-skip should
  ship first**, before any SAM mask can reach `score_frame`. Sequence it ahead of F6.
- **F5:** agree, and the cleanest enforcement is a type/contract one — the future SAM
  segmenter should refuse a `RegistrationResult` with `converged=False` at the call
  boundary (raise or return a skip record), not merely "prefer not to." Make the unsafe
  path unrepresentable rather than discouraged.
- **F11:** strongly agree. Do not delete `compare`/`metrics` before the full-corpus
  SAM run — they are the *only* way to produce the "~22 FP/frame → N FP/frame" number
  that proves the redesign worked. Deleting them first would leave the win unmeasured.

### Where I'd push harder than the review does

**F4 undersells the core geometric risk.** The review treats "single `H` may be valid
for one depth band and wrong for another" as one bullet inside a threshold list. That
bullet *is the whole ballgame* and deserves to be its own gate question. A homography
is exact only for (a) a planar scene or (b) a zero-baseline (co-located) camera pair.
The rig has two physically separated sensors (RGB 1920×1080, thermal 640×512), so there
*is* a baseline, and at close ground-oblique range the induced parallax scales as
baseline/depth. Panels in the near row vs the far row sit at materially different
depths → a single global `H` cannot align both unless the baseline is small relative to
scene depth. ADR-0009 §2 assumes "estimate once and reuse"; Q2 must therefore *prove
the reuse assumption*, not just measure per-frame reprojection error. Concretely, I'd
add to the Q2 artifact:

- Report reprojection error **stratified by depth band / panel row**, not just a global
  mean/max. A global mean of 2px can hide 8px in the far row.
- The go/no-go is: *is one `H` good enough across all depth bands present in a frame?*
  If not, the honest outcomes are per-row `H`, depth-aware warp, or (ADR-0009's stated
  fallback) segment on thermal directly. Decide the branch explicitly at the gate.

**Tie the error threshold to the inset margin, not an absolute 5px.** The pipeline warps
the *inset* panel interior (frame/mullion stripped per ADR-0008 primitives) and gates
scoring there. So the tolerance that matters is: does reprojection error stay smaller
than the inset band width? A 5px error is harmless if the inset is 15px and fatal if the
inset is 3px. I'd express the Q2 pass criterion as `max_reproj_error_px < inset_margin_px`
(with margin), which makes the number principled instead of arbitrary.

### Missing findings

- **M1 — RGB/thermal temporal sync is an unlisted registration confound.** The corpus
  is "paired at the same timestamp," but if the drone is moving and the two sensors
  don't expose simultaneously, even a small time offset produces apparent misalignment
  that is *indistinguishable from parallax at the gate* and *not fixable by any `H`*.
  Before blaming geometry for a bad Q2 result, confirm the RGB/thermal capture is
  hardware-synced (or bounded offset). Add this to the Q2 investigation checklist.
- **M2 — Q1 has no machine-readable artifact, unlike Q2.** F4 rightly demands a JSON
  gate artifact for registration, but the SAM-isolation gate (Q1) is still "clean masks,
  stable across frames" — the same eyeballing problem the review criticised for Q2.
  Give Q1 a symmetric artifact: per-frame `mask_count`, area-fraction distribution,
  `%` masks passing quad/aspect plausibility, and IoU to hand-marked panels on the 5
  frames. Otherwise the prompt A/B (F7) has nothing objective to rank on.
- **M3 — SAM changes the segment *contract*, not just the config (extends F6).** F6
  treats this as a schema/backend-list question, but it's deeper: SAM emits a *list of
  per-instance masks with scores*, whereas `SegmentationResult` today is a single fused
  binary mask whose `confidence = module_mask.sum()/valid_px` drives the degraded
  trigger. That confidence scalar is meaningless for SAM, and OR-fusion of backends
  doesn't map onto per-instance output. So the "single primary backend, no fusion"
  recommendation in F6 isn't just safer — it's structurally required, and the degraded
  trigger has to be redefined (e.g. "zero accepted instances" → skip) rather than a
  confidence threshold. Worth calling out so the backend slice doesn't try to shoehorn
  SAM into the existing fused-mask shape.
- **M4 — No stated fallback if Q2 fails outright.** ADR-0009 lists "segment on thermal"
  as the registration-failure fallback, but that path is exactly the classical path the
  redesign just declared unfit (~22 FP/frame). If Q2 fails and thermal-SAM is the only
  fallback, the project has no viable path. The plan should name what "Q2 fails" routes
  to *before* running the gate — e.g. per-row `H`, a coarse manual 4-corner click per
  track (the `correspondences` path already exists in `register.py`), or accepting a
  looser interior with a larger inset. Don't discover this at the gate.

### Net

The review's direction and priorities are right; nothing needs to be walked back. My
one substantive disagreement with emphasis is that F4 should be split so the "single
global `H` across depth bands" question is a first-class gate, not a sub-bullet — that
is the approach-killer, more than SAM prompt selection or any doc drift. Fold M1–M4 in
and this is a complete pre-implementation gate spec.

## Recommended Immediate Action

1. Update `roadmap.md` so the next slice is not misrouted: register build shipped,
   RGB pairing hardening shipped, Q2 HITL gate pending.
2. Before building SAM backend, define the Q2 registration gate artifact and thresholds.
3. Before allowing SAM scoring, change primary degraded behavior from full-frame
   fallback to loud skip/flag.
4. Add `segment.sam` config/schema before writing the backend, including prompt mode,
   model path, device, thresholds, and failure policy.

Docs impact: `roadmap.md`, `docs/pipeline-steps.md`, `docs/design/pipeline-architecture.md`,
`docs/research/sam-rgb-segmentation.md`, and likely `docs/requirements/thermal-anomaly-detector.md`
after the degraded-mode contract is implemented.

## Roadmap Reconciliation After Follow-Up

This section reconciles the findings above against the current `roadmap.md` and code
state after the roadmap was updated. Use this as the handoff section for deciding
what still needs implementation versus what only needs review-doc/doc cleanup.

| Review finding | Current state | Implementation impact |
|---|---|---|
| #1 Roadmap stale for register/RGB pairing | Already fixed in `roadmap.md`: register AFK build and RGB pairing hardening are now marked `[x]` | No implementation change needed |
| #2 `run` does not execute `register` | Still true: `pipeline-demo` emits register; production `run` still calls `segment_frame(pre, config)` directly | No rollback. Either document as gate-only for now or integrate register into production when SAM consumes it |
| #3 degraded mode still full-frame scores | Still true and intentionally listed as remaining work | Forward implementation needed before SAM scoring; not a rollback |
| #4 Q2 gate lacks harness/thresholds | Roadmap now has this as explicit remaining work | Current implementation can stay; next work should add the gate artifact/harness |
| #5 scale-only `H` fallback unsafe if consumed | Roadmap now says SAM must require converged/acceptable registration and never consume scale-only `H` | Current register implementation is okay for demo visualization; future SAM path must guard against fallback consumption |
| #6 SAM config/schema missing | Still true and now listed as a precondition in roadmap | Forward implementation needed before SAM backend |
| #7 prompt A/B needs normalized contract | Roadmap + design §1 `segment` + ADR-0009 Q1 gate now define the normalized per-module output contract | No current rollback; affects SAM backend design |
| #8 `pipeline-steps.md` contradictions | **Fixed:** canonical order now shows current-run vs SAM-target; "Detection never requires segmentation" marked historical/classical-only | Documentation done |
| #9/#10 source/model caveats | **Fixed:** design table carries the 473.6M/848M source caveat; research doc has a primary-source (Meta/Ultralytics/arXiv) block | Documentation done |
| #11 cleanup too aggressive | Roadmap now splits primary-path cleanup from retained evaluation/debug tools | No implementation change needed |

Conclusion: this review document does **not** require rolling back current
implementation. The existing register and RGB-pairing implementations are okay to
stay. Documentation drift (#1, #8, #9, #10, #11) is now reconciled across
`roadmap.md`, `activeContext.md`, `docs/pipeline-steps.md`,
`docs/design/pipeline-architecture.md`, ADR-0009, and
`docs/research/sam-rgb-segmentation.md`. The only remaining work is forward
**code** work, already sequenced on the roadmap: loud degraded-mode behavior (must
precede SAM scoring), `segment.sam` config/schema, the Q2 registration harness, and
later production register/SAM integration. No additional work is discovered by this
reconciliation beyond those roadmap items.

Follow-up verification:

```bash
.venv/bin/pytest -q tests/test_loader.py tests/test_register.py tests/test_segment.py
```

Result: `15 passed in 2.54s`.
