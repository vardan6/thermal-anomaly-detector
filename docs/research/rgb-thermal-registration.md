# Research — RGB/Thermal Registration for Oblique PV Panels

> Research note captured 2026-07-03 after inspecting failed RGB-to-thermal edge
> overlays. Decision boundaries live in `docs/adr/0002-decision-log.md`
> (ADR-0009/ADR-0010); architecture lives in
> `docs/design/pipeline-architecture.md` §1 `register`; SAM segmentation rationale
> lives in `sam-rgb-segmentation.md`.

## Problem

The SAM-on-RGB path depends on transferring RGB-space panel masks into thermal
coordinates. The current automatic `ecc_edges` registration can report convergence
while the visual overlay still shows large geometric drift: panel edges, cell-grid
lines, and row geometry do not coincide between thermal edges and warped RGB edges.

This matters because mask transfer is **binary gating** for anomaly scoring. If the
warp is wrong, scoring can include gaps, grass, sky, frame rails, or miss the actual
cell interior — the exact failure that produced ~22 false positives/frame in the
classical path.

## The one physical fact that reframes everything

A homography is **exact** between two images of a **single plane**, no matter how far
apart the two cameras are. It is *also* exact for any scene when the two cameras have
**zero baseline** (pure rotation). Error appears only when **both** conditions fail:
nonzero baseline **and** multiple scene depths.

PV panel *surfaces are planar*. So the useful way to think about this rig is not "one
global warp vs. per-depth-band warps"; it is:

> **How many distinct planes do the panel surfaces occupy, and is the homography fit
> to those surfaces (not to the ground, grass, or posts)?**

Consequences that the rest of this note builds on:

- If the array were one flat, single-tilt plane, **a single homography fit to panel
  corners would be near-exact** for exactly the pixels we gate — parallax within a
  plane is fully absorbed by `H`. The near-term outlook is therefore more optimistic
  than "one global H is fragile" suggests, *provided the correspondences sit on the
  panel faces*.
- Real ground-oblique rows on sloped terrain occupy **several planes** (different tilt
  / height per row). That is where a single `H` leaks — **between** planes, stratified
  by depth. This is what "per-depth-band" actually fixes: it is a **piecewise-planar**
  approximation, one `H` per plane band. Discrete near/mid/far bands are just the
  *crudest* piecewise-planar model; §"Decision" gives the better semantic-piecewise and
  spatially-varying generalizations.
- Points on the ground/vegetation are the wrong thing to fit. A global least-squares
  `H` that includes ground points is biased away from the surface we care about.

This planarity argument is not just ours: a 2025 dual-sensor UAV RGB-thermal fusion
study states explicitly that "the inherent planarity of solar panels helps to minimise
parallax errors and thus improves the robustness of the homography-based alignment"
(Applied Sciences 15(19):10491). So a panel-face-fit `H` starting *stronger* than
generic RGB-T experience predicts is an externally corroborated expectation, not
optimism.

## Rig reality (confirmed from requirements/design/ADR-0009)

- **Moving rig** — detections are associated across a ~0.2 s *moving* sequence
  (`pipeline-architecture.md` §Track). Motion during capture is real.
- **Two physically separated sensors** on a fixed rig (RGB 1920×1080, thermal
  640×512, different FOV) → **nonzero baseline → depth-dependent parallax**.
- **Ground-oblique trapezoids** on terrain → **multiple panel planes**, not one.
- **Non-radiometric 8-bit thermal**, evening → low, noisy thermal structure; raw
  cross-modal intensity correlation is unreliable.

Both parallax **and** capture-timing offset are therefore live error sources here.
This is not a "tune Canny" situation.

## Diagnose before you choose a model: read the residual field

The document this supersedes listed four causes (optimizer, distortion, parallax,
timing) but gave no way to tell them apart. The decisive tool is cheap: fit **any**
`H` to hand-clicked panel-face correspondences, then **look at the per-point residual
vector field** (`thermal_projected − thermal_clicked`). The *pattern* names the cause
and picks the fix:

| Residual pattern (after correspondence fit) | Dominant cause | Correct fix |
|---|---|---|
| Small and **random** (no spatial structure) | Model is adequate; earlier ECC just landed poorly | Keep `H`; if only ECC failed, seed ECC from `H` or accept `H` directly |
| Grows toward **image corners / edges**, radially | Lens distortion (`H` can't model it) | **Undistort first**, then refit `H` |
| Stratified by **row / depth** (near ok, far bad or vice-versa) | Baseline parallax across multiple panel planes | **Semantic/piecewise `H`** (see Decision) |
| Near-uniform **shift or rotation** across the whole frame, ~depth-independent | Capture-time offset with **rotation-dominated** ego-motion | Fix sync / reject frame — *no spatial warp corrects this* |
| Depth-dependent shift that **looks like parallax but scales with capture gap** | Capture-time offset with **translation-dominated** ego-motion (confounded with true parallax) | Measure Δt and ego-motion directly (IMU/flow); cannot be separated from parallax by the warp alone |
| Structured **within a single panel** (bows, twists) | Very close range + strong per-panel depth, or bad points | Per-panel `H` or dense/local warp (last resort) |

This turns "the overlay looks wrong" into "the residual field says X, so do Y." It
also means **the first implementation step is not a new model — it is clicking a few
correspondences so the residual field exists to read.**

The current `register.py` already stratifies reprojection error into near/mid/far by
thermal image row (upper rows = farther) — that is the parallax row of this table,
already instrumented. It does **not** yet expose the *direction* of the residual, only
its magnitude; adding the mean residual **vector** per band would make the timing and
distortion rows readable too, and is a cheap, high-value addition.

## Timing is a precondition, not a warp option

On a moving rig an unsynchronized RGB/thermal pair produces a misalignment that
*mimics parallax* but that **no** spatial model — global `H`, per-band, undistort, or
full stereo — can remove. So sync must be checked **before** any warp is trusted:

1. Require matching timestamps or a bounded, known capture offset per pair.
2. Estimate rig motion over that offset (IMU/GPS if available, else feature flow).
3. If motion × offset projects to more than a fraction of `face_inset_px` in thermal
   space, the pair is **not registrable by geometry** → loud-skip, regardless of how
   good `H` looks. A good-looking `H` on a time-skewed pair is a *false pass*.

This belongs at the top of the Q2 gate, ahead of the reprojection check.

## SAM closes the registration loop too (not just Q1)

The prior note framed SAM as "helps segmentation, does nothing for registration."
That undersells it. SAM's RGB output *is* the structure needed to **auto-register**:

- SAM yields clean per-module **polygons** in RGB → their **corners / cell-grid
  intersections** are candidate correspondence points, no human clicking.
- Panel **frames are often thermally distinct** (frame/mullion vs. cell interior differ
  in emissivity/temperature), so the same corners may be detectable in thermal —
  **verify on a real evening non-radiometric frame before betting on it** (see Open
  Validations); it is plausible, not confirmed for this corpus.
- Panels form a **regular grid**; matching the **lattice / line structure** (or
  vanishing points of the row direction) is far more robust than point features on a
  repetitive, low-texture, cross-modal scene — and much more robust than raw-edge ECC.

So the strongest **automatic image-only** estimator for this project is not generic
cross-modal ECC — it is **SAM-panel-corner / grid-lattice matching**: use SAM's own
masks as the correspondence source, fit `H` (or piecewise `H`) to matched panel
corners, then gate with the residual field above. This is not speculation: a 2024
method (arXiv 2406.19922) does exactly this — segment with SAM, partition the matches
into subsets by energy optimization, fit **one homography per semantic region**, and
assign each region the homography with lowest photometric error. It beats both a single
`H` and APAP's smooth spatially-varying warp on large parallax, precisely because our
scene has **abrupt** depth steps between rows (gaps) that a smooth warp over-blurs. It
should still be treated as a *proposed* transform that must pass the same Q2 gate — but
it can propose without a human in the loop.

What SAM still does **not** fix: lens distortion, physical baseline/parallax,
row-dependent depth error, and capture-time offset. Those remain the geometry
problem. SAM makes both the masks *and* the correspondences better and more automatic;
it does not remove the need for a validated RGB→thermal transform.

(Related: multimodal SAM variants such as MM-SAM adapt SAM to thermal/RGB suites but
still assume aligned/calibrated data for fusion — not a substitute for validating the
geometry.)

## Target and gate

**Trusted panel-interior transfer from RGB to thermal:** RGB/SAM provides clean
per-module masks; registration maps them into thermal with error small enough that the
warped **inset cell interior** (not the outer frame) still covers the same physical
cells; the thermal scorer runs only inside trusted interiors; anything without a
trusted transform is loudly skipped, never silently scored full-frame.

The pass/fail criterion is tied to the inset, because the inset margin **is the error
budget**:

```text
Q2 gate, per consumed depth/plane band, in order:
  0. capture offset within bound AND motion×offset ≪ face_inset_px   (timing precond.)
  1. correspondences present (≥8 global, or ≥4 per populated band)
  2. RANSAC inlier count recorded
  3. mean AND max reproj error recorded, globally and by band
  4. max_reproj_error_px < segment.module_geometry.face_inset_px
  5. residual field has no systematic structure (else route to the fix table above)
  6. SAM mask transfer consumes ONLY trusted converged transforms
```

The current default inset is small (`2.0px`), so visible row drift already fails —
correct. Raising the inset can be a *mitigation* but must never be used to hide a warp
whose residual was never measured. The overlay (warped panel frames + cell-grid mostly
coincident) is a *secondary* human check — the gate JSON is the source of truth, not
the picture.

## Automatic runtime pipeline

```text
paired RGB + thermal
  -> [timing precondition] reject time-skewed pairs
  -> segment panels/modules on RGB (SAM 3)
  -> estimate/load RGB->thermal transform:
       cached calibration  OR  cached clicked correspondences  OR
       SAM-corner / grid-lattice auto-match (proposal)
  -> Q2 gate (residual field + inset budget, per plane band)
  -> warp masks only for bands with a trusted transform
  -> score thermal anomalies only inside trusted warped interiors
  -> loud-skip / flag every untrusted frame, band, or module
```

"Automatic at runtime" is compatible with setup data: calibration or clicked
correspondences are *one-time* artifacts; per-frame transfer is then automatic.

## Decision: one ladder, ranked

The options collapse to a single ordered ladder. Climb only when the rung below
*fails its measured gate* — not preemptively.

| # | Option | Accuracy ceiling | Setup cost | When it is the right rung |
|---|---|---:|---:|---|
| 0 | **Timing precondition** | — | Low | Always first; a moving rig can invalidate everything downstream |
| 1 | Global `H` from panel-face correspondences (or SAM corners) | Med–High* | Low | **First move.** *High if panels are ~coplanar; this is the near-exact case |
| 2 | Undistort → refit `H` | High | Med | Only if residuals grow toward image corners |
| 3 | Per-plane (discrete near/mid/far band) `H` | High | Med | Simplest piecewise fix if residuals stratify by row/depth |
| 3b | **SAM-guided semantic multi-homography** (one `H` per SAM region, lowest-photometric-error assignment; arXiv 2406.19922) | High | Med | **Preferred fallback here** — reuses SAM masks, handles the abrupt row-to-row depth steps that defeat both a single `H` and smooth APAP |
| 3c | APAP / Moving-DLT spatially-varying warp | High | Med | Alternative to 3b when depth varies *smoothly*; degrades gracefully to global `H` as baseline→0 (TPAMI 2014). Weaker than 3b for our discrete rows |
| 4 | Per-panel / local non-rigid `H` (TPS) | High | High | Only if within-panel residual structure remains |
| 5 | Calibrated depth-aware stereo | Highest | High | Long-term automation ceiling; needs a thermal-visible calibration target |
| — | Learned cross-modal matching (XoFTR, deep homography) | Varies | Med (eval) | Research proposal mechanism only; must pass the same Q2 gate |
| — | Parallax-minimized capture (beam-splitter, sync, near-nadir) | Highest at capture | Hardware | Future acquisition advice; does not fix existing data |
| — | Tune `ecc_edges` thresholds | Low | Low | Only after correspondences exist and the residual field shows a mere optimizer miss |

\* The key correction vs. the earlier note: rung 1 is not inherently "medium and
fragile." Fit to panel faces on a near-coplanar array, it can be the answer. Measure
the residual field before assuming you need a piecewise model.

**On the learned rung (concrete numbers, why it stays a proposal):** even the current
cross-modal SOTA, XoFTR, reports only **~22% AUC@5°** on its own thermal-visible
benchmark (METU-VisTIR) — an order of magnitude above LoFTR's 2.6%, but still far from
per-frame reliability. That gap is the reason learned matching earns a place as an
*estimator that must pass the Q2 gate*, never as the acceptance criterion itself.

## Config contracts (existing + proposed)

Existing (`register.py`): `method = "correspondences"` — direct `findHomography` over
hand-supplied pairs — and `method = "ecc_edges"`. Use **8–12** panel-face points per
validation frame (frame corners, grid intersections, rail intersections visible in
both modalities), distributed near/mid/far and left/right. Fit with RANSAC; record
inliers, mean/max reproj error, and per-band error.

Proposed fallback mode for rung 3:

```json
{
  "register": {
    "method": "depth_band_correspondences",
    "depth_bands": {
      "far":  [[rgb_x, rgb_y, thermal_x, thermal_y]],
      "mid":  [[rgb_x, rgb_y, thermal_x, thermal_y]],
      "near": [[rgb_x, rgb_y, thermal_x, thermal_y]]
    }
  }
}
```

Runtime: fit one RANSAC `H` per populated band; assign each RGB mask to a band by its
projected vertical position; warp with that band's `H`; emit per-band metrics and the
selected band per module; loud-skip masks whose band has no trusted transform.

Optional calibration hardening (rung 2/5): RGB + thermal camera matrix, distortion
coefficients, source size, optional new/rectification matrix; undistort before
estimating/applying `H`; store calibration version/hash in gate artifacts.

## Repository state

- `registration_gate_artifact()` already has the right shape (readiness, threshold
  comparison, depth-band metrics) — it just needs correspondences to become non-trivial.
- `require_converged_h()` correctly blocks the non-converged scale-only fallback from
  mask transfer, **but `converged=True` from ECC is not acceptance** (Finding 1).
- Depth-band stratification exists (near/mid/far by thermal row) and now reports both
  error *magnitude* and *direction* — the mean residual **vector** per band (plus the
  global residual vector, timing status, and RANSAC inlier count) is emitted by
  `registration_gate_artifact()` (A2a, done), so the timing/distortion rows of the
  diagnostic table are readable once real correspondences exist.
- Default config (`ecc_edges`, empty `correspondences`) cannot prove Q2 readiness;
  regenerate the Q2 gate after adding correspondences.

## Immediate plan

1. **Timing check first.** Confirm each of the 5 A2 validation frames has a matching
   timestamp / bounded offset; drop or flag any that don't.
2. **Click 8–12 panel-face correspondences** per frame (or auto-match SAM corners) and
   fit the existing `correspondences` homography.
3. **Read the residual field** (magnitude + direction by band) and emit the Q2 gate.
4. **Accept global `H`** only if timing passes, every populated band passes
   `max_reproj_error_px < face_inset_px`, and residuals show no systematic structure.
5. **On structured residuals, route by the diagnostic table**, not by trial and error:
   corner-radial → undistort; row-stratified → SAM-guided semantic multi-homography
   (or the discrete `depth_band_correspondences` special case); global
   shift/rotation → sync problem, not a warp problem.
6. Only after Q2 passes, rerun the SAM-on-RGB **Q1** mask-quality gate.
7. Treat calibrated depth-aware stereo as the long-term automation ceiling; treat
   learned matching as a proposal mechanism, never as the acceptance criterion.

**Bottom line:** the highest-quality solution remains calibration-based depth-aware
registration, but the best *next* action is not a new model — it is producing the
correspondence residual field and letting its structure choose the rung. For a
near-coplanar array a single panel-face `H` may already pass; for multi-plane rows the
measured fallback is SAM-guided semantic multi-homography; timing must be excluded
first because a moving rig can make every warp a false pass.

## Open validations (claims that must be checked on real data, not assumed)

These are the statements in this note that are *reasoned or literature-backed* but not
yet confirmed on this specific corpus. Each has a cheap check:

1. **Panel frames are thermally distinct enough to detect corners in thermal.** Needed
   for fully-automatic SAM-corner matching. Check: overlay one evening non-radiometric
   frame; look for frame/mullion contrast. If absent, the auto-match path needs clicked
   correspondences or the RGB-only grid-lattice prior instead.
2. **The array is near-coplanar (few planes).** Determines whether rung 1 suffices.
   Check: fit one panel-face `H`, read the residual field; count distinct plane bands.
3. **Capture offset is small and rotation is not dominant.** Determines whether timing
   is a non-issue or a hard blocker. Check: timestamps + IMU/flow over Δt.
4. **`face_inset_px = 2.0` is the right error budget.** If it is too tight for any
   achievable warp, the honest fix is a larger inset *with the residual measured*, not a
   hidden bad warp.

Verified externally (not project-specific): plane-induced homography exactness
(Hartley–Zisserman); PV planarity reduces parallax (Appl. Sci. 15(19):10491);
SAM-guided multi-homography beats single-`H`/APAP on abrupt parallax (arXiv 2406.19922);
cross-modal matching SOTA is still weak per-frame (XoFTR ~22% AUC@5°, arXiv 2404.09692).

## Sources

- Zaragoza et al., "As-Projective-As-Possible Image Stitching with Moving DLT",
  TPAMI 2014 — spatially-varying warp that reduces to a global homography as
  translation→0 and adapts as parallax grows:
  https://cs.adelaide.edu.au/~tjchin/apap/files/tpami_mdlt_lowres.pdf
- "Parallax-tolerant Image Stitching via Segmentation-guided Multi-homography
  Warping", arXiv 2406.19922 — SAM-segmented regions each get their own homography
  (lowest-photometric-error assignment); beats single-`H` and APAP on abrupt parallax:
  https://arxiv.org/html/2406.19922v1
- "High-Resolution 3D Thermal Mapping: From Dual-Sensor Calibration to Thermally
  Enriched Point Clouds", Applied Sciences 15(19):10491, 2025 — UAV RGB-thermal
  calibration + undistort + cross-spectral matching + homography; states PV panel
  planarity minimises parallax and improves homography robustness:
  https://www.mdpi.com/2076-3417/15/19/10491
- Tuzcuoğlu et al., "XoFTR: Cross-modal Feature Matching Transformer", CVPR IMW 2024 —
  thermal↔visible matcher; ~22% AUC@5° on METU-VisTIR vs LoFTR 2.6% (still far from
  per-frame reliability):
  https://arxiv.org/abs/2404.09692
- OpenCV camera calibration and 3D reconstruction docs — intrinsics, distortion,
  extrinsics, rectification, undistort/rectify maps:
  https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- OpenCV ECC docs — `findTransformECC` estimates an area-based warp and needs a
  roughly aligned initialization:
  https://docs.opencv.org/4.x/dc/d6b/group__video__track.html
- Loveday and Breckon, "On the Impact of Parallax Free Colour and Infrared Image
  Co-Registration…", CVPR Workshops 2018 — side-by-side RGB-T setups have
  depth-varying parallax error; beam-splitter hardware yields parallax-free imagery:
  https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w21/Loveday_On_the_Impact_CVPR_2018_paper.pdf
- "Registration of close-range, multi-lens multispectral imagery by retrieving the
  scene 3D structure" — close-range multispectral registration with strong parallax via
  stereo calibration and disparity/3D structure:
  https://www.sciencedirect.com/science/article/pii/S0924271625002229
- "A Two-Stage Registration Strategy for Thermal-Visible Images in Substations",
  Applied Sciences 2024 — coarse-to-fine thermal-visible registration for difficult
  power-infrastructure scenes:
  https://www.mdpi.com/2076-3417/14/3/1158
- "Comprehensive Evaluation of Multispectral Image Registration Strategies in
  Heterogenous Agriculture Environment", Journal of Imaging 2024 — compares homography,
  binary-mask, and masked-pixel registration for close-range multispectral imagery:
  https://www.mdpi.com/2313-433X/10/3/61
- Marker-based extrinsic calibration for thermal-RGB camera pairs, ISARC 2023 —
  practical calibration-board considerations for rigidly fixed RGB-thermal cameras:
  https://www.iaarc.org/publications/fulltext/064_ISARC%202023_Paper_171.pdf
- "Thermal and Visible Image Registration Using Deep Homography" — supervised /
  unsupervised deep homography for small-baseline thermal-visible registration:
  https://easychair.org/publications/preprint/n32K
- "Deep Unsupervised Homography Estimation for Single-Resolution Infrared and Visible
  Images", Electronics 2024 — GNN homography estimation for cross-modal images:
  https://www.mdpi.com/2079-9292/13/21/4173
- XoFTR — cross-modal feature matching transformer for thermal infrared and visible
  images:
  https://www.semanticscholar.org/paper/XoFTR%3A-Cross-modal-Feature-Matching-Transformer-Tuzcuoglu-K%C3%B6ksal/854909f1073f73a6669b2b852e92d3cee2200249
- "A method for infrared and visible image registration and fusion using local
  aberration-aware displacement estimation" — non-rigid/local displacement refinement:
  https://www.sciencedirect.com/science/article/abs/pii/S1566253525009868
- Meta SAM 3 announcement — detects, segments, tracks visual concepts from text,
  exemplar, and visual prompts:
  https://ai.meta.com/blog/segment-anything-model-3/
- Meta SAM 3 research page — promptable concept segmentation, SA-Co benchmark:
  https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- Ultralytics SAM 3 docs — text/exemplar prompt support and all-instance concept
  segmentation interface:
  https://docs.ultralytics.com/models/sam-3
- MM-SAM, "Segment Anything with Multiple Modalities" — adapts SAM to non-RGB/multimodal
  suites, still treats calibration/alignment as a data challenge:
  https://arxiv.org/html/2408.09085v1
- SAM2-driven RGB-T annotation pipeline — notes SAM-based RGB mask transfer still needs
  robust cross-modal alignment and quality control:
  https://www.preprints.org/manuscript/202601.0365
</content>
</invoke>
