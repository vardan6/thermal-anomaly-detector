# Anomaly Taxonomy — Current Data

> Tier classification for all anomaly types mentioned in this project. This is the
> **preferred, most-recent** source for what anomalies exist and which methods fit
> them a-priori. See [`README.md`](README.md) for how the research docs relate.
> Source images: `input/Untitled.png` (single arrow) and `input/Screenshot 2026-06-23 231333.png` (~11 arrows).
> Detailed arrow-image analysis: §"Evidence: visual analysis of the arrow-marked
> images" below (extracted from the archived ChatGPT dump
> `../archive/thermal-anomaly-detection-strategy-chatgpt.md`).
> Full RaptorMaps / IEC vocabulary: `anomaly-detection-method-survey.md` §4.

> **⚠️ A-priori vs. empirical — read before trusting the method ratings.** The
> `Best`/`Strong`/`Useful` suitability ratings and the priority ranking in this
> file are **a-priori expectations** (from research + the ChatGPT dump), *not*
> measured results. The (unreviewed) bakeoff in
> [`algorithm-bakeoff-runbook-recommendations.md`](algorithm-bakeoff-runbook-recommendations.md)
> currently **contradicts several of them on this corpus**: it recommends
> **dropping `white_tophat`, `otsu`, and `patchcore`**, keeping only `zscore`, and
> **investigating `cell_grid`**. Those numbers are generated but **not yet manually
> reviewed**, so neither side is settled — treat any high rating here for
> top-hat / Otsu / PatchCore as **disputed, pending review**.

## Tier definitions

| Tier | Meaning |
|---|---|
| **Confirmed** | Observed in user-marked arrow images and described in project analysis |
| **Likely** | Conditions exist in current data; pipeline designed to catch them; not arrow-confirmed |
| **Theoretical** | Requires different capture (radiometric °C, daytime/IEC-compliant, better resolution); kept as `maps_to` vocabulary only |

## Suitability ratings

| Rating | Meaning |
|---|---|
| **Best** | Primary detector or most anomaly-specific method for this pattern |
| **Strong** | Very suitable secondary detector or confirmation method |
| **Useful** | Helpful support / fallback / confirmation, but not the first-line fit |
| **Low** | Weak fit for first-line detection |

---

## Anomaly type table

| Tier | Anomaly type | Thermal appearance | Extent bucket | Best method | 2nd method | 3rd method | Evidence / source |
|---|---|---|---|---|---|---|---|
| **Confirmed** | Irregular surface object (dirt / dropping / foreign object) | Small–medium irregular bright blob on cell face; non-rectangular, sharp edges; clearly hotter than surroundings | `hot-spot` | **White top-hat morphology** (`Best`) — strongest fit for small irregular bright blobs with sharp local contrast | **Local robust z-score (median/MAD)** (`Strong`) — flags hot deviation against nearby panel background | **RGB fusion / visible confirmation** (`Strong`) — helps separate contamination from artifacts or hardware | Arrow-marked — `Untitled.png` (single arrow); `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Arrow-marked image 1 |
| **Confirmed** | Small fuzzy hot spot | Compact bright point with soft edges; ~1 cell wide or smaller; modest ΔT | `hot-spot` | **Local robust z-score (median/MAD)** (`Best`) — best current detector for small faint local hot anomalies | **White top-hat morphology** (`Strong`) — good for compact bright spots that still retain local contrast | **PatchCore-style memory bank** (`Useful`) — can surface unusual local patches but is less direct than z-score | Arrow-marked — `Screenshot 2026-06-23` (many arrows); `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Arrow-marked image 2; ADR-0003 |
| **Confirmed** | Mild warm cell (blurry rectangular zone) | Slightly brighter area roughly cell-shaped; blurry edges; very low ΔT — only visible with local normalization / CLAHE | `diffuse-patch` | **Panel-local z-score** (`Best`) — best available method for weak warm cells visible only relative to neighbours | **Per-region Otsu inside module** (`Strong`) — adaptive thresholding when the cell is locally separable | **Cell-grid scoring / cell-temperature comparison** (`Best`) — now implemented as the strongest anomaly-specific fit for this pattern | Arrow-marked — `Screenshot 2026-06-23` (many arrows across cells); ADR-0003; requirements §"What an anomaly is here" |
| **Likely** | Multi-cell warm cluster | 2–4 adjacent cells simultaneously warmer than their neighbours; may form a block or row | `multi-hotspot` | **Cell-grid aggregation / cell-temperature matrix** (`Best`) — strongest fit for structured adjacent warm cells | **Panel-local z-score** (`Strong`) — surfaces the cluster as a warmer local region | **PatchCore-style memory bank** (`Useful`) — may detect unusual grouped texture/temperature structure | Implied by multi-arrow screenshot; `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Branch B; pipeline `multi-hotspot` bucket exists |
| **Likely** | Larger diffuse warm patch | Broader cloudy area larger than one cell; soft edges; could be multi-cell heating or early delamination-like effect | `diffuse-patch` | **Panel-local z-score on normalized / CLAHE signal** (`Best`) — best current detector for broad weak heating relative to local context | **Per-region Otsu** (`Strong`) — can isolate larger warm regions if contrast is sufficient | **PatchCore-style memory bank** (`Strong`) — good for unusual diffuse texture where rule-based shape is weak | `../archive/thermal-anomaly-detection-strategy-chatgpt.md` Anomaly Type Table "delamination-like"; larger-scale variant of mild warm cell |
| **Likely (ambiguous)** | Hardware / connector blobs on rail | Small discrete bright blobs along central mounting rail, not on cell face; could be cable connectors rather than faults | `hot-spot` (off-panel) | **Panel segmentation + panel gating** (`Best`) — best rejection path because the blobs are off-cell / off-panel | **Border / rail suppression rules** (`Strong`) — repeated rail-like geometry is suppressible structurally | **RGB fusion** (`Strong`) — helps confirm hardware rather than laminate anomaly | `../init-research/FINDINGS.md` §5 "A lead to chase"; frame `…182703_589`; not user-confirmed as fault |
| **Theoretical** | ~1/3-module hot band (bypass-diode) | Rectangular strip covering ~1/3 of a module uniformly warmer; structured, not blob-shaped | `partial-band` | **Row / column / third-panel comparison** (`Best` if added) — strongest fit for structured substring-scale heating | **Region / grid aggregation over module sections** (`Strong` if added) — detects large regular submodule regions | **Large-scale z-score / residual** (`Useful`) — can flag the warm section but does not understand electrical layout | Grill Q7; `../init-research/PLAN.md` §3; IEC TS 62446-3; needs radiometric + IEC-compliant capture |
| **Theoretical** | Whole-module uniform warmth | Entire module elevated relative to adjacent modules; uniform, not localised | `module-wide` | **Module-to-module median comparison** (`Best` if added) — strongest method for whole-module anomalies relative to neighbours | **Spatial clustering / outlier detection across modules** (`Strong` if added) — useful for modules that deviate from their local population | **Large-scale residual / local z-score** (`Useful`) — may show broad elevation but is weaker without inter-module comparison | `../init-research/chatgpt-all.md` taxonomy; needs stronger ΔT and module-to-module context |
| **Theoretical** | String / row-level temperature difference | Multiple adjacent modules consistently warmer; points to string or inverter fault | *(above module level — no current bucket)* | **Inter-panel statistical comparison** (`Best` if added) — strongest fit for row/string-scale anomalies | **Temporal confirmation / multi-frame persistence** (`Strong`) — helps confirm consistency across overlapping captures | **Spatial clustering across panel groups** (`Strong` if added) — useful for structured row-level thermal deviation | `../init-research/chatgpt-all.md` taxonomy; requires site-level multi-module view |
| **Theoretical** | Crack / scratch line (structural) | Thin bright or dark line, possibly diagonal; structural rather than electrical | `hot-spot` or structural | **Edge / Laplacian / Canny line detection** (`Best`) — strongest classical fit for thin line-like structures | **RGB fusion** (`Strong`) — often needed to distinguish cracks/scratches from seams or marks | **Top-hat / black-hat style line emphasis** (`Useful`) — can enhance lines, but is riskier than edge-based detection here | `../archive/thermal-anomaly-detection-strategy-chatgpt.md` Anomaly Type Table; grill handoff ("scratches visible in RGB"); not thermally confirmed |

## Compact taxonomy table

| Tier | Anomaly type | Thermal appearance | Extent bucket | Evidence / source |
|---|---|---|---|---|
| **Confirmed** | Irregular surface object (dirt / dropping / foreign object) | Small–medium irregular bright blob on cell face; non-rectangular, sharp edges; clearly hotter than surroundings | `hot-spot` | Arrow-marked — `Untitled.png` (single arrow); `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Arrow-marked image 1 |
| **Confirmed** | Small fuzzy hot spot | Compact bright point with soft edges; ~1 cell wide or smaller; modest ΔT | `hot-spot` | Arrow-marked — `Screenshot 2026-06-23` (many arrows); `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Arrow-marked image 2; ADR-0003 |
| **Confirmed** | Mild warm cell (blurry rectangular zone) | Slightly brighter area roughly cell-shaped; blurry edges; very low ΔT — only visible with local normalization / CLAHE | `diffuse-patch` | Arrow-marked — `Screenshot 2026-06-23` (many arrows across cells); ADR-0003; requirements §"What an anomaly is here" |
| **Likely** | Multi-cell warm cluster | 2–4 adjacent cells simultaneously warmer than their neighbours; may form a block or row | `multi-hotspot` | Implied by multi-arrow screenshot; `../archive/thermal-anomaly-detection-strategy-chatgpt.md` §Branch B; pipeline `multi-hotspot` bucket exists |
| **Likely** | Larger diffuse warm patch | Broader cloudy area larger than one cell; soft edges; could be multi-cell heating or early delamination-like effect | `diffuse-patch` | `../archive/thermal-anomaly-detection-strategy-chatgpt.md` Anomaly Type Table "delamination-like"; larger-scale variant of mild warm cell |
| **Likely (ambiguous)** | Hardware / connector blobs on rail | Small discrete bright blobs along central mounting rail, not on cell face; could be cable connectors rather than faults | `hot-spot` (off-panel) | `../init-research/FINDINGS.md` §5 "A lead to chase"; frame `…182703_589`; not user-confirmed as fault |
| **Theoretical** | ~1/3-module hot band (bypass-diode) | Rectangular strip covering ~1/3 of a module uniformly warmer; structured, not blob-shaped | `partial-band` | Grill Q7; `../init-research/PLAN.md` §3; IEC TS 62446-3; needs radiometric + IEC-compliant capture |
| **Theoretical** | Whole-module uniform warmth | Entire module elevated relative to adjacent modules; uniform, not localised | `module-wide` | `../init-research/chatgpt-all.md` taxonomy; needs stronger ΔT and module-to-module context |
| **Theoretical** | String / row-level temperature difference | Multiple adjacent modules consistently warmer; points to string or inverter fault | *(above module level — no current bucket)* | `../init-research/chatgpt-all.md` taxonomy; requires site-level multi-module view |
| **Theoretical** | Crack / scratch line (structural) | Thin bright or dark line, possibly diagonal; structural rather than electrical | `hot-spot` or structural | `../archive/thermal-anomaly-detection-strategy-chatgpt.md` Anomaly Type Table; grill handoff ("scratches visible in RGB"); not thermally confirmed |

## Anomaly-to-algorithm mapping

| Anomaly type | Algorithm / method | Suitability | Why it fits |
|---|---|---:|---|
| Irregular surface object (dirt / dropping / foreign object) | White top-hat morphology | `Best` | Very good for small irregular bright blobs with sharp local contrast |
|  | Local robust z-score (median/MAD) | `Strong` | Captures local hot deviation against nearby panel background |
|  | RGB fusion / visible confirmation | `Strong` | Helps distinguish real surface contamination from purely thermal artifacts |
| Small fuzzy hot spot | Local robust z-score (median/MAD) | `Best` | Best current method for small, faint, local hot anomalies |
|  | White top-hat morphology | `Strong` | Good for compact bright spots, especially if still locally distinct |
|  | PatchCore-style memory bank | `Useful` | Can help detect unusual local patches, but less direct than z-score |
| Mild warm cell (blurry rectangular zone) | Panel-local z-score | `Best` | Best available method for weak warm cells visible only relative to neighbours |
|  | Per-region Otsu inside module | `Strong` | Useful adaptive thresholding when the cell is locally separable |
|  | Cell-grid scoring / cell-temperature comparison | `Best` | Most solar-specific method for this pattern; better than raw blob detection |
| Multi-cell warm cluster | Cell-grid aggregation / cell-temperature matrix | `Best` | Best fit for several adjacent warm cells forming a structured group |
|  | Panel-local z-score | `Strong` | Can surface the cluster as a warmer local region |
|  | PatchCore-style memory bank | `Useful` | May detect unusual grouped texture/temperature structure |
| Larger diffuse warm patch | Panel-local z-score on normalized/CLAHE signal | `Best` | Best current detector for broad weak heating relative to local context |
|  | Per-region Otsu | `Strong` | Can isolate larger warm regions if contrast is sufficient |
|  | PatchCore-style memory bank | `Strong` | Good for unusual diffuse texture where rule-based shape is weak |
| Hardware / connector blobs on rail | Panel segmentation + panel gating | `Best` | Best way to reject these because they are off-cell / off-panel artifacts |
|  | Border / rail suppression rules | `Strong` | Good structural suppression for repeated rail-like false positives |
|  | RGB fusion | `Strong` | Helpful to confirm hardware object rather than anomaly on laminate |
| ~1/3-module hot band (bypass-diode) | Row/column/third-panel comparison | `Best` if added | Best match for structured substring-scale heating |
|  | Region / grid aggregation over module sections | `Strong` if added | Good for detecting large regular submodule regions |
|  | Large-scale z-score / residual | `Useful` | Can detect the warm section but does not understand electrical structure |
| Whole-module uniform warmth | Module-to-module median comparison | `Best` if added | Best method for whole-module anomalies relative to neighbouring modules |
|  | Large-scale residual / local z-score | `Useful` | Can show broad elevation but is weaker without inter-module comparison |
|  | Spatial clustering / outlier detection across modules | `Strong` if added | Good for flagging modules that differ from local population |
| String / row-level temperature difference | Inter-panel statistical comparison | `Best` if added | Best fit for row/string-scale anomalies |
|  | Temporal persistence / multi-frame confirmation | `Strong` | Helps confirm the pattern across overlapping captures |
|  | Spatial clustering across panel groups | `Strong` if added | Useful for consistent row-level thermal deviation |
| Crack / scratch line (structural) | Edge / Laplacian / Canny line detection | `Best` | Best classical fit for thin line-like structures |
|  | RGB fusion | `Strong` | Often needed to separate actual cracks/scratches from thermal seams or marks |
|  | Top-hat / black-hat style line emphasis | `Useful` | Can enhance line contrast, but riskier than edge-based methods here |

## Priority ranking for confirmed / likely anomalies

This ranking is the current research priority for methods that best cover the
anomalies already confirmed or highly plausible in this corpus.

| Rank | Algorithm / method | Best target anomalies | Value for current data | Current state |
|---:|---|---|---|---|
| 1 | Local robust z-score (`median/MAD`) | Small fuzzy hot spot, mild warm cell, larger diffuse warm patch, multi-cell warm cluster | Highest current value; already the workhorse for subtle warm anomalies | **Installed + implemented** |
| 2 | White top-hat morphology | Irregular surface object, small fuzzy hot spot | Very strong complement to z-score for compact bright local anomalies | **Installed + implemented** |
| 3 | Per-region Otsu | Mild warm cell, larger diffuse warm patch | Good adaptive thresholding cross-check, especially for weak local separability | **Installed + implemented** |
| 4 | Cell-grid scoring / cell-temperature aggregation | Mild warm cell, multi-cell warm cluster | Highest-value solar-specific method for confirmed / likely anomalies | **Installed + implemented** |
| 5 | PatchCore-style memory bank | Small fuzzy hot spot, larger diffuse warm patch, multi-cell warm cluster | Useful research baseline for unusual texture / thermal structure | **Installed + implemented** |
| 6 | RGB fusion / visible confirmation | Irregular surface object, hardware blobs on rail | High value for disambiguation and false-positive reduction | **Implemented (heuristic visible cross-check)** |
| 7 | Panel gating / border-rail suppression | Hardware / connector blobs on rail | Critical for suppressing ambiguous non-anomalies already seen in data | **Installed + implemented** |
| 8 | `anomalib` PatchCore / PaDiM | Research comparison for the top anomaly set once the stronger ML path is tested | Stronger ML comparison path than the thin in-tree PatchCore | **Project install path added; backend not yet integrated** |

## Per-anomaly best methods

| Anomaly | #1 | #2 | #3 |
|---|---|---|---|
| Irregular surface object | White top-hat | Local z-score | RGB fusion |
| Small fuzzy hot spot | Local z-score | White top-hat | PatchCore |
| Mild warm cell | Local z-score | Per-region Otsu | Cell-grid scoring |
| Multi-cell warm cluster | Cell-grid aggregation | Local z-score | PatchCore |
| Larger diffuse warm patch | Local z-score | Per-region Otsu | PatchCore |
| Hardware / connector blobs on rail | Panel gating | Border / rail suppression | RGB fusion |

## Current support snapshot

As of the latest implementation slice:

- `cell_grid` is now a real scorer channel in the pipeline and is selectable in
  `score.fuse_channels`.
- The in-tree `patchcore` scorer remains available as the current lightweight ML
  baseline.
- RGB visible confirmation was already present as a heuristic cross-check
  (`thermal_only` vs `visible_in_both`), so it is no longer just a planned idea.
- A `research` dependency extra now exists for `anomalib`, and `anomalib_patchcore`
  / `padim` are surfaced in `--describe` as research-only methods. They now have
  a runnable **research CLI path** (`anomalib-run`), but are **not integrated
  into the main in-tree scorer/fusion path**.

---

## Evidence: visual analysis of the arrow-marked images

> Extracted from the archived ChatGPT dump (`../archive/thermal-anomaly-detection-strategy-chatgpt.md`
> §"Visual Analysis of the Attached Examples"). This is the direct read of the
> user's actual marked frames and is the evidence basis for the **Confirmed** tier
> above; kept here because the rest of that dump is superseded/archived.

**Arrow-marked image 1 (`input/Untitled.png`, single arrow).** A bright,
irregular, sharp-edged local object near a panel's lower border — consistent with
a bird dropping, dirt/residue, surface contamination, or a small obstruction
hotspot. It is *not* a clean rectangular cell-level hotspot: more irregular and
sharper. → maps to **Confirmed / irregular surface object**.

**Arrow-marked image 2 (`input/Screenshot 2026-06-23 231333.png`, ~11 arrows).**
Several anomaly styles in one frame: small bright fuzzy spots, slightly brighter
blurry rectangular/cell-like zones, possible surface contamination, possible mild
cell-level thermal anomalies, and some near-border/seam regions that are likely
false positives. This is the frame that proves **one detector is not enough** —
it motivated the original small-blob branch (→ **small fuzzy hot spot**) plus the
cell-grid / fuzzy-rectangle branch (→ **mild warm cell**, **multi-cell cluster**).

**Regular (unmarked) frames.** Still carry strong non-defect structure — panel
gaps, module borders, grass/road/ground, support structures, sky/background,
perspective distortion, natural thermal gradients, distant panels — all of which
must be masked/suppressed before scoring or they become false positives. This is
the evidence behind the panel-gating / artifact-suppression requirement.

---

## Notes

- Confirmed types map to RaptorMaps classes as heuristics only (not asserted): #1–3 → `Soiling` / `Hot-Spot`; #4–5 → `Cell-Multi` / `Hot-Spot-Multi`; bypass-diode band → `Diode`; whole-module → `Offline-Module`. Full 12-class set is `[FUTURE-IDEA]` — see `anomaly-detection-method-survey.md` §4.
- The **Likely (ambiguous)** rail-blob row is a known false-positive candidate, not a fault candidate, until confirmed on-panel by segmentation.
- All Theoretical types already have a `maps_to` interface in the pipeline output schema (`maps_to_heuristic: true`); they require no re-architecture, only better input data.
