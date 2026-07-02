# Thermal Anomaly Detection on Solar Panels

> **⚠️ ARCHIVED — ChatGPT origin dump. Provenance and trust notes below.**
>
> - **Origin:** this is the original ChatGPT planning/research consolidation that
>   seeded the project. Its file timestamp is **not reliable** (committed later
>   than written); treat it as the *earliest*, rawest source, not a recent doc.
> - **Status:** **superseded** for live decisions. Where it overlaps newer docs,
>   the newer doc wins:
>   - Anomaly types / method suitability → `docs/research/anomaly-taxonomy.md`
>   - Method landscape & sources → `docs/research/anomaly-detection-method-survey.md`
>   - Evaluation approach → `docs/research/evaluation-strategy.md`
>   - Pipeline stages → `docs/pipeline-steps.md` (the **P1–P12** scheme and the
>     branch-A/B/C "swap & sweep" framing below are **retired** — the pipeline
>     now runs end-to-end, so the abstraction no longer applies).
>   - **Ignore** the "Suggested Repository Structure" and "README Explanation
>     Draft" sections — they describe a `src/…`/`configs/` layout that was never
>     built (real layout is the `thermal_anomaly/` package + `config.json`).
> - **Why kept (not deleted):** it is ChatGPT *research* and carries reasoning the
>   distilled docs dropped. The one section that is uniquely cited and still
>   load-bearing is **"Visual Analysis of the Attached Examples"** (direct read of
>   the user's arrow-marked images) — extracted into `anomaly-taxonomy.md`.
> - **⚠️ Conflict to double-check:** this doc rates **white top-hat**, **per-region
>   Otsu**, and **PatchCore** as strong/useful detectors. The (unreviewed)
>   empirical bakeoff in
>   `docs/research/algorithm-bakeoff-runbook-recommendations.md` recommends
>   **dropping all three** on this corpus. Neither side is confirmed: the bakeoff
>   numbers were generated but **not yet manually reviewed**, and this research is
>   a-priori. Reconcile before acting — do not silently let either override the
>   other.

## Purpose

This document consolidates the planning and technical decisions from the session about detecting anomalies on solar panels from rover-mounted thermal images. The dataset is small and unlabeled, approximately a few hundred thermal/RGB images, with overlapping frames captured from a moving rover. The best solution should therefore be explainable, robust on limited data, and not depend on heavy supervised training at the first stage.

Recommended first implementation:

```text
OpenCV + scikit-image + scipy

Panel detection/cropping
→ local thermal normalization
→ multi-scale residual maps
→ blob/connected-component detection
→ cell-grid scoring
→ border/grid/background suppression
→ multi-frame confirmation
→ CSV/JSON report + overlay images
```

Optional advanced experiment:

```text
anomalib PatchCore on rectified panel or cell crops
```

The main technical decision is to use an **unsupervised, explainable, panel-aware anomaly detector** rather than training a large supervised model, because the available images are unlabeled and the anomalies are subtle and heterogeneous.

---

## Dataset and Observed Image Conditions

The images appear to be grayscale thermal images from a moving rover. The rover may capture overlapping frames every approximately 0.2 seconds. A single image can contain several panels or several modules. The camera may view panels from several meters away, at a sideways or oblique angle, so perspective distortion is present.

Important image characteristics:

- The same panel or same anomaly may appear in multiple consecutive frames.
- Some images contain several full or partial panels.
- Panel borders, seams, gaps, support structures, grass, road, and sky/background are visible.
- Brightness differences may be caused by actual panel heating, surface contamination, camera angle, edges, seams, or background objects.
- Many important anomalies are weak, blurry, and only slightly warmer than neighboring cells.

Because of this, the detector should not simply threshold bright pixels globally. It should first isolate panels, normalize locally, compare each region to its local neighborhood, and suppress known artifacts.

---

## Visual Analysis of the Attached Examples

### Arrow-marked image 1

The marked region looks like a **bright, irregular, sharp-edged local object** near the lower border of a panel. It may be:

- bird dropping,
- dirt/residue,
- local surface contamination,
- small local hotspot caused by surface obstruction,
- or another foreign object/thermal contrast source.

It does not look like a clean rectangular cell-level hotspot. It is more irregular and sharp. The best detection method for this case is:

```text
local thermal residual
+ small blob / connected-component detection
+ shape filtering
+ border suppression
+ optional RGB verification
```

### Arrow-marked image 2

This image shows several anomaly styles:

- small bright fuzzy spots,
- slightly brighter blurry rectangular/cell-like zones,
- possible surface contamination,
- possible mild cell-level thermal anomalies,
- and some areas close to panel borders or seams that could be false positives.

This image proves that one detector is not enough. It needs at least two branches:

```text
Branch A: small blob / sharp anomaly detector
Branch B: cell-grid / fuzzy rectangle detector
```

### Regular images

The regular images still contain strong visual/thermal structures:

- panel gaps,
- module borders,
- grass/road/ground,
- support structures,
- background/sky,
- perspective distortion,
- natural thermal gradients,
- and distant panels.

These should generally be masked or suppressed before anomaly detection. Otherwise, the algorithm will create many false positives.

---

## Main Anomaly Groups

Recommended output grouping:

```text
1. surface_contamination
   - bird_dropping
   - dirt
   - residue
   - vegetation_or_foreign_object

2. cell_level_thermal
   - small_hotspot
   - mild_warm_cell
   - strong_cell_hotspot

3. multi_cell_or_substring
   - adjacent_warm_cells
   - row_or_block_warm_region
   - substring_like_region

4. module_or_string_level
   - whole_module_warm
   - module_cold_or_underperforming
   - row_or_string_temperature_difference

5. structural_or_visual
   - crack_like_line
   - scratch_like_line
   - delamination_like_patch

6. artifacts_ignore
   - panel_border
   - panel_gap
   - mounting_structure
   - grass_or_background
   - sensor_noise
   - motion_blur
```

For the first version, the algorithm should focus on **detecting candidate anomalies** and assigning a **best-effort type guess**. It should not overclaim exact root cause. For example, a detected hotspot may be caused by dirt, bird droppings, crack damage, cell mismatch, or another physical/electrical reason. Detection and root-cause diagnosis should be treated as separate stages.

---

## Pipeline Step Abbreviations

| Code | Pipeline step |
|---|---|
| **P1** | Detect/crop solar panel or module region |
| **P2** | Rectify panel perspective into a flat rectangle |
| **P3** | Detect or estimate cell/grid layout |
| **P4** | Normalize thermal image locally, preferably per panel |
| **P5** | Create multi-scale residual maps: image minus blurred image |
| **P6** | Blob / connected-component detection |
| **P7** | Cell-grid temperature scoring |
| **P8** | Suppress panel borders, seams, frame lines, grass, sky, and background |
| **P9** | Optional RGB fusion |
| **P10** | Multi-frame confirmation from overlapping rover images |
| **P11** | Optional ML anomaly model, for example PatchCore/anomalib |
| **P12** | Report generation: bbox, mask, class guess, confidence, severity |

---

## Algorithm Score Scale

| Score | Meaning |
|---:|---|
| **5** | Best / primary detector for this anomaly type |
| **4** | Strong detector |
| **3** | Useful supporting detector |
| **2** | Weak or indirect detector |
| **1** | Not recommended |

---

## Anomaly Type Table

| Group | Anomaly type | Description / appearance | Can be grouped? | Best algorithms and score | Required pipeline steps | Optional steps and why | Main false positives / notes |
|---|---|---|---|---|---|---|---|
| **Surface / soiling** | **Bird droppings / dirt / residue** | Sharp or irregular bright region. Often small to medium size. May look like a white stain or patch in thermal image. Some arrow-marked regions look like this. | Yes. Group with surface contamination. | **Multi-scale residual + connected components: 5**; morphological top-hat: 5; LoG/DoG blob detection: 4; RGB verification: 4; PatchCore: 3–4 | P1, P4, P5, P6, P8, P12 | P9 helps confirm visible dirt/dropping; P10 confirms persistence across frames | Can be confused with panel border highlights or thermal artifacts |
| **Surface / small hotspot** | **Small hot dot / point hotspot** | Small bright dot, often compact. May be only a few pixels if the rover is several meters away. | Yes. Group with local hotspot candidates. | **LoG/DoG blob detection: 5**; multi-scale residual: 5; local z-score/MAD threshold: 5; connected components: 4; PatchCore: 3–4 | P1, P4, P5, P6, P8, P12 | P10 is very useful: repeated dot in adjacent frames gives confidence | Single-frame dots may be noise, compression, dust on lens, hot pixels, or sensor artifacts |
| **Surface / obstruction** | **Leaf, vegetation, shadow, foreign object** | Local shape on panel, sometimes warmer or cooler depending on condition. Shape may be irregular. | Yes. Group with contamination/obstruction. | Multi-scale residual: 4; RGB fusion: 5; connected components: 4; texture/edge detection: 3 | P1, P4, P5, P6, P8, P12 | P9 is important to identify cause; P10 reduces false positives | Thermal alone may detect the effect but not the cause |
| **Cell-level electrical/thermal** | **Mild warm cell / blurry rectangle** | Slightly brighter 10–20 cm cell-like rectangle, blurry edges, weak contrast. This is one of the key observed cases. | Yes. Group with cell-level thermal anomalies. | **Cell-grid scoring: 5**; panel-local z-score: 5; medium-scale residual: 4; PatchCore on rectified cell crops: 4; simple blob detection: 2–3 | P1, P2, P3, P4, P7, P8, P12 | P5 helps propose candidate regions; P10 confirms weak anomaly across overlapping frames | Very easy to miss with global thresholding. Requires local comparison against neighboring cells |
| **Cell-level electrical/thermal** | **Strong single-cell hotspot** | One cell clearly hotter than surrounding cells. More obvious than mild warm cell. | Yes. Group with cell-level hotspot. | Cell-grid scoring: 5; multi-scale residual: 5; local z-score: 5; connected components: 4; PatchCore: 4 | P1, P2, P3, P4, P5, P6/P7, P8, P12 | P10 improves confidence and severity estimate | May be caused by dirt/dropping, crack, or internal cell fault. Detection and cause classification are separate |
| **Cell-group / substring** | **Several adjacent warm cells** | Multiple neighboring cells slightly or clearly hotter. May form a row, block, or cell cluster. | Yes. Group with multi-cell or substring anomalies. | **Cell-temperature matrix + connected components: 5**; grid aggregation: 5; large/medium residual: 4; PatchCore: 3–4 | P1, P2, P3, P4, P7, P8, P12 | P10 confirms pattern; P11 can be secondary comparison | Pixel-level blob detection alone may split this into many small detections |
| **Substring / diode-related** | **One-third or panel section warmer** | A larger section of a module is warmer than neighboring sections. Often rectangular and structured. | Yes. Group with module/substring electrical anomalies. | **Region/grid aggregation: 5**; row/column/third-panel comparison: 5; large-scale residual: 4; PatchCore: 3 | P1, P2, P3, P4, P7, P8, P12 | P10 useful; P9 optional only for context | Needs panel structure. Generic blob detection may not understand the electrical layout |
| **Module-level** | **Whole module warmer than neighbors** | Entire panel/module is hotter or colder than adjacent modules. | Yes. Group with module/string-level anomalies. | Module-level median comparison: 5; large-scale residual: 4; clustering/outlier detection: 4; PatchCore: 2–3 | P1, P4, P8, P12 | P10 useful; compare neighboring modules in the same frame | Must account for viewing angle, distance, sun exposure, wind, and background |
| **String/system-level** | **Row/string thermal difference** | Several panels in a row/string are consistently different temperature. | Yes. Group with system-level anomalies. | Inter-panel statistical comparison: 5; spatial clustering: 4; temporal confirmation: 4 | P1, P4, P8, P10, P12 | GPS/odometry would help map detections to physical panels | Hard to diagnose from one frame only |
| **Structural / crack-like** | **Crack / scratch / thin line defect** | Thin sharp line, sometimes dark or bright. Could be diagonal, vertical, or irregular. | Partly. Can group with sharp structural/visual defects, but cause may need RGB. | Edge/Laplacian/Canny: 4; black-hat/top-hat: 4; line/curve detector: 3; RGB fusion: 5; thermal-only residual: 3 | P1, P4, P5, P8, P12 | P9 strongly recommended; P10 helps separate real cracks from noise | Very easy to confuse with panel grid lines, seams, scratches, or compression artifacts |
| **Structural / delamination-like** | **Cloudy or blurry patch** | Larger diffuse area, not necessarily cell-shaped. May have soft edges and low contrast. | Yes. Group with diffuse surface/structural anomalies. | Medium/large residual: 4; local texture analysis: 3; PatchCore: 4; cell-grid scoring if aligned to cells: 3 | P1, P4, P5, P6, P8, P12 | P9 can help; P10 useful | Thermal gradient and non-uniform heating can mimic this |
| **Panel border / hardware artifact** | **Frame, seam, panel gap, mounting rail** | Bright/dark straight lines at panel borders or between modules. Usually not a defect. | Yes. Group as ignore/artifact. | Border/grid mask suppression: 5; Hough/line detection: 4; panel geometry rules: 5 | P1, P2, P3, P8 | None; this should mostly be suppressed | Many false positives will come from this class |
| **Background artifact** | **Grass, road, sky, support structure** | Non-panel regions with strong thermal contrast. | Yes. Group as ignore/background. | Panel segmentation/masking: 5; semantic masking: 4; RGB fusion: 3–4 | P1, P8 | P9 helps separate panel vs non-panel | Must be removed before anomaly detection |
| **Sensor / capture artifact** | **Motion blur, compression, hot pixel, lens dirt** | Appears in one frame or fixed camera location rather than fixed panel location. | Yes. Group as capture artifact. | Multi-frame confirmation: 5; hot-pixel filtering: 4; temporal consistency check: 5 | P4, P6, P10, P12 | Camera calibration if available | If not repeated on the same panel location, reduce confidence |
| **Unknown anomaly** | **Unclassified thermal outlier** | Something abnormal but not confidently classifiable. | Yes. Use generic unknown anomaly class. | Multi-scale residual: 4; PatchCore: 4; IsolationForest on candidate features: 3 | P1, P4, P5, P6, P8, P12 | P10 and P9 can later improve classification | Useful label for first version: detect first, classify later |

---

## Best Algorithm Set by Priority

| Priority | Algorithm / method | Why it is useful | Best for |
|---:|---|---|---|
| 1 | **Panel masking / cropping** | Prevents grass, sky, frame, and background from becoming false positives | All anomaly types |
| 2 | **Panel-local normalization** | Makes subtle anomalies visible even when global image brightness changes | Mild warm cells, weak hotspots |
| 3 | **Multi-scale residual detection** | Finds anomalies of different physical sizes | Dots, stains, warm cells, diffuse patches |
| 4 | **Connected components + feature scoring** | Converts heatmap into boxes/masks and scores | All local anomaly candidates |
| 5 | **Cell-grid scoring** | Best solar-specific method for cell-sized and multi-cell anomalies | Mild warm cells, rows, blocks |
| 6 | **Border/grid suppression** | Reduces false positives from seams and frames | Required for real images |
| 7 | **Multi-frame confirmation** | Uses rover overlap to boost true detections and reject noise | All persistent anomalies |
| 8 | **RGB fusion** | Helps identify cause, especially dirt/crack/vegetation | Surface/structural anomalies |
| 9 | **PatchCore/anomalib** | Optional unsupervised ML heatmap baseline | Unknown or complex anomalies |
| 10 | **YOLO/U-Net** | Future supervised model after labeling | Production stage, not first take-home version |

---

## Recommended Main Detection Method

### Multi-scale residual detector

For each cropped or rectified solar panel:

```text
small_residual  = image - gaussian_blur(image, sigma=2)
medium_residual = image - gaussian_blur(image, sigma=8)
large_residual  = image - gaussian_blur(image, sigma=20)
```

Purpose:

| Residual scale | Detects |
|---|---|
| Small residual | dots, dirt, bird droppings, sharp objects, small point hotspots |
| Medium residual | cell-sized warm areas, mild blurry hotspots |
| Large residual | larger substring/module-level thermal differences |

Then normalize residuals robustly:

```text
z = (residual - median(residual)) / MAD(residual)
```

Use local or robust thresholds, for example:

```text
z > 2.5 or z > 3.0
```

For very weak blurry cell anomalies, use a lower threshold but require grid consistency or multi-frame confirmation.

---

## Recommended Solar-Specific Method

### Cell-grid thermal scoring

This is the most important method for the subtle blurry rectangular anomalies.

Algorithm:

```text
1. Crop and rectify one panel/module.
2. Estimate panel grid lines.
3. Split the panel into cell-like rectangles.
4. Compute mean/median thermal value per cell.
5. Compare each cell to neighboring cells.
6. Flag cells that are consistently warmer or colder than local neighbors.
7. Merge adjacent warm cells into multi-cell anomaly groups.
```

Example score:

```text
cell_score = mean(cell_temperature) - median(neighboring_cells)
```

or robust version:

```text
cell_z = (cell_mean - median(all_cells_in_panel)) / MAD(all_cells_in_panel)
```

This approach is better than simple blob detection when the anomaly has blurry edges and weak contrast.

---

## Recommended Detection Branches

The first implementation should have at least two detection branches.

### Branch A: small/sharp anomaly detector

Best for:

- hot dots,
- bird droppings,
- dirt/residue,
- sharp local stains,
- crack-like small contrast features.

Methods:

```text
Difference of Gaussian
Laplacian of Gaussian blob detection
morphological top-hat / black-hat
local residual thresholding
connected components
shape filtering
```

### Branch B: cell-grid / fuzzy rectangle detector

Best for:

- mild warm cells,
- blurry rectangular cell anomalies,
- adjacent warm cells,
- substring-like warm regions.

Methods:

```text
panel rectification
cell-grid estimation
cell temperature matrix
neighbor-cell comparison
connected components on cell-score matrix
```

### Branch C: artifact suppression

Required for:

- panel borders,
- panel seams,
- module gaps,
- support structures,
- grass/road/sky/background,
- sensor noise.

Methods:

```text
panel masking
border-distance penalty
Hough/line detection
known grid-line suppression
background mask
multi-frame consistency check
```

---

## Candidate Feature Set

For every detected candidate, calculate:

| Attribute | Why useful |
|---|---|
| `bbox` | Bounding box of anomaly |
| `mask_area_px` | Size of detected region |
| `panel_id` | Which detected panel/module contains anomaly |
| `cell_row`, `cell_col` | Useful for cell-level diagnosis |
| `thermal_delta` | How much hotter/colder than local background |
| `local_z_score` | Normalized severity |
| `sharpness_score` | Helps separate sharp dirt/crack from blurry cell heating |
| `aspect_ratio` | Helps classify dot vs line vs rectangle |
| `distance_to_border` | Penalizes panel-frame false positives |
| `grid_overlap_score` | Whether anomaly aligns with a cell/sub-cell |
| `seen_in_n_frames` | Multi-frame confidence |
| `confidence` | Final detection confidence |
| `severity` | mild / medium / severe |
| `type_guess` | Best-effort anomaly class |
| `artifact_probability` | Useful for filtering border/background false positives |

---

## Candidate Scoring

A practical scoring formula:

```text
score =
  thermal_delta_score
+ local_contrast_score
+ shape_score
+ grid_consistency_score
+ multi_frame_confirmation_score
- border_artifact_penalty
- background_or_shadow_penalty
```

Example confidence logic:

```text
small compact bright blob + high local z-score + repeated in 2+ frames = high confidence
weak blurry cell-sized region + aligns with grid + repeated in frames = medium/high confidence
candidate close to panel border + long straight shape = likely artifact
single-frame tiny dot + no repeat = low confidence
```

---

## Example Output Record

```json
{
  "image": "frame_0123.png",
  "panel_id": 2,
  "bbox": [120, 340, 168, 386],
  "type_guess": "mild_warm_cell",
  "group": "cell_level_thermal",
  "confidence": 0.82,
  "severity": "mild",
  "thermal_delta": 2.6,
  "local_z_score": 3.1,
  "area_px": 430,
  "seen_in_n_frames": 3,
  "notes": "Warm cell-sized region with blurry boundary, confirmed in adjacent frames."
}
```

---

## Recommended Libraries

### Minimal strong stack

```bash
pip install opencv-python numpy scipy scikit-image scikit-learn pandas matplotlib tqdm
```

| Library | Role |
|---|---|
| `opencv-python` | Panel detection, contours, perspective transform, morphology, connected components, Hough lines, ORB matching |
| `numpy` | Array operations |
| `scipy` | Gaussian filters, robust statistics, numerical operations |
| `scikit-image` | Blob detection, filters, thresholding, region measurements |
| `scikit-learn` | Optional IsolationForest/DBSCAN on candidate features |
| `pandas` | CSV reports and result tables |
| `matplotlib` | Debug overlays and visual reports |
| `tqdm` | Progress bars |

### Optional advanced ML stack

```bash
pip install anomalib torch torchvision
```

Use for:

- PatchCore,
- PaDiM,
- FastFlow,
- EfficientAD,
- other industrial anomaly detection baselines.

### Optional future supervised stack

```bash
pip install ultralytics
```

Use only after creating manual labels:

- YOLO detection,
- YOLO segmentation,
- U-Net / DeepLab / Mask R-CNN alternatives.

---

## Approach Comparison

| Approach | Use now? | Strengths | Weaknesses | Best use |
|---|---|---|---|---|
| **Classical unsupervised detector** | Yes, main approach | Works without labels, explainable, fast, easy to debug | Requires threshold tuning and good artifact suppression | Take-home first version |
| **Cell-grid thermal detector** | Yes, main solar-specific approach | Best for subtle blurry cell rectangles and grouped cells | Needs panel/grid estimation | Key solar-panel anomaly logic |
| **PatchCore / anomalib** | Optional | Good unsupervised ML baseline, produces heatmaps | Needs mostly normal training crops, less explainable | Advanced comparison |
| **YOLO / U-Net / Mask R-CNN** | Later | Strong if labeled data exists | Needs labels, likely overfits small dataset | Future production improvement |
| **RGB fusion** | Optional but valuable | Helps identify dirt, droppings, cracks, vegetation | Requires aligned RGB/thermal or approximate matching | Cause classification and artifact reduction |
| **Multi-frame tracking** | Strongly recommended | Uses rover overlap, reduces false positives | Requires frame ordering and approximate registration | Confidence boosting |

---

## Multi-frame Confirmation

Because the rover captures overlapping frames, the detector should use temporal consistency.

Possible methods:

```text
ORB feature matching
homography estimation
optical flow
panel crop similarity
approximate frame-to-frame overlap matching
```

Recommended logic:

```text
same anomaly appears in 2+ adjacent frames → increase confidence
same anomaly appears in 3–5 frames → high confidence
candidate appears only once → lower confidence unless very strong
candidate remains fixed in image coordinates but not panel coordinates → possible lens/sensor artifact
```

This is especially useful for weak blurry cell anomalies and tiny dots.

---

## Handling Artifacts

The algorithm must explicitly suppress common non-defect detections.

### Suppress panel borders and seams

Panel borders, frames, and seams are often bright/dark and straight. They should be masked or penalized.

Useful rules:

```text
candidate very close to detected panel border → penalty
long straight candidate aligned with grid seam → likely artifact
candidate mostly overlapping module gap → ignore
candidate on support structure or grass → ignore
```

### Suppress background

Background includes:

- grass,
- road,
- sky,
- support structures,
- distant panels not selected for analysis.

First crop/mask panel regions. Do not run anomaly detection on the full raw image unless the background is already masked.

### Suppress sensor/capture artifacts

Use:

- multi-frame consistency,
- hot-pixel filtering,
- minimum/maximum area rules,
- persistence on panel coordinates rather than image coordinates.

---

## Suggested First Implementation Plan

### Stage 1: Baseline preprocessing

```text
1. Load thermal image as grayscale.
2. Normalize intensity to float32.
3. Optionally remove image borders and obvious non-panel background.
4. Create debug visualization for every image.
```

### Stage 2: Panel detection / cropping

```text
1. Detect panel-like rectangular regions using thresholding, contours, and lines.
2. Filter by aspect ratio, size, and position.
3. Create panel masks.
4. Save cropped panel images.
```

If full panel detection is too hard for the first version, use a simpler fallback:

```text
manual or semi-automatic ROI selection for the initial dataset
```

This is acceptable as a baseline if clearly documented.

### Stage 3: Multi-scale residual anomaly proposals

```text
1. For each panel crop, compute small, medium, and large residual maps.
2. Normalize residuals with median/MAD.
3. Threshold residual maps.
4. Run connected components.
5. Extract candidate features.
```

### Stage 4: Cell-grid scoring

```text
1. Rectify panel crop if possible.
2. Estimate grid lines or divide into approximate cell layout.
3. Compute cell temperature matrix.
4. Compare cells to neighbors.
5. Detect warm cell groups.
```

### Stage 5: Artifact suppression and classification

```text
1. Remove candidates close to panel borders/seams unless very strong.
2. Penalize long straight grid-aligned detections.
3. Classify remaining candidates by shape, size, thermal contrast, and grid alignment.
```

### Stage 6: Multi-frame confirmation

```text
1. Match neighboring frames.
2. Confirm whether candidate appears in multiple overlapping views.
3. Increase or decrease confidence.
```

### Stage 7: Report generation

```text
1. Save overlay images with bounding boxes/masks.
2. Save CSV/JSON detection report.
3. Summarize counts by anomaly group and severity.
```

---

## Suggested Repository Structure

```text
thermal-anomaly-detector/
  README.md
  requirements.txt
  configs/
    default.yaml
  data/
    raw/
    processed/
  outputs/
    overlays/
    reports/
  src/
    load_images.py
    panel_detection.py
    preprocessing.py
    residual_detector.py
    grid_detector.py
    artifact_filter.py
    temporal_confirmation.py
    scoring.py
    report.py
    main.py
  notebooks/
    exploration.ipynb
  docs/
    anomaly_taxonomy.md
    technical_decisions.md
```

---

## README Explanation Draft

Use this explanation in the README:

```text
The dataset is small and unlabeled, and the observed anomalies vary in scale and appearance: small bright spots, irregular dirt-like regions, crack-like sharp structures, and weak blurry cell-sized thermal differences. Because of this, the first implementation uses an unsupervised and explainable thermal anomaly pipeline instead of training a supervised detector.

The detector first isolates solar-panel regions, normalizes each panel locally, and computes multi-scale residual maps to highlight local thermal deviations. Small residual scales detect dots and sharp contamination-like anomalies, while medium and large scales detect cell-sized or substring-level heating patterns. A solar-specific cell-grid scoring step compares each cell or cell-like region against neighboring cells to detect subtle blurry warm rectangles that global thresholding would miss. Artifact suppression is applied to panel borders, seams, frames, background, and sensor noise. Consecutive rover frames are used to increase confidence when the same anomaly appears repeatedly.
```

---

## Final Recommendation

The best practical solution for the current task is:

```text
OpenCV + scikit-image multi-scale residual detector
+ panel/cell-grid normalization
+ connected-component scoring
+ border/grid/background suppression
+ multi-frame confirmation
+ optional anomalib PatchCore comparison
```

Do not start with supervised YOLO/U-Net unless labels are created. For the first take-home version, a classical unsupervised detector is stronger because it is:

- appropriate for unlabeled data,
- explainable in a follow-up interview,
- fast enough to implement within the deadline,
- easier to debug visually,
- and directly aligned with the observed thermal anomaly types.

Future improvements can include:

- manual labeling of 50–100 examples,
- YOLO or U-Net training,
- PatchCore/PaDiM comparison,
- RGB/thermal alignment,
- GPS/odometry-based panel identity tracking,
- calibrated temperature extraction if radiometric data is available,
- and a physical panel map for repeated anomaly confirmation.
