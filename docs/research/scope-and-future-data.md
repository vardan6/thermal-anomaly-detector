# Scope Convention & Future-Data Recommendations

> Two jobs: (1) define the **scope tags** used across all research/planning docs so
> that deferred work reads as *deliberate*, not over-engineered; (2) record how
> **future data should be captured/formatted** to fix the real problem, not only
> the provided sample. Status: research/reference. Date: 2026-06-23.

---

## 1. Why this exists

The current milestone targets a **specific, well-scoped problem**: anomaly
detection on the available non-radiometric, positive-scarce thermal corpus. But
real deployments bring radiometric data, daytime/IEC-compliant captures, other
sites, and vendor formats. We plan for those *as cheap interfaces and
recommendations*, **without building them now**. To keep scope honest — and avoid
gold-plating — every forward-looking item is **tagged**, so a reader can tell in
one glance what is built vs. deferred.

**Guiding principle:** *Solve the current scope first, but build every
low-hanging fruit and everything essential for a project of this kind now. Keep
wider cases cheap to add later via interfaces/hooks. Defer only the genuinely
heavy or data-dependent paths — and even those get a real implementation as soon
as they are cheap or important. What gets built is set by the grill-me/planning
decisions, not by a tag.*

---

## 2. The scope tags

Use these inline in any doc (and later in code comments / config):

| Tag | Meaning | Build now? |
|---|---|---|
| **`[NOW]`** | Decided in scope for the current milestone — the agreed feature set, all **low-hanging fruit**, and anything judged **essential for a project of this type**. | **Yes** |
| **`[FUTURE-DATA]`** | Not *required* by the current data/scope; becomes relevant when *different/wider data* arrives (e.g. radiometric °C, vendor formats, daytime IEC captures). Carries at least an interface/hook now; a real (often thin) implementation lands now whenever it is low-hanging fruit or deemed important. | Interface now; impl when cheap/important |
| **`[FUTURE-IDEA]`** | A heavier enhancement beyond current scope (training-dependent models, extra modalities, deployment concerns). Noted so it isn't lost; not designed in detail yet. | Deferred unless promoted |

**These tags describe scope intent — they do not constrain engineering.** What we
actually build is governed by the **planning/grill-me decisions**, not by a tag:

- We implement, *now*, everything we agreed in the grill-me, **plus** every
  **low-hanging fruit**, **plus** anything we consider **essential** for a project
  of this kind — regardless of whether it carries a `[NOW]` or `[FUTURE-*]` tag.
- A `[FUTURE-DATA]` tag means *"not required for the current data"*, **not**
  *"forbidden to implement."* When such an item is cheap or important, we build it
  now (and may simply re-tag it `[NOW]`). Examples already decided: the thin
  PatchCore scorer and value-preserving 16-bit TIFF / `.npy` reads are
  `[FUTURE-DATA]`-flavoured in origin but **built now** because they are
  low-effort and valuable.
- The tags exist for one reason only: to honestly signal that deferred items are a
  *deliberate roadmap*, so the work does not read as over-engineered. They are a
  communication aid, never a gate on what gets implemented.
- If scope and a tag ever disagree, **the grill-me / planning-capture decision
  wins** and the tag is corrected to match.

### Current classification at a glance

| Item | Tag | Note |
|---|---|---|
| Relative (dimensionless) detection on grayscale | `[NOW]` | the actual task |
| Input profiler (advisory quality report) | `[NOW]` | first pipeline step |
| Preprocessing chain (config-driven, all-on) | `[NOW]` | |
| Classical segmenters (geometric + intensity-band) + full-frame fallback | `[NOW]` | |
| Scorer ensemble (z-score + top-hat + Otsu) | `[NOW]` | default |
| Variant runner + comparison report + scorecard | `[NOW]` | research platform = deliverable |
| Synthetic anomaly injection (sensitivity) | `[NOW]` | only quantitative signal we have |
| RGB cross-check (thermal-only vs visible-in-both) | `[NOW]` | uses provided RGB |
| `units`/`is_radiometric` source abstraction | `[FUTURE-DATA]` | interface present, relative path only implemented |
| 16-bit TIFF / `.npy` value-preserving read | `[NOW]` if low-effort, else `[FUTURE-DATA]` | cheap radiometric-ready hook |
| FLIR/DJI/SIYI vendor radiometric extraction | `[FUTURE-DATA]` | recognized + warned, not parsed |
| Absolute IEC ΔT severity / thresholds | `[FUTURE-DATA]` | needs radiometric data |
| PatchCore/PaDiM memory-bank scorer | `[PARKED]` (de-scoped, ADR-0009) | unused research surface; cleanup candidate |
| Saliency, region-growing refinement | `[FUTURE-DATA]` | adapter now; build if it proves low-hanging fruit |
| Autoencoder / supervised (YOLO/U-Net/transformer) | `[FUTURE-IDEA]` | needs labels/training |
| Full 12-class RaptorMaps taxonomy as asserted labels | `[FUTURE-IDEA]` | over-claims on this data |
| SAM-on-RGB segmentation backend | `[NOW]` — **primary path** (ADR-0009) | GPU available; RGB paired; classical path failed. See `sam-rgb-segmentation.md` |

---

## 3. Future-data acquisition & format recommendations

*The single highest-leverage improvement is not a better algorithm — it is better
input.* If we could specify how future data is collected, the detector's ceiling
rises dramatically. These are `[FUTURE-DATA]` recommendations for the data-capture
side and the README "next steps" / roadmap.

### 3.1 Capture **radiometric**, not colorized — the biggest win
The provided data is non-radiometric 8-bit grayscale → only *relative* anomalies,
no °C, no IEC compliance. Future captures should preserve **per-pixel
temperature**:
- Use a **radiometric** thermal camera (≥ 640×512, NETD < 50 mK).
- Keep the **radiometric file**, not a screenshot/colorized export.
- Set **emissivity = 0.85** (PV glass cover) at capture or retain it as metadata.

### 3.2 Capture under IEC TS 62446-3 conditions — unlocks absolute severity
For defect *signatures* to be strong and ΔT thresholds to apply:
- Irradiance **≥ 600 W/m²**, clear/stable sky, wind **< 5 m/s**, near **solar
  noon** (the provided data was ~18:26 evening → weak signatures; this is the
  root reason absolute thresholds don't apply now).
- Steady-state operation (modules at MPP/open-circuit per the standard).

### 3.3 Geometric resolution — make small defects detectable
- **≥ 5×5 pixels per cell** (IEC guidance) so hot-spots and 1/3-module bands are
  resolvable. Drive/fly closer or use a longer lens rather than upscaling later.
- Prefer **near-nadir** per-module framing when feasible; our ground-oblique data
  adds perspective + sky-reflection artifacts that segmentation must fight.

### 3.4 Metadata — keep it, it's nearly free and very valuable
Each frame should carry (the provided data had **none** beyond filename):
- **Timestamp (UTC)**, **GPS**, and **IMU yaw/pitch/roll** → enables mapping,
  geo-tagging defects, and multi-frame registration.
- **Pyranometer/irradiance, ambient temperature, wind** → conditions context and
  IEC compliance check.
- **Paired RGB** context image per thermal frame (already present — keep it).

### 3.5 Format & storage — retain calibration end-to-end
- Best practice: store radiometric as **single-band float TIFF (temperature
  directly)**, or keep vendor **R-JPEG with EXIF calibration intact** so emissivity
  / reflected-temp can be re-derived in post. Avoid lossy colorized JPEG/PNG,
  which **destroys** the temperature signal (exactly our current limitation).
- Keep a **consistent temperature→value mapping** across all frames (our data
  appears to use a fixed mapping already — good; preserve that property).
- Provide a small **labeled / reviewed subset** when possible (even a few
  confirmed defects) → unlocks quantitative precision/recall and supervised
  fine-tuning, which the positive-scarce provided data cannot.

### 3.6 What this enables (so the value is concrete)
Radiometric + IEC conditions + metadata would let the **already-built** pipeline:
- switch the `[FUTURE-DATA]` radiometric branch on (real °C, IEC ΔT severity),
- report calibrated severity instead of relative grades,
- geo-map and de-duplicate defects across a whole site,
- and validate methods with real recall — all **without re-architecting**, because
  the NOW build already carries the interfaces for it.

---

## 4. Sources

Method/metric/taxonomy sources live in
[`anomaly-detection-method-survey.md`](anomaly-detection-method-survey.md) §7.
Acquisition-specific references added here:

- IEC TS 62446-3 conditions & methodology — https://aerialaccuracy.com/resources/iec-62446-3-methodology
- Understanding IEC 62446-3:2017 (conditions, 5×5 px/cell) — https://www.abovesurveying.com/blog/understanding-iec-62446-32017-outdoor-infrared-thermography
- IEA PVPS Task 13 — Review on IR & EL imaging for PV field applications — https://iea-pvps.org/wp-content/uploads/2020/01/Review_on_IR_and_EL_Imaging_for_PV_Field_Applications_by_Task_13.pdf
- TIFF vs JPG vs R-JPEG radiometric formats — https://av3aerovisual.com/en/differences-between-images-in-tiff-jpg-and-rjpeg-formats/
- Extracting temperature from FLIR radiometric files (EXIF calibration) — https://github.com/gtatters/Thermimage
- Processing thermal imagery / radiometric workflow (Pix4D) — https://support.pix4d.com/hc/en-us/articles/360000173463
