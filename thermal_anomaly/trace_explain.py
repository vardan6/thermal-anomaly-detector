"""Per-step explainer registry that drives the pipeline-demo HTML.

The pipeline-demo page used to carry four hardcoded `{% set %}` dicts inside
``templates/demo.html.j2`` (deep-dive prose, the code-path table, the parameter
table, and the canonical ``Stage.Substep`` index), keyed by ``step_id``. That made
the report drift-prone: a new or renamed step rendered as a bare trace entry with
no explainer, and a stale key could describe a step that never ran.

This module makes the demo *driven by what executes*. Each pipeline step registers
one :class:`Explainer` here, co-located by stage with the code it describes. The
demo trace collector (``cli.DemoTraceCollector.emit``) merges the matching
explainer into each emitted trace entry, so ``trace.json`` is self-contained and
the template is a dumb renderer over whatever steps actually ran. A coverage test
(``tests/test_trace_explain.py``) fails if any executed step lacks an explainer or
any registered ``step_id`` is unreachable.

Canonical ``Stage.Substep`` numbers live in ``docs/pipeline-steps.md``; the
``index`` field here mirrors them (append-only — never renumber an existing
sub-step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SAM_RGB_MASKS_ARTIFACT_TYPE = "sam_rgb_masks"
SAM_RGB_MASKS_ARTIFACT_SCHEMA_VERSION = 1


def _numeric_distribution(values: list[float]) -> dict[str, Any]:
    """Small JSON-native distribution summary used by gate artifacts."""
    if not values:
        return {
            "count": 0,
            "values": [],
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(float(v) for v in values)

    def percentile(frac: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = (len(ordered) - 1) * frac
        lower = int(pos)
        upper = min(lower + 1, len(ordered) - 1)
        weight = pos - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(ordered),
        "values": ordered,
        "min": ordered[0],
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def sam_rgb_masks_artifact(
    *,
    frame_id: str,
    mask_area_fractions: list[float],
    quad_plausible: list[bool],
    backend: str | None,
    prompt: str | None,
    notes: str | list[str] | None = None,
    iou_to_hand_marked_panels: list[float] | None = None,
    overlay_png: str | None = None,
) -> dict[str, Any]:
    """Machine-readable ADR-0009 Q1 artifact for SAM-on-RGB mask review.

    This is intentionally independent of any SAM runtime: tests and future demo
    code can produce the same normalized shape from synthetic or real masks.
    """
    if len(quad_plausible) != len(mask_area_fractions):
        raise ValueError("quad_plausible length must match mask_area_fractions")
    mask_count = len(mask_area_fractions)
    passing = sum(1 for ok in quad_plausible if ok)
    if isinstance(notes, str):
        note_values = [notes]
    else:
        note_values = list(notes or [])
    return {
        "artifact_type": SAM_RGB_MASKS_ARTIFACT_TYPE,
        "schema_version": SAM_RGB_MASKS_ARTIFACT_SCHEMA_VERSION,
        "frame_id": frame_id,
        "backend": backend,
        "prompt": prompt,
        "notes": note_values,
        "mask_count": mask_count,
        "area_fraction_distribution": _numeric_distribution(mask_area_fractions),
        "percent_masks_passing_quad_plausibility": (
            None if mask_count == 0 else (passing / mask_count) * 100.0
        ),
        "quad_plausibility": {
            "passing_count": passing,
            "total_count": mask_count,
            "per_mask": [bool(ok) for ok in quad_plausible],
        },
        "iou_to_hand_marked_panels": (
            None
            if iou_to_hand_marked_panels is None
            else _numeric_distribution(iou_to_hand_marked_panels)
        ),
        "overlay_png": overlay_png,
    }


@dataclass(frozen=True)
class Explainer:
    """Rendering metadata for one pipeline step, keyed by ``step_id``.

    ``deep_dive`` is trusted HTML (rendered with ``| safe``). ``impl`` rows are
    ``(call, where_it_lives)``; ``params`` rows are ``(label, value_or_source, role)``.
    A step may carry only an ``index`` (e.g. the profile stage) and omit the rest.
    """

    index: str | None = None
    deep_dive: str | None = None
    impl: tuple[tuple[str, str], ...] = ()
    params: tuple[tuple[str, str, str], ...] = ()

    def entry_fields(self) -> dict[str, Any]:
        """Serialisable fields merged into a demo trace entry."""
        return {
            "index": self.index,
            "deep_dive": self.deep_dive,
            "impl": [list(row) for row in self.impl],
            "params": [list(row) for row in self.params],
        }


_REGISTRY: dict[str, Explainer] = {}


def register_explainer(
    step_id: str,
    *,
    index: str | None = None,
    deep_dive: str | None = None,
    impl: tuple[tuple[str, str], ...] = (),
    params: tuple[tuple[str, str, str], ...] = (),
) -> None:
    """Register the explainer for one ``step_id`` (last registration wins)."""
    _REGISTRY[step_id] = Explainer(
        index=index,
        deep_dive=deep_dive,
        impl=tuple(impl),
        params=tuple(params),
    )


def get_explainer(step_id: str) -> Explainer | None:
    """Return the registered explainer for ``step_id``, if any."""
    return _REGISTRY.get(step_id)


def registered_step_ids() -> frozenset[str]:
    """Every ``step_id`` that has a registered explainer (for the coverage test)."""
    return frozenset(_REGISTRY)


# ---------------------------------------------------------------------------
# Stage 1 — profile
# ---------------------------------------------------------------------------

register_explainer("profile_frame", index="1.1-1.5")


# ---------------------------------------------------------------------------
# Stage 2 — preprocess
# ---------------------------------------------------------------------------

register_explainer(
    "decode_gray",
    index="2.1",
    deep_dive=(
        "<p><strong>What:</strong> Reads the raw image bytes and decodes them straight to a single-channel grayscale <code>float32</code> array.</p>"
        "<p><strong>Why it matters:</strong> Decoding from in-memory bytes (not a file path) keeps the pipeline off OS-specific path handling, and the same bytes are reused to key the disk cache, so each file is read once. Working in <code>float32</code> from the start avoids integer-rounding loss in every step that follows. An undecodable frame is skipped (logged), never crashing the run.</p>"
    ),
    impl=(
        ("<code>_decode_gray_bytes()</code> &rarr; <code>_decode_gray()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("<code>Path.read_bytes()</code>", "pathlib (Python standard library)"),
        ("<code>numpy.frombuffer(dtype=uint8)</code>", "numpy"),
        ("<code>cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>ndarray.astype(numpy.float32)</code>", "numpy"),
    ),
    params=(
        ("decode flag", "<code>cv2.IMREAD_GRAYSCALE</code> (fixed)", "always collapse to one channel"),
        ("buffer dtype / output dtype", "<code>uint8</code> in &rarr; <code>float32</code> out (fixed)", "lossless math downstream"),
    ),
)

register_explainer(
    "polarity_normalize",
    index="2.2",
    deep_dive=(
        "<p><strong>What:</strong> Forces one convention &mdash; <em>hot = bright (high value)</em> &mdash; whatever the camera saved. This is only the grayscale-intensity axis (white-hot vs. black-hot, i.e. does a high pixel mean hot or cold); it is <em>not</em> false-colour/palette handling, since the frame is already single-channel grayscale by this point.</p>"
        "<p><strong>How:</strong> Polarity can be set explicitly (<code>white_hot</code> / <code>black_hot</code>); a black-hot frame is inverted (<code>255 &minus; value</code>), a white-hot one is left as-is. In <code>auto</code> mode it instead guesses from the pixel-distribution <em>skew</em>: a thermal scene is mostly cool background with a small hot tail, so white-hot frames are right-skewed (skew &ge; 0) and black-hot frames are left-skewed. Note <code>auto</code> is heuristic only &mdash; skew also tracks scene content (a mostly-warm frame is left-skewed too), so a known corpus is best pinned to an explicit setting.</p>"
        "<p><strong>Why it matters:</strong> Every downstream step &mdash; clipping, MAD normalization, the upper-tail z-score scorer &mdash; assumes hot is high. Without this, a black-hot frame's anomalies point the wrong way and the scorer finds nothing.</p>"
    ),
    impl=(
        ("<code>_resolve_polarity()</code> &rarr; <code>_polarity_normalize()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("skew from <code>ndarray.mean()</code>, <code>ndarray.std()</code>, <code>(x**3).mean()</code>", "numpy"),
        ("inversion <code>255.0 - gray</code> (array arithmetic)", "numpy"),
    ),
    params=(
        ("<code>preprocess.polarity</code>", "<code>\"white_hot\"</code> (default) | <code>\"black_hot\"</code> | <code>\"auto\"</code>", "config-tunable"),
        ("skew decision threshold", "<code>0.0</code> (fixed)", "skew &ge; 0 &rarr; white_hot, else black_hot (auto mode)"),
        ("flat-frame fallback", "<code>std == 0 &rarr; white_hot</code> (fixed)", "avoids undefined skew"),
        ("black-hot inversion pivot", "<code>255.0 - gray</code> (fixed)", "8-bit range pivot"),
    ),
)

register_explainer(
    "mask_valid_region",
    index="2.3",
    deep_dive=(
        "<p><strong>What:</strong> Builds a boolean valid-mask marking real scene vs. junk: a border ring (camera framing, burned-in scale bars) plus saturated extremes (pure white/black timestamps, colour bars, logos).</p>"
        "<p><strong>Why it matters:</strong> The robust statistics in the next two steps are computed <em>only</em> over valid pixels. A burned-in white temperature label is the brightest thing in the frame; if it leaked into the stats it would blow out the percentiles and the median/MAD and mis-normalize the whole image. The mask protects the statistics.</p>"
    ),
    impl=(
        ("<code>_mask()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("<code>numpy.ones(dtype=bool)</code> + boolean indexing &amp; comparisons", "numpy"),
    ),
    params=(
        ("<code>preprocess.border_fraction</code>", "<code>0.02</code> (default)", "ring width as fraction of each dimension"),
        ("<code>preprocess.overlay_saturation_low</code>", "<code>1.0</code> (default)", "keep pixels strictly above"),
        ("<code>preprocess.overlay_saturation_high</code>", "<code>254.0</code> (default)", "keep pixels strictly below"),
    ),
)

register_explainer(
    "robust_clip",
    index="2.4",
    deep_dive=(
        "<p><strong>What:</strong> Computes low/high percentiles (e.g. P1/P99) <em>over valid pixels only</em>, then clips the whole image to that range.</p>"
        "<p><strong>Why it matters:</strong> It tames extreme outliers (a hot dead pixel, a sun glint) <em>before</em> normalization so they don't distort the scale. Percentiles are used instead of min/max precisely because they resist outliers. A flat region is given a unit span so the next step can't divide by zero.</p>"
    ),
    impl=(
        ("<code>_robust_clip()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("<code>numpy.percentile()</code>", "numpy"),
        ("<code>numpy.clip()</code>", "numpy"),
    ),
    params=(
        ("<code>preprocess.clip_percentiles</code>", "<code>[1.0, 99.0]</code> (default, P1&ndash;P99)", "computed over valid pixels only"),
        ("degenerate-range guard", "<code>p_hi = p_lo + 1.0</code> if <code>p_hi &le; p_lo</code> (fixed)", "unit span on flat regions"),
    ),
)

register_explainer(
    "robust_normalize",
    index="2.5",
    deep_dive=(
        "<p><strong>What:</strong> Converts pixels into robust, z-score-like units: <code>(value &minus; median) / (mad_scale &times; MAD)</code>, computed over valid pixels.</p>"
        "<p><strong>Why it matters:</strong> This is the heart of the &ldquo;local-relative, no literals&rdquo; design. Median and MAD (median absolute deviation) are immune to the few hot anomaly pixels you're hunting &mdash; mean/std would let anomalies inflate the baseline and hide themselves. The output unit is &ldquo;MADs above this frame's own typical level,&rdquo; which makes the scorer scale-free: an anomaly is defined relative to <em>this</em> frame's background spread, not an absolute temperature. This array becomes the <code>faithful</code> signal.</p>"
    ),
    impl=(
        ("<code>_robust_normalize()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("<code>numpy.median()</code>, <code>numpy.abs()</code> (MAD)", "numpy"),
    ),
    params=(
        ("<code>preprocess.mad_scale</code>", "<code>1.4826</code> (default)", "MAD&rarr;std consistency constant; 1 unit &asymp; 1 &sigma; for Gaussian data"),
        ("divide-by-zero guard", "<code>scale = 1.0</code> when <code>MAD == 0</code> (fixed)", "leaves a centered signal on flat regions"),
    ),
)

register_explainer(
    "denoise",
    index="2.6",
    deep_dive=(
        "<p><strong>What:</strong> Edge-preserving bilateral filter on the normalized signal.</p>"
        "<p><strong>Why bilateral specifically:</strong> A Gaussian blur would smear out the faint, small warm patches that are the actual targets. A bilateral filter smooths only across pixels of similar value, killing speckle noise while preserving hotspot edges and faint warm boundaries. Its <code>sigma_color</code> is expressed in the MAD-normalized units of this stage, not raw 0&ndash;255. The result is the final <code>faithful</code> signal.</p>"
    ),
    impl=(
        ("<code>_denoise()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("<code>cv2.bilateralFilter(d, sigmaColor, sigmaSpace)</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>preprocess.denoise.diameter</code>", "<code>5</code> (default) &rarr; cv2 <code>d</code>", "pixel neighbourhood diameter"),
        ("<code>preprocess.denoise.sigma_color_norm</code>", "<code>1.5</code> (default) &rarr; cv2 <code>sigmaColor</code>", "in MAD-normalized units, not 0&ndash;255"),
        ("<code>preprocess.denoise.sigma_space</code>", "<code>5.0</code> (default) &rarr; cv2 <code>sigmaSpace</code>", "spatial extent of the filter"),
    ),
)

register_explainer(
    "clahe",
    index="2.7",
    deep_dive=(
        "<p><strong>What:</strong> A <em>parallel</em> branch (not in series): rescales the faithful signal to <code>uint8</code>, runs Contrast Limited Adaptive Histogram Equalization in local tiles, and returns a <code>[0,1]</code> layer.</p>"
        "<p><strong>Why it matters:</strong> CLAHE amplifies low-contrast detail per tile and surfaces the faint diffuse warm patches that would be missed in the faithful signal; the clip-limit stops it over-amplifying pure noise. It is kept parallel because it distorts true magnitudes &mdash; good for <em>detection</em>, bad for <em>measurement</em>. Hence the two-signal output: <code>faithful</code> for honest scoring, <code>clahe</code> for sensitivity.</p>"
    ),
    impl=(
        ("<code>_clahe()</code>", "thermal_anomaly/preprocess.py (this project)"),
        ("rescale via <code>numpy.clip()</code>, <code>.min()/.max()</code>, <code>.astype(uint8)</code>", "numpy"),
        ("<code>cv2.createCLAHE(clipLimit, tileGridSize)</code> &rarr; <code>.apply()</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>preprocess.clahe.clip_limit</code>", "<code>2.0</code> (default) &rarr; cv2 <code>clipLimit</code>", "contrast cap; limits noise amplification"),
        ("<code>preprocess.clahe.tile_grid</code>", "<code>[8, 8]</code> (default) &rarr; cv2 <code>tileGridSize</code>", "local equalization grid"),
        ("rescale setup", "valid-pixel <code>min/max</code> &rarr; <code>[0,1]</code> &rarr; <code>&times;255</code> uint8 &rarr; <code>&divide;255</code> float (fixed)", "CLAHE requires 8-bit input"),
    ),
)


# ---------------------------------------------------------------------------
# Stage 2.5 — register (RGB↔thermal homography, ADR-0009)
# ---------------------------------------------------------------------------

register_explainer(
    "register_homography",
    index="R.1",
    deep_dive=(
        "<p><strong>What:</strong> Estimates the homography <code>H</code> that maps RGB pixel coordinates into thermal pixel space, so an RGB-space panel mask (the SAM-on-RGB source) can be warped onto the thermal frame.</p>"
        "<p><strong>How:</strong> The <code>ecc_edges</code> method resizes RGB to the thermal grid, builds cross-modal Canny edge maps (RGB and thermal share panel-frame edges even though intensities are uncorrelated), and runs ECC with a homography motion model; the resize scale is folded back so <code>H</code> maps original RGB coordinates. The <code>correspondences</code> method fits <code>H</code> directly from hand-clicked RGB↔thermal point pairs. The overlay draws thermal edges (green) against warped-RGB edges (magenta); coincident edges go white.</p>"
        "<p><strong>Why it matters:</strong> This is the riskiest new component (ADR-0009 Q2 gate). A naive resize/paste of the RGB mask is wrong — the FOVs and resolutions differ. If <code>H</code> is unstable across frames or the reprojection error is large, the fallback is to segment directly on thermal. Estimation is advisory: a non-converged fit returns a flagged scale-only <code>H</code>, never crashing the run.</p>"
    ),
    impl=(
        ("<code>estimate_homography()</code> &rarr; <code>registration_overlay()</code>", "thermal_anomaly/register.py (this project)"),
        ("<code>cv2.Canny()</code>, <code>cv2.findTransformECC(MOTION_HOMOGRAPHY)</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.findHomography(RANSAC)</code>, <code>cv2.warpPerspective()</code>, <code>cv2.perspectiveTransform()</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>register.method</code>", "<code>\"ecc_edges\"</code> (default)", "auto edge-ECC, or \"correspondences\" for hand-clicked pairs"),
        ("<code>register.edge.canny_low/high</code>", "<code>50</code> / <code>150</code> (default)", "cross-modal edge-map thresholds"),
        ("<code>register.edge.blur_sigma</code>", "<code>1.5</code> (default)", "widen edges so ECC has a smoother basin"),
        ("<code>register.ecc.max_iterations</code>", "<code>200</code> (default)", "ECC iterations before scale-only fallback"),
        ("<code>register.ecc.epsilon</code>", "<code>1e-6</code> (default)", "ECC correlation-increment convergence"),
        ("<code>register.correspondences</code>", "<code>[]</code> (default)", "RGB↔thermal pairs; supply the Q2 reprojection-error metric"),
    ),
)


# ---------------------------------------------------------------------------
# Stage 3 — segment (+ geometry prototype sub-steps)
# ---------------------------------------------------------------------------

register_explainer(
    "backend_intensity_band",
    index="3.1",
    deep_dive=(
        "<p><strong>What:</strong> Finds panel area by Otsu-thresholding the CLAHE layer, then cleaning the mask morphologically.</p>"
        "<p><strong>How:</strong> The <code>[0,1]</code> CLAHE signal is rescaled to <code>uint8</code>; an Otsu threshold is computed <em>over valid pixels only</em> and applied to the whole frame; the result is intersected with the valid mask, then morphologically closed (fill holes) and opened (drop specks).</p>"
        "<p><strong>Why it matters:</strong> Panels are the brighter, consistent regions in the equalized layer, and Otsu picks a data-driven split with <em>no literal threshold</em>. This is one of two backends; segmentation is advisory &mdash; detection never requires it (ADR-0002).</p>"
    ),
    impl=(
        ("<code>IntensityBandSegmenter.panel_mask()</code>", "thermal_anomaly/segment.py (this project)"),
        ("<code>cv2.threshold(..., cv2.THRESH_BINARY + cv2.THRESH_OTSU)</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.morphologyEx(MORPH_CLOSE)</code> &rarr; <code>MORPH_OPEN</code>, <code>cv2.getStructuringElement(MORPH_ELLIPSE)</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>segment.intensity_band.morph_kernel</code>", "<code>5</code> (default)", "elliptical close/open kernel size"),
        ("Otsu threshold", "data-derived over valid pixels (fixed algorithm)", "no literal threshold"),
    ),
)

register_explainer(
    "backend_geometric",
    index="3.2",
    deep_dive=(
        "<p><strong>What:</strong> Finds panel framing from edges: Canny edge detection closed into filled rectangular regions.</p>"
        "<p><strong>How:</strong> CLAHE&rarr;<code>uint8</code>, Canny edges, morphological close (×2 iterations) to bridge outlines into solid framing, then open to drop edge debris; intersected with the valid mask.</p>"
        "<p><strong>Why it matters:</strong> Panels have strong rectilinear edges, so an edge-and-close path catches structure the intensity backend can miss. The two backends are OR-fused, trading precision for recall of panel area.</p>"
    ),
    impl=(
        ("<code>GeometricSegmenter.panel_mask()</code>", "thermal_anomaly/segment.py (this project)"),
        ("<code>cv2.Canny(low, high)</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.morphologyEx(MORPH_CLOSE, iterations=2)</code> &rarr; <code>MORPH_OPEN</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>segment.geometric.canny_low</code>", "<code>50</code> (default)", "Canny lower hysteresis threshold"),
        ("<code>segment.geometric.canny_high</code>", "<code>150</code> (default)", "Canny upper hysteresis threshold"),
        ("<code>segment.geometric.morph_kernel</code>", "<code>5</code> (default)", "close/open kernel size"),
        ("close iterations", "<code>2</code> (fixed)", "bridge edge outlines into framing"),
    ),
)

register_explainer(
    "segment_frame",
    index="3.3-3.4",
    deep_dive=(
        "<p><strong>What:</strong> OR-fuses the backend masks, extracts validated quadrilateral modules, computes a confidence, and degrades to full-frame mode when confidence is too low.</p>"
        "<p><strong>How:</strong> Backend masks are unioned; connected components are filtered by area-fraction and aspect, each fitted to a quad (polygon approximation + IoU acceptance) with an inset &ldquo;face&rdquo; mask; confidence = accepted module pixels / valid pixels. If no module survives or confidence &lt; <code>min_confidence</code>, it falls back to a full-frame mask flagged <code>degraded</code>.</p>"
        "<p><strong>Why it matters:</strong> Scoring must keep running even when panels are uncertain (ADR-0002), but the trace exposes the fallback. The face mask is what mandatory panel-gating uses downstream.</p>"
    ),
    impl=(
        ("<code>segment_frame()</code> &rarr; <code>_extract_modules()</code> &rarr; <code>extract_module_components()</code>", "thermal_anomaly/segment.py (this project)"),
        ("<code>cv2.connectedComponentsWithStats()</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>fit_component_quads()</code>, <code>best_quad_fit()</code>, <code>rasterize_polygon()</code>, <code>inset_polygon()</code>", "thermal_anomaly/geometry.py (this project)"),
    ),
    params=(
        ("<code>segment.backends</code>", "<code>[\"intensity_band\", \"geometric\"]</code> (default)", "which backends are OR-fused"),
        ("<code>segment.min_confidence</code>", "<code>0.3</code> (default)", "below &rarr; degraded full-frame mode"),
        ("<code>segment.module_aspect_max</code>", "<code>6.0</code> (default)", "reject implausibly elongated components"),
        ("<code>segment.intensity_band.min/max_module_area_frac</code>", "<code>0.002</code> / <code>0.6</code> (default)", "component area gate (fraction of frame)"),
        ("<code>segment.module_geometry.approx_epsilon_frac</code>", "<code>0.02</code> (default)", "polygon-approximation tolerance"),
        ("<code>segment.module_geometry.accept_iou</code>", "<code>0.9</code> (default)", "min quad-fit IoU to accept a module"),
        ("<code>segment.module_geometry.face_inset_px</code>", "<code>2.0</code> (default)", "inset for the gated face mask"),
        ("<code>segment.module_geometry.skip_border_clipped</code>", "<code>true</code> (default)", "drop components touching the image border"),
    ),
)

register_explainer(
    "sam_rgb_masks",
    index="3.6",
    deep_dive=(
        "<p><strong>What:</strong> Records the ADR-0009 Q1 gate output from the SAM-on-RGB backend as a normalized, per-frame artifact before any RGB&rarr;thermal transfer.</p>"
        "<p><strong>How:</strong> The artifact carries the backend and prompt that produced the masks, mask count, area-fraction distribution, percent of masks passing quad plausibility, optional IoU distribution against hand-marked panels, and any operator notes. If no hand-marked panel labels are available, IoU is explicitly <code>null</code>.</p>"
        "<p><strong>Why it matters:</strong> Q1 must judge whether SAM isolates clean per-module panel masks without requiring a real SAM model in tests or report rendering. Keeping this machine-readable shape separate from the legacy fused-mask confidence prevents raw SAM outputs from being hidden inside the old classical segmentation contract.</p>"
    ),
    impl=(
        ("<code>sam_rgb_masks_artifact()</code>", "thermal_anomaly/trace_explain.py (this project)"),
        ("future SAM backend per-module mask list", "thermal_anomaly/segment.py (future integration)"),
    ),
    params=(
        ("<code>backend</code>", "SAM implementation/model identifier", "compare SAM 3/SAM 2.1 or checkpoint variants"),
        ("<code>prompt</code>", "text, exemplar, box, or automatic-mask prompt description", "keeps prompt A/B results comparable"),
        ("<code>mask_area_fractions</code>", "per-mask area / RGB-frame area", "catches over-broad sky/grass/post masks and under-segmentation"),
        ("<code>quad_plausible</code>", "per-mask post-filter result", "tracks geometric plausibility independent of anomaly scoring"),
        ("<code>iou_to_hand_marked_panels</code>", "distribution or <code>null</code>", "Q1 labeled-frame check when annotations exist"),
    ),
)

register_explainer(
    "geometry_extract_components",
    index="3.5",
    deep_dive=(
        "<p><strong>What:</strong> Reopen raw connected components from the segmented panel-face mask for geometry review.</p>"
        "<p><strong>How:</strong> The prototype reuses the already-executed segmentation output, then runs connected-components again without the production acceptance filters so every candidate blob can be inspected.</p>"
        "<p><strong>Why it matters:</strong> This keeps the geometry experiment tied to the real pipeline result while avoiding any effect on production scoring.</p>"
    ),
    impl=(
        ("<code>extract_module_components()</code>", "thermal_anomaly/segment.py (this project)"),
        ("<code>cv2.connectedComponentsWithStats()</code>", "opencv-python-headless (imported as cv2)"),
        ("boolean mask assembly / bbox math", "numpy"),
    ),
    params=(
        ("component filters", "prototype uses <code>apply_filters=false</code> (fixed)", "show every connected blob for review, not only production-accepted modules"),
        ("input mask", "<code>segment.panel_mask</code> from the executed pipeline", "prototype runs on the real segmentation output"),
    ),
)

register_explainer(
    "geometry_fit_quads",
    index="3.6",
    deep_dive=(
        "<p><strong>What:</strong> Fit classical quadrilateral candidates to each component and compare them to the component mask via IoU.</p>"
        "<p><strong>How:</strong> For each component, run both <code>minAreaRect</code> and <code>approxPolyDP</code>, rasterize the resulting quads, compute mask-vs-quad IoU, and keep the best fit for overlay review.</p>"
        "<p><strong>Why it matters:</strong> This is the practical ADR-0008 checkpoint: if real oblique panels fit clean quads, the classical path is justified; if not, that is evidence to revisit the approach before promoting rectification into production.</p>"
    ),
    impl=(
        ("<code>fit_component_quads()</code> &rarr; <code>best_quad_fit()</code>", "thermal_anomaly/geometry.py (this project)"),
        ("<code>cv2.findContours()</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.minAreaRect()</code> / <code>cv2.boxPoints()</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.approxPolyDP()</code> / <code>cv2.arcLength()</code>", "opencv-python-headless (imported as cv2)"),
        ("rasterize + IoU helpers", "thermal_anomaly/geometry.py (this project)"),
    ),
    params=(
        ("<code>segment.module_geometry.approx_epsilon_frac</code>", "<code>0.02</code> (default)", "<code>approxPolyDP</code> epsilon as contour-perimeter fraction"),
        ("<code>segment.module_geometry.accept_iou</code>", "<code>0.9</code> (default)", "minimum mask-vs-quad IoU to consider a fit acceptable"),
        ("candidate methods", "<code>minAreaRect</code> + <code>approxPolyDP</code> (fixed)", "classical-first comparison, best IoU wins"),
    ),
)

register_explainer(
    "geometry_rectify_quads",
    index="3.7",
    deep_dive=(
        "<p><strong>What:</strong> Perspective-warp accepted quads into canonical rectangles and save rectified review crops.</p>"
        "<p><strong>How:</strong> The accepted quad corners define a homography via <code>getPerspectiveTransform</code>, then <code>warpPerspective</code> produces a rectified CLAHE crop and a matching rectified mask.</p>"
        "<p><strong>Why it matters:</strong> This shows, on the actual frame, whether rectification materially cleans up panel geometry enough to justify a future true cell-grid scorer.</p>"
    ),
    impl=(
        ("<code>warp_quad()</code>", "thermal_anomaly/geometry.py (this project)"),
        ("<code>cv2.getPerspectiveTransform()</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>cv2.warpPerspective()</code>", "opencv-python-headless (imported as cv2)"),
        ("rectified artifact writing via <code>_write_named_png()</code>", "thermal_anomaly/cli.py (this project)"),
    ),
    params=(
        ("rectified size", "max(top,bottom) × max(left,right) edge lengths (fixed)", "preserve the largest measured quad extent in each axis"),
        ("CLAHE crop input", "<code>pre.clahe</code> (fixed)", "gives a visually stable review surface"),
        ("mask interpolation", "<code>cv2.INTER_NEAREST</code> (fixed)", "keeps the rectified mask binary"),
    ),
)


# ---------------------------------------------------------------------------
# Stage 4 — score
# ---------------------------------------------------------------------------

register_explainer(
    "channel_zscore",
    index="4.1",
    deep_dive=(
        "<p><strong>What:</strong> The workhorse channel &mdash; a per-module robust upper-tail z-score on the faithful signal.</p>"
        "<p><strong>How:</strong> For each module face, take the median and MAD of its own pixels, form <code>z = (signal &minus; median) / MAD</code>, keep only the hot tail (<code>z &ge; 0</code>), and flag pixels where <code>z &ge; z_thresh</code>. The score map is the max local z.</p>"
        "<p><strong>Why it matters:</strong> Scoring is <em>local-relative</em> (ADR-0003): an anomaly is bright versus its <em>own module's</em> neighbours, never the global brightest pixel (which would fire on the warm figure/grass). MAD makes the baseline robust to the anomaly itself; the upper tail reflects hot-only targets.</p>"
    ),
    impl=(
        ("<code>ZScoreScorer.channel()</code> &rarr; <code>_module_pixels()</code>", "thermal_anomaly/score.py (this project)"),
        ("<code>numpy.median()</code>, <code>numpy.abs()</code> (MAD), <code>numpy.clip()</code>, <code>numpy.where()</code>, <code>numpy.maximum()</code>", "numpy"),
    ),
    params=(
        ("<code>score.zscore.z_thresh</code>", "<code>3.5</code> (default)", "MADs above module median to flag a hit"),
        ("<code>score.signal</code>", "<code>\"faithful\"</code> (default) | <code>\"clahe\"</code>", "which signal the channel reads"),
        ("divide-by-zero guard", "<code>scale = 1.0</code> when <code>MAD == 0</code> (fixed)", "flat module"),
    ),
)

register_explainer(
    "channel_white_tophat",
    index="4.2",
    deep_dive=(
        "<p><strong>What:</strong> Morphological white top-hat on the CLAHE layer to surface small bright features.</p>"
        "<p><strong>How:</strong> Top-hat = image &minus; morphological opening with an elliptical kernel, normalized to <code>[0,1]</code>; scored inside the panel mask; pixels above <code>thresh</code> are hits.</p>"
        "<p><strong>Why it matters:</strong> Top-hat isolates bright structures <em>smaller than the kernel</em> &mdash; exactly small hotspots &mdash; while removing slow background gradients. The CLAHE layer gives a stable range for an absolute threshold. Default-fused alongside z-score.</p>"
    ),
    impl=(
        ("<code>WhiteTopHatScorer.channel()</code>", "thermal_anomaly/score.py (this project)"),
        ("<code>cv2.morphologyEx(MORPH_TOPHAT)</code>, <code>cv2.getStructuringElement(MORPH_ELLIPSE)</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("<code>score.white_tophat.kernel</code>", "<code>9</code> (default)", "structuring-element size (max feature size)"),
        ("<code>score.white_tophat.thresh</code>", "<code>0.18</code> (default)", "hit threshold on the <code>[0,1]</code> top-hat"),
        ("input signal", "CLAHE layer (fixed)", "stable range for an absolute threshold"),
    ),
)

register_explainer(
    "channel_otsu",
    index="4.3",
    deep_dive=(
        "<p><strong>What:</strong> A per-region Otsu split inside each module &mdash; computed and recorded, but <em>not</em> fused by default.</p>"
        "<p><strong>How:</strong> Each module's pixels are rescaled to <code>uint8</code> over their own min/max; an Otsu threshold splits them; pixels above are hits, scored by normalized intensity.</p>"
        "<p><strong>Why it matters:</strong> It is the <em>parameter-free anti-overfit hedge</em> (ADR-0003): no tunable threshold to overfit, kept as a cross-check off the default fused mask. Opt in via <code>score.fuse_channels</code>.</p>"
    ),
    impl=(
        ("<code>OtsuScorer.channel()</code>", "thermal_anomaly/score.py (this project)"),
        ("<code>cv2.threshold(..., THRESH_OTSU)</code>", "opencv-python-headless (imported as cv2)"),
    ),
    params=(
        ("(no tunable parameters)", "Otsu is parameter-free (fixed)", "the anti-overfit hedge"),
        ("fusion", "NOT in <code>score.fuse_channels</code> by default", "recorded, opt-in to fuse"),
    ),
)

register_explainer(
    "channel_cell_grid",
    index="4.4",
    deep_dive=(
        "<p><strong>What:</strong> Approximate per-cell grid: adaptive tiles inside each module bbox, each scored against its neighbours.</p>"
        "<p><strong>How:</strong> Tile counts derive from <code>target_tile_px</code> (clamped to min/max rows&amp;cols); each tile's mean over the face mask is compared to its 3×3 neighbours via a robust z (neighbour median/MAD); tiles with <code>z &ge; z_thresh</code> are hits.</p>"
        "<p><strong>Why it matters:</strong> Recovers a solar-cell-shaped signal without an exact cell layout (segmentation does not recover true cell boundaries). Catches one warm cell among cool ones. Not fused by default.</p>"
    ),
    impl=(
        ("<code>CellGridScorer.channel()</code>", "thermal_anomaly/score.py (this project)"),
        ("<code>numpy.linspace()</code>, <code>numpy.median()</code>, <code>numpy.abs()</code>, <code>numpy.std()</code>, <code>numpy.maximum()</code>", "numpy"),
    ),
    params=(
        ("<code>score.cell_grid.target_tile_px</code>", "<code>14</code> (default)", "nominal tile size"),
        ("<code>score.cell_grid.min_tiles_per_axis</code>", "<code>2</code> (default)", "lower bound on grid resolution"),
        ("<code>score.cell_grid.max_rows</code> / <code>max_cols</code>", "<code>12</code> / <code>24</code> (default)", "upper bound on grid resolution"),
        ("<code>score.cell_grid.z_thresh</code>", "<code>2.5</code> (default)", "tile-vs-neighbour z to flag a hit"),
        ("fusion", "NOT fused by default", "opt-in via <code>fuse_channels</code> / <code>--methods</code>"),
    ),
)

register_explainer(
    "channel_patchcore",
    index="4.7",
    deep_dive=(
        "<p><strong>What:</strong> A thin PatchCore-style memory-bank scorer (off by default): patches scored by distance to the nearest <em>normal</em>-panel patch.</p>"
        "<p><strong>How:</strong> Loads a prebuilt bank (<code>thermal-anomaly patchcore-build</code>), extracts panel-area patches, scores each by L2 distance to its nearest bank patch, normalized by the 99th-percentile distance; anomaly = far from every normal patch.</p>"
        "<p><strong>Why it matters:</strong> &ldquo;Model normal, flag the rest&rdquo; matches the positive-scarce data (ADR-0004). This is a backbone-free raw-pixel version; prefer a full <code>anomalib</code> integration when a pretrained backbone is warranted.</p>"
    ),
    impl=(
        ("<code>PatchCoreScorer.channel()</code> (bank from <code>thermal-anomaly patchcore-build</code>)", "thermal_anomaly/score.py (this project)"),
        ("nearest-neighbour L2 distance + percentile normalize", "numpy"),
    ),
    params=(
        ("<code>score.patchcore.bank_path</code>", "<code>null</code> (default)", "must point at a built bank to enable"),
        ("<code>score.patchcore.patch_size</code>", "<code>8</code> (default)", "patch side length"),
        ("<code>score.patchcore.bank_size</code>", "<code>256</code> (default)", "subsampled memory-bank size"),
        ("<code>score.patchcore.anomaly_thresh</code>", "<code>0.5</code> (default)", "normalized-distance hit threshold"),
    ),
)

register_explainer(
    "score_frame",
    index="4.5",
    deep_dive=(
        "<p><strong>What:</strong> OR-fuses the resolved channel hits inside the segmented panel, then extracts connected hot candidates.</p>"
        "<p><strong>How:</strong> Hit masks for the fused channels are unioned and the score map is their pixelwise max; the union is intersected with the panel mask (gating); connected components are filtered by area-fraction and turned into <code>Candidate</code>s carrying peak/mean z and per-channel scores.</p>"
        "<p><strong>Why it matters:</strong> <em>Panel-gating is mandatory</em> (ADR-0003): off-panel bright objects (the canonical false-positive figure) are suppressed. OR-fusion favours recall; each candidate keeps all channel evidence for transparency.</p>"
    ),
    impl=(
        ("<code>score_frame()</code>", "thermal_anomaly/score.py (this project)"),
        ("<code>cv2.connectedComponentsWithStats()</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>numpy.maximum()</code>, <code>numpy.where()</code>; panel gating <code>fused &amp;= seg.panel_mask</code>", "numpy"),
    ),
    params=(
        ("<code>score.fuse_channels</code>", "<code>[\"zscore\", \"white_tophat\"]</code> (default)", "the main method switch"),
        ("<code>score.min_candidate_area_frac</code>", "<code>3e-05</code> (default)", "drop specks below this area"),
        ("<code>score.max_candidate_area_frac</code>", "<code>0.25</code> (default)", "drop blobs above this area"),
        ("panel gating", "<code>fused &amp;= seg.panel_mask</code> (fixed, mandatory)", "suppress off-panel objects (ADR-0003)"),
    ),
)


# ---------------------------------------------------------------------------
# Stage 5 — characterize
# ---------------------------------------------------------------------------

register_explainer(
    "characterize_polarity",
    index="5.1",
    deep_dive=(
        "<p><strong>What:</strong> Tags every detection with polarity <code>hot</code> &mdash; a constant single channel.</p>"
        "<p><strong>Why it matters:</strong> Detection is hot/one-sided (ADR-0003); there is no cold channel, so polarity is fixed rather than inferred.</p>"
    ),
    impl=(
        ("<code>POLARITY</code> constant, set in <code>characterize_frame()</code>", "thermal_anomaly/characterize.py (this project)"),
    ),
    params=(
        ("polarity", "<code>\"hot\"</code> (fixed constant)", "single channel; not configurable (ADR-0003)"),
    ),
)

register_explainer(
    "characterize_extent",
    index="5.2",
    deep_dive=(
        "<p><strong>What:</strong> Assigns a geometry-derived extent bucket per detection: <code>hot-spot</code> / <code>multi-hotspot</code> / <code>diffuse-patch</code> / <code>partial-band</code> / <code>module-wide</code> (or degraded <code>hot-spot</code> / <code>region</code> / <code>large-region</code>).</p>"
        "<p><strong>How:</strong> From the candidate's fractional area within its module and its bbox aspect ratio, compared to config thresholds. In degraded frames (no module mask) it uses absolute frame-area fractions and flags <code>low_confidence_taxonomy</code>.</p>"
        "<p><strong>Why it matters:</strong> Extent is <em>described, not hard-classified</em> (ADR-0001), and uses no literals &mdash; everything is relative to the module's own area.</p>"
    ),
    impl=(
        ("<code>_extent_bucket()</code>", "thermal_anomaly/characterize.py (this project)"),
        ("fractional-area + aspect comparisons (plain Python / arithmetic)", "Python standard library"),
    ),
    params=(
        ("<code>characterize.extent.hotspot_max_frac</code>", "<code>0.02</code> (default)", "&le; &rarr; hot-spot"),
        ("<code>characterize.extent.multi_hotspot_max_frac</code>", "<code>0.08</code> (default)", "&le; &rarr; multi-hotspot"),
        ("<code>characterize.extent.diffuse_max_frac</code>", "<code>0.25</code> (default)", "&le; &rarr; diffuse-patch, else module-wide"),
        ("<code>characterize.extent.band_aspect_min</code>", "<code>3.0</code> (default)", "aspect &ge; &rarr; partial-band"),
        ("<code>characterize.extent.degraded_hotspot_max_frac</code> / <code>degraded_region_max_frac</code>", "<code>0.0005</code> / <code>0.01</code> (default)", "absolute frame-area buckets in degraded mode"),
    ),
)

register_explainer(
    "characterize_severity",
    index="5.3",
    deep_dive=(
        "<p><strong>What:</strong> Computes a continuous severity score <code>intensity^a × extent^b</code> per detection (intensity = peak local z, dominant).</p>"
        "<p><strong>Why it matters:</strong> Severity is continuous and intensity-led (ADR-0001); the raw score and all axes are always recorded. The persistence axis is seeded at <code>1.0</code> and only overwritten by the run-level temporal pass.</p>"
    ),
    impl=(
        ("<code>_severity_score()</code>", "thermal_anomaly/characterize.py (this project)"),
        ("<code>intensity ** a * extent ** b</code> (arithmetic)", "Python standard library"),
    ),
    params=(
        ("<code>characterize.severity.intensity_weight</code>", "<code>1.0</code> (default) = exponent a", "intensity is dominant"),
        ("<code>characterize.severity.extent_weight</code>", "<code>0.25</code> (default) = exponent b", "extent is secondary"),
        ("persistence axis", "<code>1.0</code> seed (fixed)", "overwritten by run-level temporal pass"),
    ),
)

register_explainer(
    "characterize_severity_buckets",
    index="5.4",
    deep_dive=(
        "<p><strong>What:</strong> Cuts the continuous severity scores into <code>low</code> / <code>med</code> / <code>high</code> using corpus-percentile cut-points (or a config override).</p>"
        "<p><strong>Why it matters:</strong> This is a <em>run-level</em> pass &mdash; the cut-points need every detection's score across the corpus, so a single frame can't define them. The demo uses this frame's detections as a stand-in corpus.</p>"
    ),
    impl=(
        ("<code>severity_cut_points()</code> &rarr; <code>severity_bucket()</code>", "thermal_anomaly/characterize.py (this project)"),
        ("<code>numpy.percentile()</code>", "numpy"),
    ),
    params=(
        ("<code>characterize.severity.percentiles</code>", "<code>[50, 80]</code> (default)", "low/med and med/high cut percentiles"),
        ("<code>characterize.severity.cut_points</code>", "<code>null</code> (default)", "explicit override of the percentiles"),
        ("scope", "run-level pass (fixed)", "needs the whole corpus of scores"),
    ),
)

register_explainer(
    "characterize_rgb_tag",
    index="5.5",
    deep_dive=(
        "<p><strong>What:</strong> Tags each detection <code>thermal_only</code> or <code>visible_in_both</code> by cross-checking the paired RGB frame.</p>"
        "<p><strong>How:</strong> Reads the visible image, measures grayscale standard deviation inside the candidate bbox, and tags <code>visible_in_both</code> when it exceeds the threshold. <code>rgb_paired</code> records whether a visible frame was even available.</p>"
        "<p><strong>Why it matters:</strong> A thermal-only electrical fault leaves the surface unremarkable in visible light; a cosmetic/surface feature shows in both (evaluation pillar 4). It is a round-1 heuristic.</p>"
    ),
    impl=(
        ("<code>_rgb_visibility()</code>", "thermal_anomaly/characterize.py (this project)"),
        ("<code>cv2.imdecode(..., IMREAD_GRAYSCALE)</code>", "opencv-python-headless (imported as cv2)"),
        ("<code>ndarray.std()</code>", "numpy"),
    ),
    params=(
        ("<code>characterize.rgb_cross_check_threshold</code>", "<code>15.0</code> (default)", "grayscale std (0&ndash;255) above &rarr; visible_in_both"),
        ("<code>rgb_paired</code>", "from <code>frame.has_rgb</code>", "whether a visible frame exists to check"),
    ),
)

register_explainer(
    "characterize_maps_to",
    index="5.6",
    deep_dive=(
        "<p><strong>What:</strong> Maps each extent bucket to an IEC/RaptorMaps class string via a config lookup, flagged heuristic.</p>"
        "<p><strong>Why it matters:</strong> Provides an industry-standard label for downstream consumers without asserting a verified classification (<code>maps_to_heuristic=true</code>).</p>"
    ),
    impl=(
        ("<code>cfg[\"maps_to\"].get(extent)</code> in <code>characterize_frame()</code>", "thermal_anomaly/characterize.py (this project)"),
    ),
    params=(
        ("<code>characterize.maps_to.*</code>", "extent &rarr; IEC class lookup table (config)", "e.g. hot-spot &rarr; \"Single hotspot (IEC: cell hotspot)\""),
        ("<code>maps_to_heuristic</code>", "<code>true</code> (fixed)", "flagged as heuristic, not verified"),
    ),
)
