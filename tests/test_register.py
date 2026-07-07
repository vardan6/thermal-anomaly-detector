"""Tests for RGB↔thermal registration (design §1 register, ADR-0009).

Cover the deterministic correspondence estimator, the ECC edge estimator on a
synthetic scaled pair, warp dtype handling, and the advisory non-converged paths.
"""

from __future__ import annotations

import numpy as np
import cv2

from thermal_anomaly.config import load_config
from thermal_anomaly.register import (
    estimate_homography,
    RegistrationNotConvergedError,
    registration_gate_artifact,
    registration_overlay,
    warp_rgb_to_thermal,
)


def _panel_image(w: int, h: int) -> np.ndarray:
    """Dark field with bright rectangular 'panels' — strong, matchable edges."""
    img = np.full((h, w), 20, dtype=np.uint8)
    step_x, step_y = w // 4, h // 3
    for cx in range(1, 3):
        for cy in range(1, 2):
            x, y = cx * step_x, cy * step_y
            cv2.rectangle(img, (x, y), (x + step_x - 6, y + step_y - 6), 230, -1)
            cv2.rectangle(img, (x, y), (x + step_x - 6, y + step_y - 6), 60, 2)
    return img


def _register_cfg(**over):
    cfg = dict(load_config()["register"])
    cfg.update(over)
    return cfg


def test_correspondences_recover_known_homography():
    # Thermal is a 0.5x scale of RGB → the true RGB→thermal map is scale-by-0.5.
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    pts_rgb = [(40, 30), (200, 30), (200, 160), (40, 160), (120, 90)]
    corr = [[x, y, x * 0.5, y * 0.5] for (x, y) in pts_rgb]
    cfg = _register_cfg(method="correspondences", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)

    assert result.converged
    assert result.method == "correspondences"
    assert result.max_reproj_error < 1.0
    # H maps an RGB point to its halved thermal location.
    mapped = cv2.perspectiveTransform(np.array([[[80.0, 60.0]]]), result.H)[0, 0]
    assert np.allclose(mapped, [40.0, 30.0], atol=1.0)


def test_correspondences_need_four_points():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="correspondences", correspondences=[[0, 0, 0, 0]])

    result = estimate_homography(rgb, thermal, cfg)
    artifact = registration_gate_artifact("track/frame", result)

    assert not result.converged
    assert any("correspondences" in n for n in result.notes)
    assert artifact["reproj_error_by_depth_band"] == {"near": None, "mid": None, "far": None}
    assert artifact["correspondence_count"] == 1
    assert artifact["gate_ready"] is False
    assert artifact["gate_status"] == "missing_reprojection_metrics"
    assert artifact["gate_readiness"]["missing_depth_bands"] == ["near", "mid", "far"]


def test_ecc_edges_aligns_scaled_pair():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    # Supply correspondences only for the gate metric; method stays ecc_edges.
    corr = [[x, y, x * 0.5, y * 0.5] for (x, y) in ((40, 30), (200, 160), (120, 90), (200, 30))]
    cfg = _register_cfg(method="ecc_edges", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)

    assert result.converged
    assert result.method == "ecc_edges"
    assert result.edge_overlap is not None and result.edge_overlap > 0.4
    assert result.max_reproj_error is not None and result.max_reproj_error < 5.0


def test_ecc_edges_cover_crops_rgb_when_aspect_ratios_differ():
    rgb = _panel_image(160, 90)
    thermal_size = (80, 64)
    scale = max(thermal_size[0] / 160, thermal_size[1] / 90)
    expected = np.array(
        [
            [scale, 0.0, (thermal_size[0] - (160 * scale)) / 2.0],
            [0.0, scale, (thermal_size[1] - (90 * scale)) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    thermal = cv2.warpPerspective(rgb, expected, thermal_size, flags=cv2.INTER_AREA)
    pts_rgb = [(40, 30), (120, 30), (120, 60), (40, 60)]
    pts_thermal = cv2.perspectiveTransform(
        np.array(pts_rgb, dtype=np.float64).reshape(-1, 1, 2), expected
    ).reshape(-1, 2)
    corr = [
        [float(x), float(y), float(tx), float(ty)]
        for (x, y), (tx, ty) in zip(pts_rgb, pts_thermal, strict=True)
    ]
    cfg = _register_cfg(method="ecc_edges", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)

    assert result.converged
    assert np.isclose(result.H[0, 0], result.H[1, 1], rtol=0.05)
    assert result.H[0, 2] < 0.0
    assert abs(result.H[1, 2]) < 2.0
    assert result.max_reproj_error is not None and result.max_reproj_error < 5.0


def test_ecc_edges_marks_low_overlap_non_converged():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges", min_edge_overlap=0.99)

    result = estimate_homography(rgb, thermal, cfg)

    assert not result.converged
    assert result.edge_overlap is not None
    assert result.edge_overlap < 0.99
    assert any("edge overlap" in note for note in result.notes)


def test_gate_artifact_has_machine_readable_shape():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    pts_rgb = [(40, 18), (200, 42), (120, 90), (40, 150), (200, 170), (120, 130)]
    corr = [[x, y, x * 0.5, y * 0.5] for (x, y) in pts_rgb]
    cfg = _register_cfg(method="correspondences", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)
    artifact = registration_gate_artifact("track/frame", result, inset_margin_px=2.0)

    assert set(artifact) == {
        "frame_id",
        "method",
        "H",
        "timing",
        "correspondence_count",
        "ransac_inlier_count",
        "mean_reproj_error_px",
        "max_reproj_error_px",
        "mean_residual_vector_px",
        "reproj_error_by_depth_band",
        "edge_overlap",
        "converged",
        "gate_ready",
        "gate_status",
        "gate_readiness",
        "threshold_comparison",
        "depth_band_threshold_comparison",
    }
    assert artifact["frame_id"] == "track/frame"
    assert artifact["method"] == "correspondences"
    assert len(artifact["H"]) == 3
    assert all(len(row) == 3 for row in artifact["H"])
    assert artifact["converged"] is True
    assert artifact["timing"] == {"status": "unknown", "offset_ms": None, "motion_px": None}
    assert artifact["correspondence_count"] == len(corr)
    assert artifact["ransac_inlier_count"] == len(corr)
    assert artifact["mean_residual_vector_px"] == [0.0, 0.0]
    assert artifact["gate_ready"] is True
    assert artifact["gate_status"] == "ready"
    assert artifact["threshold_comparison"] == {
        "metric": "max_reproj_error_px",
        "operator": "<",
        "threshold": "segment.module_geometry.face_inset_px",
        "threshold_px": 2.0,
        "actual_px": 0.0,
        "passed": True,
        "status": "pass",
    }
    assert all(
        comparison["passed"] is True
        for comparison in artifact["depth_band_threshold_comparison"].values()
    )
    assert all(
        band["mean_residual_vector_px"] == [0.0, 0.0]
        for band in artifact["reproj_error_by_depth_band"].values()
    )


def test_gate_artifact_marks_missing_correspondence_evidence():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges", correspondences=[])

    result = estimate_homography(rgb, thermal, cfg)
    artifact = registration_gate_artifact("track/frame", result, inset_margin_px=2.0)

    assert result.converged
    assert artifact["correspondence_count"] == 0
    assert artifact["gate_ready"] is False
    assert artifact["gate_status"] == "missing_correspondences"
    assert artifact["gate_readiness"]["reasons"] == [
        "missing_correspondences",
        "missing_depth_band_metrics",
    ]
    assert artifact["threshold_comparison"]["status"] == "missing_metric"
    assert artifact["threshold_comparison"]["passed"] is None


def test_gate_artifact_marks_partial_depth_band_evidence_and_threshold_failure():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    corr = [
        [40, 20, 20, 10],
        [200, 40, 100, 20],
        [40, 90, 20, 45],
        [200, 110, 112, 55],
    ]
    cfg = _register_cfg(method="ecc_edges", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)
    artifact = registration_gate_artifact("track/frame", result, inset_margin_px=0.01)

    assert artifact["gate_ready"] is False
    assert artifact["gate_status"] == "missing_depth_band_metrics"
    assert artifact["gate_readiness"]["missing_depth_bands"] == ["near"]
    assert artifact["threshold_comparison"]["status"] == "fail"
    assert artifact["threshold_comparison"]["passed"] is False
    assert artifact["depth_band_threshold_comparison"]["near"]["status"] == "missing_metric"


def test_reprojection_metrics_are_stratified_by_depth_band():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    # ECC estimates H from image edges. The correspondences are gate probes, with
    # the lower/near row intentionally shifted to model a hidden row-local blowup.
    corr = [
        [40, 20, 20, 10],
        [200, 40, 100, 20],
        [40, 90, 20, 45],
        [200, 110, 100, 55],
        [40, 150, 32, 75],
        [200, 170, 112, 85],
    ]
    cfg = _register_cfg(method="ecc_edges", correspondences=corr)

    result = estimate_homography(rgb, thermal, cfg)
    bands = result.summary()["reproj_error_by_depth_band"]

    assert bands["far"]["count"] == 2
    assert bands["mid"]["count"] == 2
    assert bands["near"]["count"] == 2
    assert result.summary()["timing"]["status"] == "unknown"
    assert result.summary()["ransac_inlier_count"] is None
    assert result.summary()["mean_residual_vector_px"] is not None
    assert bands["near"]["mean_residual_vector_px"] != [0.0, 0.0]
    assert bands["near"]["max_reproj_error_px"] > bands["far"]["max_reproj_error_px"] + 5.0
    assert result.max_reproj_error > result.mean_reproj_error


def test_warp_preserves_bool_mask_dtype_and_shape():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges")
    result = estimate_homography(rgb, thermal, cfg)

    mask = np.zeros((200, 256), dtype=bool)
    mask[30:160, 40:200] = True
    warped = warp_rgb_to_thermal(mask, result)

    assert warped.dtype == bool
    assert warped.shape == (100, 128)  # (h, w) = thermal


def test_warp_refuses_non_converged_scale_only_homography():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="correspondences", correspondences=[[0, 0, 0, 0]])
    result = estimate_homography(rgb, thermal, cfg)
    mask = np.zeros((200, 256), dtype=bool)

    with np.testing.assert_raises_regex(
        RegistrationNotConvergedError,
        "Refusing to warp RGB masks with non-converged correspondences homography",
    ):
        warp_rgb_to_thermal(mask, result)


def test_overlay_is_bgr_uint8_thermal_sized():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges")
    result = estimate_homography(rgb, thermal, cfg)

    overlay = registration_overlay(rgb, thermal, result, cfg)

    assert overlay.dtype == np.uint8
    assert overlay.shape == (100, 128, 3)
