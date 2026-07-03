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

    assert not result.converged
    assert any("correspondences" in n for n in result.notes)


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


def test_warp_preserves_bool_mask_dtype_and_shape():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges")
    result = estimate_homography(rgb, thermal, cfg)

    mask = np.zeros((200, 256), dtype=bool)
    mask[30:160, 40:200] = True
    warped = warp_rgb_to_thermal(mask, result.H, result.thermal_size)

    assert warped.dtype == bool
    assert warped.shape == (100, 128)  # (h, w) = thermal


def test_overlay_is_bgr_uint8_thermal_sized():
    rgb = _panel_image(256, 200)
    thermal = cv2.resize(rgb, (128, 100), interpolation=cv2.INTER_AREA)
    cfg = _register_cfg(method="ecc_edges")
    result = estimate_homography(rgb, thermal, cfg)

    overlay = registration_overlay(rgb, thermal, result, cfg)

    assert overlay.dtype == np.uint8
    assert overlay.shape == (100, 128, 3)
