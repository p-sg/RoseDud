"""Thermal palettes and the fusion modes (FLIR-style MSX, edge MSX, alpha blend) on synthetic images."""

import cv2
import numpy as np
import pytest

from rosedud.fusion import (
    COLORMAPS, IRONBOW_LUT, MSX_BORDER_MARGIN, alpha_blend, apply_palette, msx_detail_fusion,
    msx_edge_fusion, msx_usable,
)


def _palette_image():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (32, 1))
    return cv2.applyColorMap(ramp, IRONBOW_LUT)


@pytest.mark.parametrize("level", [0, 100, 255])
def test_msx_flat_visual_leaves_thermal_unchanged(level):
    thermal = _palette_image()
    flat = np.full_like(thermal, level)
    assert np.array_equal(msx_detail_fusion(thermal, flat, 2.0), thermal)


def test_msx_adds_visual_minus_box_blur():
    thermal = np.full((21, 21, 3), 120, np.uint8)
    visual = np.full_like(thermal, 100)
    visual[10, 10] = 150
    # One pixel 50 above its surroundings: the 5x5 mean there is 102.
    out = msx_detail_fusion(thermal, visual, 1.0).astype(int)
    scale = 255 / 219  # video-range luma -> RGB
    assert out[10, 10] == pytest.approx([120 + 48 * scale] * 3, abs=0.51)
    assert out[8, 8] == pytest.approx([120 - 2 * scale] * 3, abs=0.51)
    assert (out[7, 10] == 120).all()  # outside the kernel
    assert np.array_equal(msx_detail_fusion(thermal, visual, 0.0), thermal)


def test_msx_clamps_luma_and_keeps_chroma():
    thermal = np.full((21, 21, 3), (150, 120, 110), np.uint8)
    visual = np.zeros_like(thermal)
    visual[:, 10:] = 255
    out = msx_detail_fusion(thermal, visual, 6.0).astype(float)
    luma = 16 + out @ [24.966, 128.553, 65.481] / 255
    assert luma.min() >= 15.5 and luma.max() <= 235.5
    mild = msx_detail_fusion(thermal, visual, 0.2).astype(int)
    assert not np.array_equal(mild, thermal)
    # Equal steps in B, G and R mean Cb and Cr did not move.
    step = mild - thermal.astype(int)
    assert (step.max(axis=2) == step.min(axis=2)).all()


def test_msx_usable_area():
    coverage = np.zeros((40, 30), np.uint8)
    coverage[:, 10:] = 255  # image shifted 10 px right
    usable = msx_usable(coverage)
    m = MSX_BORDER_MARGIN
    assert not usable[:, :10 + m].any() and usable[:, 10 + m:].all()
    assert msx_usable(None) is None


@pytest.mark.parametrize("idx", range(len(COLORMAPS)))
def test_apply_palette_spans_the_range(idx):
    temps = np.linspace(10.0, 30.0, 64, dtype=np.float32).reshape(8, 8)
    out = apply_palette(temps, 10.0, 30.0, idx)
    assert out.shape == (8, 8, 3) and out.dtype == np.uint8
    # Values past the range clamp to its ends.
    assert np.array_equal(apply_palette(temps - 100, 10.0, 30.0, idx), apply_palette(np.full_like(temps, 10.0), 10.0, 30.0, idx))
    assert np.array_equal(apply_palette(temps + 100, 10.0, 30.0, idx), apply_palette(np.full_like(temps, 30.0), 10.0, 30.0, idx))


def test_black_hot_is_white_hot_inverted():
    names = [name for name, _ in COLORMAPS]
    temps = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    white = apply_palette(temps, 0.0, 1.0, names.index("White-Hot"))
    black = apply_palette(temps, 0.0, 1.0, names.index("Black-Hot"))
    assert np.array_equal(black, 255 - white)


def test_msx_edge_flat_visual_leaves_thermal_unchanged():
    thermal = _palette_image()
    assert np.array_equal(msx_edge_fusion(thermal, np.full_like(thermal, 90)), thermal)


def test_msx_edge_lightens_edges_only_where_usable():
    thermal = np.full((20, 20, 3), 60, np.uint8)
    visual = np.zeros_like(thermal)
    visual[:, 10:] = 255
    out = msx_edge_fusion(thermal, visual)
    assert (out[:, 9:11] > 60).all() and (out[:, :5] == 60).all()
    usable = np.ones((20, 20), bool)
    usable[:, 5:15] = False
    assert np.array_equal(msx_edge_fusion(thermal, visual, usable), thermal)


def test_alpha_blend_weights():
    thermal = np.full((4, 4, 3), 200, np.uint8)
    visual = np.full((4, 4, 3), 100, np.uint8)
    assert np.array_equal(alpha_blend(thermal, visual, 1.0), thermal)
    assert np.array_equal(alpha_blend(thermal, visual, 0.0), visual)
    assert (alpha_blend(thermal, visual, 0.25) == 125).all()
