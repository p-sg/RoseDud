"""Thermal palettes and the ways a thermal and a visual image are combined (MSX, alpha blend)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# Color palettes: (name shown in the GUI, OpenCV colormap or one of our own names)
COLORMAPS = [
    ("Ironbow", "ironbow"),
    ("Inferno", cv2.COLORMAP_INFERNO),
    ("Turbo", cv2.COLORMAP_TURBO),
    ("Jet / Rainbow", cv2.COLORMAP_JET),
    ("Hot", cv2.COLORMAP_HOT),
    ("White-Hot", "whitehot"),
    ("Black-Hot", "blackhot"),
    ("Ocean", cv2.COLORMAP_OCEAN)
]

# FLIR-style MSX: detail = visual luma minus its 5x5 box blur, added to the thermal luma
# with this default strength (both as in FLIR's phone app).
MSX_BLUR_SIZE = 5
MSX_DEFAULT_STRENGTH = 2.0
# Pixels of a shifted visual image's border that MSX ignores. The filters reach 2 px
# (5x5 box; 3x3 Laplacian then 3x3 Gaussian) and the warped edge pixel is half black.
MSX_BORDER_MARGIN = 3


def generate_ironbow_lut() -> np.ndarray:
    points = [
        (0.00, (0, 0, 0)),
        (0.15, (80, 0, 40)),
        (0.35, (180, 20, 100)),
        (0.60, (20, 40, 220)),
        (0.80, (0, 180, 255)),
        (0.95, (200, 255, 255)),
        (1.00, (255, 255, 255))
    ]
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        pos = i / 255.0
        for j in range(len(points) - 1):
            p0, c0 = points[j]
            p1, c1 = points[j + 1]
            if p0 <= pos <= p1:
                t = (pos - p0) / (p1 - p0)
                b = int(c0[0] + t * (c1[0] - c0[0]))
                g = int(c0[1] + t * (c1[1] - c0[1]))
                r = int(c0[2] + t * (c1[2] - c0[2]))
                lut[i, 0] = [b, g, r]
                break
    return lut


IRONBOW_LUT = generate_ironbow_lut()


def apply_palette(temp_c: np.ndarray, t_min: float, t_max: float, palette_idx: int) -> np.ndarray:
    """Temperatures -> BGR image, t_min..t_max spread over palette COLORMAPS[palette_idx]."""
    norm = np.clip((temp_c - t_min) / max(0.5, (t_max - t_min)), 0.0, 1.0)
    u8_gray = (norm * 255.0).astype(np.uint8)

    palette_type = COLORMAPS[palette_idx][1]
    if palette_type == "ironbow":
        return cv2.applyColorMap(u8_gray, IRONBOW_LUT)
    if palette_type == "whitehot":
        return cv2.cvtColor(u8_gray, cv2.COLOR_GRAY2BGR)
    if palette_type == "blackhot":
        return cv2.cvtColor(255 - u8_gray, cv2.COLOR_GRAY2BGR)
    return cv2.applyColorMap(u8_gray, palette_type)


def msx_usable(coverage: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Where MSX may take detail from the visual image: the pixels the shifted image
    covers, minus a band along its edge, so the edge of the picture does not show
    up as an edge. None (everywhere) when the image was not shifted.
    """
    if coverage is None:
        return None
    size = 2 * MSX_BORDER_MARGIN + 1
    return cv2.erode(coverage, np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=255) > 0


def msx_edge_fusion(thermal_bgr: np.ndarray, visual_bgr: np.ndarray,
                    usable: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Edge-overlay MSX: Laplacian edges of the visual image lighten the thermal image.
    The visual image is resized to the thermal one. Outside `usable` (see msx_usable)
    the thermal image is left as it is.
    """
    vis_resized = cv2.resize(visual_bgr, (thermal_bgr.shape[1], thermal_bgr.shape[0]))
    vis_gray = cv2.cvtColor(vis_resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Laplacian(vis_gray, cv2.CV_16S, ksize=3)
    edges = cv2.convertScaleAbs(edges, alpha=1.5)
    edges = cv2.GaussianBlur(edges, (3, 3), 0)
    if usable is not None:
        edges[~usable] = 0
    edge_3c = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR) / 255.0
    fused = thermal_bgr.astype(np.float32) * (1.0 - 0.5 * edge_3c) + (edge_3c * 255.0 * 0.4)
    return np.clip(fused, 0, 255).astype(np.uint8)


def msx_detail_fusion(thermal_bgr: np.ndarray, visual_bgr: np.ndarray, strength: float,
                      usable: Optional[np.ndarray] = None) -> np.ndarray:
    """
    FLIR-style MSX on two images of the same size:
        detail = clamp(Y_visual - blurred(Y_visual), -128, 127)
        Y = clamp(Y_thermal + strength * detail, 16, 235), thermal Cb / Cr unchanged.
    Y_thermal is BT.601 video-range luma (16..235), Y_visual the camera JPEG's full-range luma.
    Outside `usable` (see msx_usable) the thermal image is left as it is.
    """
    vis_y = cv2.cvtColor(visual_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.blur(vis_y, (MSX_BLUR_SIZE, MSX_BLUR_SIZE), borderType=cv2.BORDER_REFLECT_101)
    detail = np.clip(vis_y.astype(np.float32) - blurred, -128, 127)
    if usable is not None:
        detail[~usable] = 0

    thermal = thermal_bgr.astype(np.float32)
    thermal_y = 16.0 + (thermal @ np.float32([24.966, 128.553, 65.481])) / 255.0
    new_y = np.clip(thermal_y + strength * detail, 16.0, 235.0)
    # With Cb / Cr kept, a luma change moves B, G and R by the same 255/219 of it.
    delta = (new_y - thermal_y) * (255.0 / 219.0)
    return np.clip(np.rint(thermal + delta[..., None]), 0, 255).astype(np.uint8)


def alpha_blend(thermal_bgr: np.ndarray, visual_bgr: np.ndarray, weight: float) -> np.ndarray:
    """weight * thermal + (1 - weight) * visual, for two images of the same size."""
    return cv2.addWeighted(thermal_bgr, weight, visual_bgr, 1.0 - weight, 0)
