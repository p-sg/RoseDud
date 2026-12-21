"""Factory visual/thermal alignment: parallax pan and the visual -> canvas affine matrix."""

import math

import cv2
import numpy as np
import pytest

from rosedud.calib import FUSION_MAX_DISTANCE_M, FUSION_MIN_DISTANCE_M, FlirCalibration

# Synthetic coefficients (round numbers, not a real unit's).
SYNTH = {"c0x": -5.0, "c0y": 0.0, "c1x": -17.5, "c1y": -24.6, "mag": 1.25, "rot": -0.5, "fix": 3.0}


def _calib(**overrides) -> FlirCalibration:
    vals = {**SYNTH, **overrides}
    c = FlirCalibration()
    c.fusion_c0x, c.fusion_c0y = vals["c0x"], vals["c0y"]
    c.fusion_c1x, c.fusion_c1y = vals["c1x"], vals["c1y"]
    c.fusion_magnification = vals["mag"]
    c.fusion_rotation_deg = vals["rot"]
    c.fusion_fix_distance = vals["fix"]
    return c


def _neutral(**overrides) -> FlirCalibration:
    return _calib(**{"c0x": 0.0, "c0y": 0.0, "c1x": 0.0, "c1y": 0.0, "mag": 1.0, "rot": 0.0, **overrides})


def _apply(m: np.ndarray, x: float, y: float) -> tuple:
    out = np.asarray(m, dtype=np.float64) @ np.array([x, y, 1.0])
    return float(out[0]), float(out[1])


def _inverse(m: np.ndarray) -> np.ndarray:
    full = np.vstack([np.asarray(m, dtype=np.float64), [0.0, 0.0, 1.0]])
    return np.linalg.inv(full)[:2]


def _reference_sample_point(c: FlirCalibration, visual_wh, output_w, p, distance_m=None):
    """The model written out directly: output pixel p -> visual point it shows."""
    vis_w, vis_h = visual_wh
    r = vis_w / output_w
    cx, cy = vis_w / 2.0, vis_h / 2.0
    pan_x, pan_y = c.fusion_pan(distance_m)
    ux = (r * p[0] - cx) / c.fusion_magnification + pan_x
    uy = (r * p[1] - cy) / c.fusion_magnification + pan_y
    a = math.radians(c.fusion_rotation_deg)
    return (cx + math.cos(a) * ux + math.sin(a) * uy,
            cy - math.sin(a) * ux + math.cos(a) * uy)


# --- fusion_pan -------------------------------------------------------------

def test_pan_is_c1_plus_c0_over_distance_truncated():
    c = _calib()
    assert c.fusion_pan(3.0) == (-19, -24)   # -17.5 - 1.67, -24.6
    assert c.fusion_pan(1.0) == (-22, -24)   # -22.5
    assert c.fusion_pan(0.5) == (-27, -24)   # -27.5
    assert all(isinstance(v, int) for v in c.fusion_pan(2.0))


def test_pan_truncates_toward_zero():
    assert _neutral(c1x=2.9, c1y=-2.9).fusion_pan(1.0) == (2, -2)


def test_pan_defaults_to_fix_distance():
    c = _calib()
    assert c.fusion_pan() == c.fusion_pan(3.0)


def test_pan_clamps_to_the_accepted_distance_range():
    c = _calib()
    assert c.fusion_pan(0.001) == c.fusion_pan(FUSION_MIN_DISTANCE_M)
    assert c.fusion_pan(math.inf) == c.fusion_pan(FUSION_MAX_DISTANCE_M)
    assert c.fusion_pan(50.0) == c.fusion_pan(FUSION_MAX_DISTANCE_M)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_pan_rejects_non_positive_distance(bad):
    with pytest.raises(ValueError):
        _calib().fusion_pan(bad)


def test_only_c0_depends_on_distance():
    c = _calib()
    xs, ys = zip(*(c.fusion_pan(d) for d in (0.5, 1.0, 3.0, 10.0)))
    assert len(set(ys)) == 1           # C0Y = 0: no vertical parallax change
    assert list(xs) == sorted(xs)      # C0X < 0: nearer objects pan further left


# --- get_fusion_affine_matrix -----------------------------------------------

def test_identity_when_model_is_neutral():
    m = _neutral().get_fusion_affine_matrix((640, 480))
    assert m.shape == (2, 3) and m.dtype == np.float32
    assert np.allclose(m, [[1, 0, 0], [0, 1, 0]], atol=1e-6)


@pytest.mark.parametrize("output", [None, (640, 480), (160, 120)], ids=["default", "same", "quarter"])
@pytest.mark.parametrize("distance", [None, 0.5, 2.0])
def test_matrix_matches_the_model_formula(output, distance):
    c = _calib(rot=3.0)
    vis_h, vis_w = 640, 480
    out_w = (output or (vis_h, vis_w))[1]
    inv = _inverse(c.get_fusion_affine_matrix((vis_h, vis_w, 3), output, distance))
    for p in [(0, 0), (out_w - 1, 0), (0, 37), (out_w / 3, 91.5)]:
        assert _apply(inv, *p) == pytest.approx(_reference_sample_point(c, (vis_w, vis_h), out_w, p, distance), abs=1e-3)


def test_visual_center_plus_pan_lands_on_the_canvas_center():
    c = _calib(rot=2.0)
    m = c.get_fusion_affine_matrix((640, 480))
    px, py = c.fusion_pan()
    a = math.radians(2.0)  # the pan is turned with the rest of the model
    vx = 240 + math.cos(a) * px + math.sin(a) * py
    vy = 320 - math.sin(a) * px + math.cos(a) * py
    assert _apply(m, vx, vy) == pytest.approx((240.0, 320.0), abs=1e-3)


def test_canvas_shows_one_over_magnification_of_the_visual_image():
    c = _neutral(mag=1.25)
    m = c.get_fusion_affine_matrix((640, 480))
    # A visual span of 480 / 1.25 pixels around the center fills the canvas width.
    assert _apply(m, 240 - 192, 320)[0] == pytest.approx(0.0, abs=1e-3)
    assert _apply(m, 240 + 192, 320)[0] == pytest.approx(480.0, abs=1e-3)


def test_rotation_sense():
    c = _neutral(rot=10.0)
    inv = _inverse(c.get_fusion_affine_matrix((640, 480)))
    # The canvas point right of center shows a visual point turned upward (y down).
    x, y = _apply(inv, 340, 320)
    a = math.radians(10.0)
    assert (x, y) == pytest.approx((240 + 100 * math.cos(a), 320 - 100 * math.sin(a)), abs=1e-3)


def test_raw_grid_identity_leaves_the_matrix_unchanged():
    c = _calib()
    corrected = c.get_fusion_affine_matrix((640, 480))
    raw = c.get_fusion_affine_matrix((640, 480), raw_from_corrected=[[1, 0, 0], [0, 1, 0]])
    assert np.allclose(raw, corrected, atol=1e-4)


def test_raw_grid_applies_the_lens_correction_affine_on_the_canvas():
    c = _calib()
    k = 0.75  # corrected -> raw: a zoom about the 60x80 portrait frame center
    g = [[k, 0, 29.5 * (1 - k)], [0, k, 39.5 * (1 - k)]]
    corrected = c.get_fusion_affine_matrix((640, 480))
    raw = c.get_fusion_affine_matrix((640, 480), thermal_shape=(80, 60), raw_from_corrected=g)
    for v in [(10, 20), (240, 320), (470, 600)]:
        qx, qy = _apply(corrected, *v)
        # Same zoom about the canvas center (grids aligned at their outer edges).
        assert _apply(raw, *v) == pytest.approx((239.5 + k * (qx - 239.5), 319.5 + k * (qy - 319.5)), abs=1e-3)


def test_warp_moves_the_panned_point_to_the_center():
    c = _neutral(c1x=3.0, c1y=-2.0, mag=1.25)
    visual = np.zeros((60, 80), dtype=np.uint8)
    visual[28, 43] = 255  # center (40, 30) plus pan (3, -2)
    m = c.get_fusion_affine_matrix(visual.shape)
    out = cv2.warpAffine(visual, m, (80, 60))
    assert np.unravel_index(np.argmax(out), out.shape) == (30, 40)
