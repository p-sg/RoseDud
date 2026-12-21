"""Readout box and markers, saved-image toggles, snapshot files and the MSX controls."""

import json
import pathlib
import re
import sys

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QSettings  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

import rosedud.app as flir_app  # noqa: E402
import rosedud.gui.overlay as gui_overlay  # noqa: E402
from rosedud.app import (  # noqa: E402
    MODE_ALPHA, MODE_DUAL, MODE_MSX_DETAIL, MODE_THERMAL, MODE_VISUAL, VIEW_MODES, FlirViewerApp,
)
from rosedud.calib import FlirCalibration  # noqa: E402
from rosedud.protocol import RosebudFrame  # noqa: E402
from rosedud.usb.streamer import FlirUsbStreamer  # noqa: E402

# Made-up radiometry constants.
RBFO = {"R": 400000, "B": 1400.0, "F": 1.0, "O": 500.0}
HOT, COLD = (10, 60), (45, 20)  # sensor (row, col)


@pytest.fixture
def viewer(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    v = FlirViewerApp(
        streamer=FlirUsbStreamer(calib=calib, mock_mode=True), calib=calib,
        snapshot_dir=str(tmp_path / "shots"),
        settings=QSettings(str(tmp_path / "rosedud.ini"), QSettings.Format.IniFormat),
    )
    v.timer.stop()
    v.t_min_smooth, v.t_max_smooth = 15.0, 60.0
    v.current_frame = make_frame(calib)
    yield v
    v.close()
    app.processEvents()


def make_frame(calib, **overrides) -> RosebudFrame:
    temps = np.full((60, 80), 25.0) + np.arange(80) / 40.0
    temps[HOT], temps[COLD] = 60.0, 15.0
    raw = calib.celsius_to_raw(temps)
    celsius = calib.raw_to_celsius(raw)
    visual = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    vals = dict(
        frame_index=1, sequence=7, thermal_raw=raw, thermal_celsius=celsius, visual_image=visual,
        conversion=calib.conversion_parameters(), center_temp_c=float(celsius[30, 40]),
        telemetry={"row_a": {"ffc_state": "complete", "ffc_desired": False,
                             "module_serial_hex": "SECRET"},
                   "row_b": {"rbfo": dict(RBFO)}},
        ffc_state="FFC_VALID_RAD", shutter_state="ON", shutter_temp_k=298.0,
    )
    vals.update(overrides)
    return RosebudFrame(**vals)


# --- readout box and markers --------------------------------------------------

@pytest.mark.parametrize("texts", [("60.0 C", "15.0 C"), ("140.0 F", "59.0 F"),
                                   ("-1000.0 F uncal", "-1000.0 F uncal")])
def test_readout_box_fits_the_frame(texts):
    x, y, w, h = gui_overlay.readout_box_rect(texts)
    assert x >= 0 and y >= 0 and x + w <= 480 // 2 and y + h <= 640 // 4
    # In dual mode it stays in the strip above both images.
    x, y, w, h = gui_overlay.readout_box_rect(texts, strip=True)
    assert x >= 0 and y >= 0 and x + w <= 960 and y + h <= gui_overlay.STRIP_H
    for pane in gui_overlay.view_panes(True, framed=True):
        assert pane.y >= gui_overlay.STRIP_H
        assert pane.x + pane.w <= 960 and pane.y + pane.h <= 640
        assert pane.w * 4 == pane.h * 3  # not distorted


@pytest.mark.parametrize("celsius,expected", [(True, ("60.0 C", "15.0 C")), (False, ("140.0 F", "59.0 F"))])
@pytest.mark.parametrize("calibrated", [True, False])
def test_readout_box_texts(viewer, monkeypatch, celsius, expected, calibrated):
    seen = []
    monkeypatch.setattr(flir_app, "draw_readout_box",
                        lambda img, hot, cold, strip=False: seen.append((hot, cold)))
    viewer.chk_celsius.setChecked(celsius)
    viewer._render_cv2(make_frame(viewer.calib, temps_calibrated=calibrated))

    suffix = "" if calibrated else " uncal"
    got = seen[0]
    assert [t.split()[1:] for t in got] == [(e + suffix).split()[1:] for e in expected]
    for t, e in zip(got, expected):  # raw counts are whole numbers, so allow the rounding
        assert float(t.split()[0]) == pytest.approx(float(e.split()[0]), abs=0.3)


def _thermal_point(pane, sensor):
    row, col = sensor
    return pane.point(59 - row, col)  # rotated 90 degrees clockwise


@pytest.mark.parametrize("mode", [MODE_THERMAL, MODE_DUAL])
def test_markers_sit_on_the_hottest_and_coldest_points(viewer, mode):
    viewer.view_mode_idx = mode
    img = viewer._render_cv2(viewer.current_frame)
    pane = gui_overlay.view_panes(mode == MODE_DUAL, framed=True)[0]
    for sensor, color in ((HOT, gui_overlay.HOT_COLOR), (COLD, gui_overlay.COLD_COLOR)):
        x, y = _thermal_point(pane, sensor)
        assert tuple(int(v) for v in img[y, x]) == color


def test_dual_readouts_do_not_cover_the_images(viewer, monkeypatch):
    """Apart from the spots on the thermal image, both images are complete below the strip."""
    viewer.view_mode_idx = MODE_DUAL
    for name in ("draw_spot_marker", "draw_center_spot"):
        monkeypatch.setattr(flir_app, name, lambda *a: None)
    plain = viewer._compose_view(viewer.current_frame)
    img = viewer._render_cv2(viewer.current_frame)
    assert img.shape == plain.shape == (640, 960, 3)
    for src, dst in zip(gui_overlay.view_panes(True), gui_overlay.view_panes(True, framed=True)):
        whole = plain[:, src.x:src.x + src.w]
        shown = img[dst.y:dst.y + dst.h, dst.x:dst.x + dst.w]
        assert np.array_equal(shown, cv2.resize(whole, (dst.w, dst.h), interpolation=cv2.INTER_AREA))


def test_cursor_maps_to_thermal_pixels_in_the_framed_dual_view(viewer):
    viewer.view_mode_idx = MODE_DUAL
    viewer._render_cv2(viewer.current_frame)
    for pane in gui_overlay.view_panes(True, framed=True):
        assert viewer._thermal_pixel(pane.x, pane.y) == (0, 0)
        assert viewer._thermal_pixel(pane.x + pane.w - 1, pane.y + pane.h - 1) == (59, 79)
        for px in ((0, 0), (12, 34), (59, 79)):
            assert viewer._thermal_pixel(*pane.point(*px)) == px


# --- what is drawn where ------------------------------------------------------

@pytest.mark.parametrize("mode", range(len(VIEW_MODES)), ids=VIEW_MODES)
def test_overlay_toggles(viewer, mode):
    viewer.cb_view_mode.setCurrentIndex(mode)
    frame = viewer.current_frame
    plain = viewer._compose_view(frame)

    # The cursor readout is on screen only, whatever the toggles say.
    viewer.cursor_x, viewer.cursor_y = 200, 300
    viewer.chk_crosshairs.setChecked(False)
    viewer.chk_save_markers.setChecked(False)
    assert not np.array_equal(viewer._render_cv2(frame), plain)
    assert np.array_equal(viewer._render_for_saving(frame), plain)

    viewer.cursor_x = viewer.cursor_y = -1
    assert np.array_equal(viewer._render_cv2(frame), plain)

    # The visual view never had markers.
    viewer.chk_save_markers.setChecked(True)
    saved = viewer._render_for_saving(frame)
    assert np.array_equal(saved, plain) == (mode == MODE_VISUAL)
    assert np.array_equal(viewer._render_cv2(frame), plain)  # the two toggles are independent
    viewer.chk_crosshairs.setChecked(True)
    assert np.array_equal(viewer._render_cv2(frame), saved)


def test_color_range_advances_once_per_camera_frame(viewer, monkeypatch):
    frames = [viewer.current_frame]
    monkeypatch.setattr(viewer.streamer, "get_latest_frame", lambda timeout=0: frames.pop() if frames else None)
    viewer._update_frame()
    after_frame = viewer.t_min_smooth, viewer.t_max_smooth
    # Saving straight after a new frame must not move it: the file has to match the screen.
    viewer._save_snapshot()
    viewer.cursor_x, viewer.cursor_y = 50, 50
    viewer._update_frame()
    assert (viewer.t_min_smooth, viewer.t_max_smooth) == after_frame


# --- snapshot files -----------------------------------------------------------

def _snapshot(viewer):
    viewer._save_snapshot()
    folder = viewer.snapshot_dir
    sidecars = sorted(pathlib.Path(folder).glob("snapshot_*.json"), key=lambda p: p.stat().st_mtime_ns)
    info = json.loads(sidecars[-1].read_text(encoding="utf-8"))
    return info, {kind: pathlib.Path(folder) / name for kind, name in info["files"].items()}


@pytest.mark.parametrize("mode", range(len(VIEW_MODES)), ids=VIEW_MODES)
def test_snapshot_view_matches_the_screen(viewer, mode):
    viewer.view_mode_idx = mode
    info, files = _snapshot(viewer)
    assert info["view_mode"] == VIEW_MODES[mode]
    saved = cv2.imread(str(files["view"]))
    assert np.array_equal(saved, viewer._render_cv2(viewer.current_frame))


@pytest.mark.parametrize("celsius", [True, False])
def test_snapshot_data_and_sidecar(viewer, celsius):
    viewer.chk_celsius.setChecked(celsius)
    viewer.cb_colormap.setCurrentIndex(2)
    viewer._on_msx_pad_changed(4, -2)
    viewer.calib.emissivity = 0.9
    viewer.calib.reflected_temp_k = 290.0
    frame = viewer.current_frame = make_frame(viewer.calib)
    # Moved after the frame was converted: the sidecar must describe the frame's own values.
    viewer.calib.emissivity = 0.5
    info, files = _snapshot(viewer)

    assert all(p.exists() for p in files.values())
    stamps = {re.search(r"_(\d{8}_\d{6})\.", p.name).group(1) for p in files.values()}
    assert len(stamps) == 1

    portrait_c = np.rot90(frame.thermal_celsius, -1)
    csv = np.loadtxt(files["temperatures"], delimiter=",")
    assert csv.shape == (80, 60)
    assert np.allclose(csv, portrait_c if celsius else portrait_c * 1.8 + 32, atol=0.006)
    raw = cv2.imread(str(files["raw_counts"]), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16 and np.array_equal(raw, np.rot90(frame.thermal_raw, -1))
    assert cv2.imread(str(files["visual"])).shape == (640, 480, 3)

    assert info["temperature_unit"] == ("C" if celsius else "F")
    assert info["palette"] == "Turbo"
    to_unit = (lambda c: c) if celsius else (lambda c: c * 1.8 + 32)
    assert info["color_range"]["min"] == pytest.approx(to_unit(15.0))
    assert info["color_range"]["max"] == pytest.approx(to_unit(60.0))
    assert info["emissivity"] == 0.9
    assert info["reflected_temp"] == pytest.approx(to_unit(16.85))
    assert info["fusion"]["trim_px"] == [4, -2]
    assert info["fusion"]["distance_m"] == pytest.approx(viewer.fusion_distance_m)
    assert info["fusion"]["factory_alignment"] is False and info["lcf_applied"] is False
    assert info["calibration"]["calibrated"] is True
    assert info["calibration"]["telemetry_rbfo"] == RBFO
    assert info["ffc"]["state"] == "FFC_VALID_RAD" and info["ffc"]["lepton_state"] == "complete"
    assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d$", info["time"])
    assert "SECRET" not in json.dumps(info)  # no serial numbers

    # Raw counts plus the sidecar's constants are enough to get the temperatures back.
    c = info["calibration"]["conversion"]
    s = (raw - c["offset"]) / c["gain"]
    s_refl = c["R"] / (np.exp(c["B"] / c["reflected_temp_k"]) - c["F"])
    s = (s - (1 - c["emissivity"]) * s_refl) / c["emissivity"]
    assert np.allclose(c["B"] / np.log(c["R"] / s + c["F"]) - 273.15, portrait_c, atol=0.01)


def test_snapshots_in_the_same_second_do_not_overwrite(viewer, monkeypatch):
    monkeypatch.setattr("rosedud.capture.snapshot.time.time", lambda: 1_700_000_000.0)
    first, files_1 = _snapshot(viewer)
    second, files_2 = _snapshot(viewer)
    assert not set(files_1.values()) & set(files_2.values())


def test_snapshot_without_visual_image(viewer):
    viewer.current_frame = make_frame(viewer.calib, visual_image=None)
    info, files = _snapshot(viewer)
    assert "visual" not in files and files["view"].exists()


def test_snapshot_failure_is_reported(viewer, tmp_path, caplog):
    blocked = tmp_path / "a_file"
    blocked.write_text("")
    viewer.snapshot_dir = str(blocked)
    with caplog.at_level("ERROR", logger="rosedud.app"):
        viewer._save_snapshot()
    assert "Snapshot Failed" in caplog.text


# --- MSX controls --------------------------------------------------------------

def test_msx_strength_slider(viewer):
    viewer.view_mode_idx = MODE_MSX_DETAIL
    assert viewer.msx_strength == 2.0 and viewer.slider_msx_strength.value() == 20
    before, key = viewer._compose_view(viewer.current_frame), viewer._render_key()
    viewer.slider_msx_strength.setValue(5)
    assert viewer.msx_strength == 0.5 and "0.5" in viewer.lbl_msx_strength.text()
    assert viewer._render_key() != key
    assert not np.array_equal(viewer._compose_view(viewer.current_frame), before)
    # It leaves the other modes alone.
    viewer.view_mode_idx = MODE_ALPHA
    alpha = viewer._compose_view(viewer.current_frame)
    viewer.slider_msx_strength.setValue(40)
    assert np.array_equal(viewer._compose_view(viewer.current_frame), alpha)


@pytest.mark.parametrize("mode", [flir_app.MODE_MSX_EDGE, MODE_MSX_DETAIL])
@pytest.mark.parametrize("trim", [(30, 0), (-12, 25)])
def test_msx_ignores_the_shifted_visual_border(viewer, mode, trim):
    # A flat visual image has no edges, so shifting it must not draw one where
    # its own border lands (the area it leaves uncovered is black).
    flat = np.full((480, 640, 3), 140, np.uint8)
    frame = make_frame(viewer.calib, visual_image=flat)
    viewer.msx_offset_x, viewer.msx_offset_y = trim
    viewer.view_mode_idx = MODE_THERMAL
    thermal = viewer._compose_view(frame)
    viewer.view_mode_idx = mode
    assert np.array_equal(viewer._compose_view(frame), thermal)
