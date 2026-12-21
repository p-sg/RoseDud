"""Headless checks of the PyQt6 viewer: sled info panel and frame rendering."""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QSettings, QSize  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from conftest import SAMPLE_SLED_INFO  # noqa: E402
import rosedud.app as flir_app  # noqa: E402
from rosedud.app import SIDEBAR_MIN_WIDTH, VIEW_MODES, FlirViewerApp  # noqa: E402
from rosedud.calib import FlirCalibration  # noqa: E402
from rosedud.usb.streamer import FlirUsbStreamer  # noqa: E402


def _temp_settings(tmp_path):
    # Never touch the real user settings (registry on Windows) from tests.
    return QSettings(str(tmp_path / "rosedud.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def viewer(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    calib = FlirCalibration()
    streamer = FlirUsbStreamer(calib=calib, mock_mode=True)
    v = FlirViewerApp(streamer=streamer, calib=calib, snapshot_dir=str(tmp_path),
                      settings=_temp_settings(tmp_path))
    v.timer.stop()
    v.show()
    yield v
    v.close()
    app.processEvents()


def test_vospi_telemetry_dialog_opens(viewer):
    assert viewer._vospi_dialog is None
    viewer._open_vospi_telemetry()
    assert viewer._vospi_dialog is not None
    assert viewer._vospi_dialog.isVisible()
    viewer._vospi_dialog.close()


def test_sled_info_panel_visibility(viewer):
    assert viewer.grp_sled_info.isHidden()
    viewer._update_telemetry(None)
    assert viewer.grp_sled_info.isHidden()

    viewer.streamer._cached_sled_info = SAMPLE_SLED_INFO
    viewer._update_telemetry(None)
    assert not viewer.grp_sled_info.isHidden()
    assert "TEST00001" in viewer.lbl_sled_board.text()
    assert "Rev N" in viewer.lbl_sled_board.text()
    assert "00000000000" in viewer.lbl_sled_board.text()
    assert "0.3.47" in viewer.lbl_sled_lepton.text()
    assert "1.0.11" in viewer.lbl_sled_fw.text()
    assert "operational" in viewer.lbl_sled_mode.text()

    viewer.streamer._cached_sled_info = None
    viewer._update_telemetry(None)
    assert viewer.grp_sled_info.isHidden()


def test_render_all_modes_and_snapshot(viewer, tmp_path):
    streamer = viewer.streamer
    streamer.connect()
    streamer.start()
    try:
        frame = streamer.get_latest_frame(timeout=2.0)
    finally:
        streamer.stop()
    assert frame is not None

    for mode, _name in enumerate(VIEW_MODES):
        viewer.view_mode_idx = mode
        # Hover the right half in side-by-side mode to cover the visual-side readout.
        viewer.cursor_x, viewer.cursor_y = (700 if mode == 2 else 200), 300
        canvas = viewer._render_cv2(frame)
        assert canvas.shape == ((640, 960, 3) if mode == 2 else (640, 480, 3))

    viewer.current_frame = frame
    viewer._save_snapshot()
    names = sorted(p.suffix for p in tmp_path.iterdir())
    assert names == [".csv", ".jpg", ".json", ".png", ".png"]


def test_manual_shutter_ffc_prompt(viewer):
    """Gen 1 shutter is manual; prompt the user to close it when FFC is needed."""
    streamer = viewer.streamer
    streamer.connect()
    streamer.start()
    try:
        frame = streamer.get_latest_frame(timeout=2.0)
    finally:
        streamer.stop()
    assert frame is not None

    frame.shutter_state = "ON"
    frame.ffc_state = "FFC_DESIRED"
    frame.telemetry = {"row_a": {"ffc_desired": True, "ffc_state": "complete"}}
    viewer._update_ffc_shutter_prompt(frame)
    assert viewer.lbl_calib_warning.isVisible()
    assert "SLIDE THE SHUTTER CLOSED" in viewer.lbl_calib_warning.text()

    frame.shutter_state = "FFC"
    frame.ffc_state = "FFC_PROGRESS"
    viewer._update_ffc_shutter_prompt(frame)
    assert "KEEP SHUTTER CLOSED" in viewer.lbl_calib_warning.text()

    frame.ffc_state = "FFC_VALID_RAD"
    viewer._update_ffc_shutter_prompt(frame)
    assert "MAY OPEN THE SHUTTER" in viewer.lbl_calib_warning.text()

    frame.shutter_state = "ON"
    frame.telemetry = {"row_a": {"ffc_desired": False, "ffc_state": "complete"}}
    viewer._update_ffc_shutter_prompt(frame)
    assert viewer.lbl_calib_warning.isHidden()


def test_splitter_keeps_sidebar_at_minimum_width(viewer):
    app = QApplication.instance()
    assert viewer.splitter.count() == 2
    assert viewer.splitter.widget(1) is viewer.sidebar
    viewer.resize(1200, 800)
    app.processEvents()
    assert viewer.sidebar.width() >= SIDEBAR_MIN_WIDTH
    # Dragging the divider all the way right must not squeeze the sidebar below its minimum.
    viewer.splitter.setSizes([5000, 10])
    app.processEvents()
    assert viewer.sidebar.width() >= SIDEBAR_MIN_WIDTH
    assert not viewer.splitter.childrenCollapsible()


def test_layout_round_trips_through_settings(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    calib = FlirCalibration()

    def make():
        return FlirViewerApp(
            streamer=FlirUsbStreamer(calib=calib, mock_mode=True), calib=calib,
            snapshot_dir=str(tmp_path), settings=_temp_settings(tmp_path),
        )

    first = make()
    first.timer.stop()
    first.show()
    # Stay inside the offscreen screen (800x800): restoreGeometry clamps to the screen.
    first.resize(760, 640)
    app.processEvents()
    first.splitter.setSizes([400, 320])
    app.processEvents()
    saved_sizes = first.splitter.sizes()
    saved_size = first.size()
    first.close()
    app.processEvents()
    assert os.path.exists(tmp_path / "rosedud.ini")

    second = make()
    second.timer.stop()
    second.show()
    app.processEvents()
    try:
        assert second.size() == saved_size
        assert abs(second.splitter.sizes()[1] - saved_sizes[1]) <= 2
    finally:
        second.close()
        app.processEvents()


@pytest.mark.parametrize("label_size", [QSize(1400, 500), QSize(400, 1100), QSize(700, 700)],
                         ids=["wide", "tall", "square"])
@pytest.mark.parametrize("mode", [0, 2], ids=["single", "dual"])
def test_cursor_maps_to_thermal_pixels(viewer, label_size, mode):
    viewer.view_mode_idx = mode
    canvas_w = 960 if mode == 2 else 480
    viewer.video_label.resize(label_size)
    viewer._display_canvas(np.zeros((640, canvas_w, 3), dtype=np.uint8))

    pix = viewer.video_label.pixmap()
    pw, ph = pix.width(), pix.height()
    lw, lh = viewer.video_label.width(), viewer.video_label.height()
    assert (lw, lh) == (label_size.width(), label_size.height())
    # Keep-aspect scaling fills one dimension exactly; the image is centered.
    assert pw == lw or ph == lh
    x0, y0 = (lw - pw) // 2, (lh - ph) // 2

    def thermal_at(x, y):
        viewer._on_mouse_move(int(x), int(y))
        return viewer._thermal_pixel(viewer.cursor_x, viewer.cursor_y)

    halves = 2 if mode == 2 else 1
    for half in range(halves):
        hx0 = x0 + half * pw / halves
        hw = pw / halves
        cx, cy = thermal_at(hx0 + hw / 2, y0 + ph / 2)
        assert cx in (29, 30) and cy in (39, 40), (half, cx, cy)
        assert thermal_at(hx0 + 1, y0 + 1) == (0, 0)
        assert thermal_at(hx0 + hw - 2, y0 + ph - 2) == (59, 79)
        assert thermal_at(hx0 + hw - 2, y0 + 1) == (59, 0)
        assert thermal_at(hx0 + 1, y0 + ph - 2) == (0, 79)


def test_unused_viewer_space_matches_window_background(viewer):
    """No black bars: space beside the scaled image shows the window background."""
    app = QApplication.instance()
    viewer.resize(1300, 700)
    app.processEvents()
    viewer._display_canvas(np.full((640, 480, 3), 255, dtype=np.uint8))
    app.processEvents()
    shot = viewer.grab().toImage()
    lbl = viewer.video_label
    origin = lbl.mapTo(viewer, lbl.rect().topLeft())
    pix_w = lbl.pixmap().width()
    assert lbl.width() - pix_w > 40, "test needs a wide label to leave side space"
    beside = shot.pixelColor(origin.x() + 5, origin.y() + lbl.height() // 2)
    margin = shot.pixelColor(3, 3)  # central widget margin: plain window background
    assert beside == margin
    inside = shot.pixelColor(origin.x() + lbl.width() // 2, origin.y() + lbl.height() // 2)
    assert inside.lightness() > 200  # the white test image itself


def test_window_icon_is_set_when_asset_exists(viewer):
    app = QApplication.instance()
    path = flir_app.app_icon_path()
    assert path is not None and os.path.isfile(path)
    assert flir_app.apply_app_icon(app)
    assert not viewer.windowIcon().isNull()


def test_ffc_banner_only_restyles_on_change(viewer, monkeypatch):
    calls = []
    real = viewer.lbl_calib_warning.setStyleSheet
    monkeypatch.setattr(viewer.lbl_calib_warning, "setStyleSheet", lambda s: (calls.append(s), real(s)))

    class F:
        ffc_state = "FFC_DESIRED"
        shutter_state = "ON"
        telemetry = {"row_a": {"ffc_desired": True}}
        temps_calibrated = False

    for _ in range(5):
        viewer._update_ffc_shutter_prompt(F)
    assert len(calls) == 1
    F.shutter_state = "FFC"
    F.ffc_state = "FFC_PROGRESS"
    viewer._update_ffc_shutter_prompt(F)
    assert len(calls) == 2


def test_redraws_only_on_new_frame_or_change(viewer, monkeypatch):
    streamer = viewer.streamer
    streamer.connect()
    streamer.start()
    try:
        frame = streamer.get_latest_frame(timeout=2.0)
    finally:
        streamer.stop()
    assert frame is not None

    renders = []
    real = viewer._render_cv2
    monkeypatch.setattr(viewer, "_render_cv2", lambda f: (renders.append(f), real(f))[1])
    queue_frames = [frame]
    monkeypatch.setattr(streamer, "get_latest_frame",
                        lambda timeout=0.5: queue_frames.pop() if queue_frames else None)

    viewer._update_frame()          # new frame -> render
    viewer._update_frame()          # nothing new -> no render
    viewer._update_frame()
    assert len(renders) == 1
    viewer.cursor_x, viewer.cursor_y = 100, 100   # hover -> render
    viewer._update_frame()
    assert len(renders) == 2
    viewer.cb_view_mode.setCurrentIndex(2)        # control change -> render
    viewer._update_frame()
    assert len(renders) == 3


def test_fusion_slider_maps_inverse_distance():
    assert flir_app.fusion_distance_from_slider(100) == pytest.approx(3.0)
    assert flir_app.fusion_distance_from_slider(flir_app.FUSION_SLIDER_MIN) == pytest.approx(10.0)
    assert flir_app.fusion_distance_from_slider(flir_app.FUSION_SLIDER_MAX) == pytest.approx(0.1)
    for d in (0.5, 1.0, 3.0):
        assert flir_app.fusion_distance_from_slider(flir_app.fusion_slider_from_distance(d)) == pytest.approx(d)
    assert flir_app.fusion_slider_from_distance(float("inf")) == flir_app.FUSION_SLIDER_MIN
    assert flir_app.fusion_slider_from_distance(0.01) == flir_app.FUSION_SLIDER_MAX


def _zoom_lcf(k: float):
    """Synthetic LCF map: a zoom about the portrait frame center (corrected -> raw)."""
    from rosedud.lcf import LensCorrectionMap

    xs = np.arange(13) * 59 / 11
    ys = np.arange(18) * 79 / 16
    gx, gy = np.meshgrid(xs, ys)
    return LensCorrectionMap((k - 1) * (gx - 29.5), (k - 1) * (gy - 39.5))


@pytest.fixture
def lcf_viewer(tmp_path):
    app = QApplication.instance() or QApplication(sys.argv)
    calib = FlirCalibration()
    calib._lcf = _zoom_lcf(0.75)
    v = FlirViewerApp(streamer=FlirUsbStreamer(calib=calib, mock_mode=True), calib=calib,
                      snapshot_dir=str(tmp_path), settings=_temp_settings(tmp_path))
    v.timer.stop()
    v.show()
    yield v
    v.close()
    app.processEvents()


def test_factory_alignment_needs_the_lcf_map(viewer):
    assert not viewer.fusion_factory
    assert not viewer.chk_fusion_factory.isEnabled()
    assert not viewer.slider_fusion_distance.isEnabled()
    assert viewer._visual_alignment_matrix((640, 480, 3)) is None
    viewer._on_msx_pad_changed(4, 2)
    assert np.allclose(viewer._visual_alignment_matrix((640, 480, 3)), [[1, 0, 4], [0, 1, 2]])


def test_fusion_distance_slider_drives_alignment(lcf_viewer):
    viewer, calib = lcf_viewer, lcf_viewer.calib
    assert viewer.fusion_factory and viewer.chk_fusion_factory.isEnabled()
    assert viewer.fusion_distance_m == calib.fusion_fix_distance
    assert viewer.slider_fusion_distance.value() == flir_app.fusion_slider_from_distance(calib.fusion_fix_distance)

    viewer.slider_fusion_distance.setValue(600)
    assert viewer.fusion_distance_m == pytest.approx(0.5)
    assert "0.50 m" in viewer.lbl_fusion_distance.text()
    # The LCF is active, so the thermal canvas is lens-corrected: model as is.
    expected = calib.get_fusion_affine_matrix((640, 480, 3), (640, 480), 0.5)
    assert np.allclose(viewer._visual_alignment_matrix((640, 480, 3)), expected)

    # The XY pad is a trim on top of the factory model, in canvas pixels.
    base = viewer._visual_alignment_matrix((640, 480, 3))
    viewer._on_msx_pad_changed(5, -3)
    trimmed = viewer._visual_alignment_matrix((640, 480, 3))
    assert np.allclose(trimmed[:, :2], base[:, :2])
    assert np.allclose(trimmed[:, 2] - base[:, 2], [5, -3])


def test_alignment_uses_the_raw_grid_when_the_lcf_is_disabled(lcf_viewer):
    calib = lcf_viewer.calib
    calib.lcf_enabled = False
    expected = calib.get_fusion_affine_matrix(
        (640, 480, 3), (640, 480), lcf_viewer.fusion_distance_m,
        thermal_shape=(80, 60), raw_from_corrected=calib.lcf_affine,
    )
    got = lcf_viewer._visual_alignment_matrix((640, 480, 3))
    assert np.allclose(got, expected)
    assert not np.allclose(got, calib.get_fusion_affine_matrix((640, 480, 3), (640, 480), lcf_viewer.fusion_distance_m))


def test_factory_alignment_off_restores_manual_only(lcf_viewer):
    viewer = lcf_viewer
    viewer.chk_fusion_factory.setChecked(False)
    assert not viewer.fusion_factory and not viewer.slider_fusion_distance.isEnabled()
    assert viewer._visual_alignment_matrix((640, 480, 3)) is None
    viewer._on_msx_pad_changed(4, 2)
    assert np.allclose(viewer._visual_alignment_matrix((640, 480, 3)), [[1, 0, 4], [0, 1, 2]])


def test_fusion_distance_is_part_of_render_key(lcf_viewer):
    key = lcf_viewer._render_key()
    lcf_viewer.slider_fusion_distance.setValue(300)
    assert lcf_viewer._render_key() != key
