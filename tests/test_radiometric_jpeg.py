"""Radiometric JPEG: APP1/FFF layout, Planck mapping, and the snapshot checkbox."""

from __future__ import annotations

import json
import math
import os
import struct
import sys

import cv2
import numpy as np
import pytest

from rosedud.calib import MODE_SHUTTER_OFFSET, FlirCalibration
from rosedud.capture.fff import (
    FffRecord,
    extract_flir_payload,
    join_app1_chunks,
    read_fff,
    split_app1_chunks,
    write_fff,
)
from rosedud.capture.radiometric import (
    flir_raw_to_celsius,
    map_conversion_to_flir,
    read_radiometric_jpeg,
    upsample_raw_2x,
    write_radiometric_jpeg,
)
from rosedud.protocol import RosebudFrame


RBFO = {"R": 400000.0, "B": 1400.0, "F": 1.0, "O": 500.0}


def _raw_portrait() -> np.ndarray:
    return (np.arange(80 * 60, dtype=np.uint16).reshape(80, 60) % 350) + 8200


def _records(path) -> dict:
    return {r.tag: r.data for r in read_fff(extract_flir_payload(path.read_bytes())).records}


def _standard_reader(path) -> np.ndarray:
    """
    Temperatures the way common FLIR readers compute them, atmosphere model included.
    Uses only the record bytes, not the module's own reader or conversion.
    """
    records = _records(path)
    info = records[0x20]

    def f32(offset):
        return struct.unpack_from("<f", info, offset)[0]

    eps, dist, t_refl, t_atm, t_win, win, humidity = (
        f32(o) for o in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34, 0x3C)
    )
    r1, b, f, r2 = (f32(o) for o in (0x58, 0x5C, 0x60, 0x30C))
    a1, a2, b1, b2, x = (f32(o) for o in (0x70, 0x74, 0x78, 0x7C, 0x80))
    o = struct.unpack_from("<i", info, 0x308)[0]

    def signal(kelvin):
        return r1 / (r2 * (math.exp(b / kelvin) - f)) - o

    c = t_atm - 273.15
    water = math.sqrt(humidity * math.exp(
        1.5587 + 0.06939 * c - 0.00027816 * c**2 + 0.00000068455 * c**3))
    path_len = math.sqrt(dist / 2.0)
    tau = (x * math.exp(-path_len * (a1 + b1 * water))
           + (1.0 - x) * math.exp(-path_len * (a2 + b2 * water)))
    # The air counts twice, in front of and behind the IR window.
    raw = np.frombuffer(records[0x01][32:], "<u2").reshape(160, 120).astype(np.float64)
    obj = (raw / (eps * tau * win * tau)
           - (1.0 - eps) / eps * signal(t_refl)
           - (1.0 - tau) / (eps * tau) * signal(t_atm)
           - (1.0 - win) / (eps * tau * win) * signal(t_win)
           - (1.0 - tau) / (eps * tau * win * tau) * signal(t_atm))
    return b / np.log(r1 / (r2 * (obj + o)) + f) - 273.15


def _view(width: int = 480) -> np.ndarray:
    img = np.zeros((640, width, 3), dtype=np.uint8)
    img[:, :] = (30, 90, 180)
    img[10:40, 10:40] = (0, 255, 0)
    return img


def _visual() -> np.ndarray:
    img = np.zeros((640, 480, 3), dtype=np.uint8)
    img[:, :] = (12, 200, 40)
    img[80:160, 80:160] = (200, 20, 20)
    return img


def test_app1_chunk_split_join_across_chunk_boundary():
    payload = bytes((i * 17) % 256 for i in range(70000))
    chunks = split_app1_chunks(payload)
    assert len(chunks) == 2
    assert all(chunk.startswith(b"FLIR\x00\x01") for chunk in chunks)
    assert chunks[0][7] == 1 and chunks[1][6] == 1
    assert join_app1_chunks(chunks) == payload


def test_fff_round_trip_records_and_crcs():
    records = [
        FffRecord(0x20, b"camera-info-bytes", version=114),
        FffRecord(0x01, b"\x01\x02" * 20, subtype=2, version=101),
    ]
    blob = write_fff(records)
    parsed = read_fff(blob)
    assert [r.tag for r in parsed.records] == [0x20, 0x01]
    assert parsed.records[0].data == b"camera-info-bytes"
    assert parsed.records[1].data == b"\x01\x02" * 20


def test_radiometric_round_trip_raw_palette_and_visual(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    raw = _raw_portrait()
    path = tmp_path / "radio.jpg"
    write_radiometric_jpeg(
        str(path), _view(), raw, _visual(), calib.conversion_parameters(), palette_idx=0
    )
    got = read_radiometric_jpeg(str(path))
    assert got.raw_counts.shape == (160, 120)
    assert np.array_equal(got.raw_counts, upsample_raw_2x(raw))
    assert got.palette_name == "Ironbow"
    assert got.embedded_visual is not None
    assert got.embedded_visual.shape == (640, 480, 3)
    # YCbCr round trip is lossy by a few counts.
    assert np.mean(np.abs(got.embedded_visual.astype(np.int16) - _visual().astype(np.int16))) < 4
    decoded = cv2.imdecode(np.frombuffer(got.visible_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (640, 480, 3)
    fff = read_fff(extract_flir_payload(path.read_bytes()))
    assert {r.tag for r in fff.records} >= {0x01, 0x0E, 0x20, 0x21, 0x22, 0x2A}


def test_image_headers_match_the_gen1_layout(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    path = tmp_path / "headers.jpg"
    write_radiometric_jpeg(
        str(path), _view(), _raw_portrait(), _visual(), calib.conversion_parameters()
    )
    records = _records(path)
    # type, width, height, 0, 0, first/last column, first/last row, then two format words
    for tag, expected in (
        (0x20, (1, 120, 160, 0, 0, 0, 119, 0, 159, 14, 5)),
        (0x01, (2, 120, 160, 0, 0, 0, 119, 0, 159, 0, 0)),
        (0x0E, (3, 480, 640, 0, 0, 0, 479, 0, 639, 0, 5)),
    ):
        assert struct.unpack_from("<11H", records[tag], 0) == expected


@pytest.mark.parametrize("distance_m", [0.1, 3.0, 10.0])
@pytest.mark.parametrize("emissivity, transmission", [(1.0, 1.0), (0.9, 1.0), (0.9, 0.95)])
def test_standard_reader_matches_app(tmp_path, distance_m, emissivity, transmission):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    calib.emissivity = emissivity
    calib.tau_atmosphere = transmission
    raw = calib.celsius_to_raw(np.linspace(-10.0, 120.0, 80 * 60).reshape(80, 60))
    path = tmp_path / "reader.jpg"
    write_radiometric_jpeg(
        str(path), _view(), raw, _visual(), calib.conversion_parameters(), distance_m=distance_m
    )
    app = calib.raw_to_celsius(raw).repeat(2, axis=0).repeat(2, axis=1)
    assert np.max(np.abs(_standard_reader(path) - app)) < 0.1


def test_single_hot_pixel_keeps_its_peak(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    temps = np.full((80, 60), 22.0)
    temps[40, 30] = 100.0
    path = tmp_path / "spot.jpg"
    write_radiometric_jpeg(
        str(path), _view(), calib.celsius_to_raw(temps), None, calib.conversion_parameters()
    )
    got = _standard_reader(path)
    assert got.max() == pytest.approx(100.0, abs=0.1)
    assert np.argwhere(got > 50.0).tolist() == [[80, 60], [80, 61], [81, 60], [81, 61]]


def test_visible_jpeg_keeps_dual_view_size(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    path = tmp_path / "dual.jpg"
    write_radiometric_jpeg(
        str(path), _view(960), _raw_portrait(), _visual(), calib.conversion_parameters()
    )
    got = read_radiometric_jpeg(str(path))
    assert got.visible_bgr.shape == (640, 960, 3)


def test_missing_visual_omits_embedded_image(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    path = tmp_path / "novis.jpg"
    write_radiometric_jpeg(
        str(path), _view(), _raw_portrait(), None, calib.conversion_parameters()
    )
    got = read_radiometric_jpeg(str(path))
    assert got.embedded_visual is None


def _assert_temps_match(calib: FlirCalibration, raw: np.ndarray, path) -> None:
    write_radiometric_jpeg(
        str(path), _view(), raw, _visual(), calib.conversion_parameters(), palette_idx=1
    )
    got = read_radiometric_jpeg(str(path))
    up = upsample_raw_2x(raw)
    app = calib.raw_to_celsius(up)
    reader = flir_raw_to_celsius(
        got.raw_counts,
        got.planck,
        emissivity=got.camera_info["emissivity"],
        reflected_temp_k=got.camera_info["reflected_temp_k"],
        atmospheric_temp_k=got.camera_info["atmospheric_temp_k"],
        transmission=got.camera_info["transmission"],
    )
    assert np.max(np.abs(app - reader)) < 0.1


def test_planck_mapping_rbfo_matches_app(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    mapped = map_conversion_to_flir(calib.conversion_parameters())
    assert mapped["R1"] == RBFO["R"]
    assert mapped["R2"] == 1.0
    assert mapped["O"] == -RBFO["O"]
    _assert_temps_match(calib, _raw_portrait(), tmp_path / "rbfo.jpg")


def test_planck_mapping_rbfo_with_emissivity(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    calib.emissivity = 0.92
    calib.reflected_temp_k = 295.15
    _assert_temps_match(calib, _raw_portrait(), tmp_path / "emis.jpg")


def test_planck_mapping_shutter_offset(tmp_path):
    calib = FlirCalibration(mode=MODE_SHUTTER_OFFSET)
    calib.rsc_R, calib.rsc_B, calib.rsc_F = 16728.0, 1431.1, 1.0
    calib.linear_gain, calib.dynamic_offset = 25.0, 3200.0
    mapped = map_conversion_to_flir(calib.conversion_parameters())
    assert mapped["R1"] == pytest.approx(16728.0 * 25.0)
    assert mapped["O"] == -3200.0
    _assert_temps_match(calib, _raw_portrait(), tmp_path / "offset.jpg")


def test_written_file_has_honest_metadata_and_no_serial(tmp_path):
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    path = tmp_path / "meta.jpg"
    write_radiometric_jpeg(
        str(path), _view(), _raw_portrait(), _visual(), calib.conversion_parameters()
    )
    got = read_radiometric_jpeg(str(path))
    assert got.camera_info["software"] == "RoseDud"
    assert got.camera_info["model"] == "FLIR ONE"
    assert got.camera_info["serial"] == ""
    blob = path.read_bytes()
    assert b"RoseDud" in blob
    assert b"FLIR Systems AB" in blob
    # Camera part number, camera serial, lens part and lens serial are all left empty.
    info = _records(path)[0x20]
    for offset in (0xF4, 0x104, 0x190, 0x1A0):
        assert info[offset : offset + 16] == bytes(16)


def _qt_viewer(tmp_path):
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from rosedud.app import FlirViewerApp
    from rosedud.usb.streamer import FlirUsbStreamer

    app = QApplication.instance() or QApplication(sys.argv)
    calib = FlirCalibration()
    calib.set_rbfo(RBFO)
    viewer = FlirViewerApp(
        streamer=FlirUsbStreamer(calib=calib, mock_mode=True),
        calib=calib,
        snapshot_dir=str(tmp_path),
        settings=QSettings(str(tmp_path / "rosedud.ini"), QSettings.Format.IniFormat),
    )
    viewer.timer.stop()
    temps = np.full((60, 80), 25.0, dtype=np.float32)
    raw = np.full((60, 80), 9000, dtype=np.uint16)
    viewer.current_frame = RosebudFrame(
        frame_index=1,
        thermal_raw=raw,
        thermal_celsius=temps,
        visual_image=np.zeros((480, 640, 3), dtype=np.uint8),
        conversion=calib.conversion_parameters(),
        temps_calibrated=True,
    )
    return app, viewer


def test_snapshot_checkbox_off_writes_no_radiometric_file(tmp_path):
    app, viewer = _qt_viewer(tmp_path)
    try:
        assert viewer.chk_radiometric.isChecked() is False
        viewer._save_snapshot()
        names = os.listdir(tmp_path)
        assert any(n.startswith("snapshot_") for n in names)
        assert not any(n.startswith("radiometric_") for n in names)
    finally:
        viewer.close()
        app.processEvents()


def test_snapshot_checkbox_on_writes_radiometric_beside_snapshot(tmp_path):
    app, viewer = _qt_viewer(tmp_path)
    try:
        viewer.chk_radiometric.setChecked(True)
        viewer._save_snapshot()
        radios = [n for n in os.listdir(tmp_path) if n.startswith("radiometric_")]
        assert len(radios) == 1
        got = read_radiometric_jpeg(str(tmp_path / radios[0]))
        assert got.visible_bgr.shape == (640, 480, 3)
        assert got.raw_counts.shape == (160, 120)
        sidecar = next(n for n in os.listdir(tmp_path) if n.startswith("snapshot_"))
        stamp = sidecar[len("snapshot_") : -len(".json")]
        assert radios[0] == f"radiometric_{stamp}.jpg"
        listed = json.loads((tmp_path / sidecar).read_text(encoding="utf-8"))["files"]
        assert listed["radiometric"] == radios[0]
    finally:
        viewer.close()
        app.processEvents()


def _snapshot_without_radiometric(viewer, tmp_path) -> None:
    viewer.chk_radiometric.setChecked(True)
    viewer._save_snapshot()
    names = os.listdir(tmp_path)
    assert not any(n.startswith("radiometric_") for n in names)
    sidecar = next(n for n in names if n.startswith("snapshot_"))
    listed = json.loads((tmp_path / sidecar).read_text(encoding="utf-8"))["files"]
    assert "radiometric" not in listed


def test_uncalibrated_frame_writes_no_radiometric_file(tmp_path):
    app, viewer = _qt_viewer(tmp_path)
    try:
        viewer.current_frame.temps_calibrated = False
        _snapshot_without_radiometric(viewer, tmp_path)
    finally:
        viewer.close()
        app.processEvents()


def test_radiometric_failure_still_saves_the_snapshot(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("rosedud.app.write_radiometric_jpeg", fail)
    app, viewer = _qt_viewer(tmp_path)
    try:
        _snapshot_without_radiometric(viewer, tmp_path)
    finally:
        viewer.close()
        app.processEvents()
