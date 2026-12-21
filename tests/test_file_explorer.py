"""Sled file transfers, control-link readiness, saved files and the Camera Files dialog."""

import hashlib
import io
import json
import os
import sys
import threading
import time
import zipfile

import numpy as np
import pytest

import rosedud.usb.files as sled_files
import rosedud.usb.winusb as winusb_backend
from rosedud.lcf import build_synthetic_fff
from rosedud.usb.streamer import FileIOFetchCanceled, FileIOFetchError, FlirUsbStreamer
from rosedud.usb.iap2 import (
    IAP2LinkManager,
    is_valid_sled_filename,
    make_iap2_packet,
    pack_ea_payload,
    parse_iap2_packet,
)
from rosedud.usb.mock import (
    MOCK_MAP_NAME, MockSledTransport, build_mock_calib, build_mock_files,
)
from test_logging import _run_startup, _startup_packets


# ------------------------------------------------------------- transfers --

@pytest.fixture
def sled():
    """A mock streamer with one 10000-byte file, sent in 4096-byte chunks."""
    streamer = FlirUsbStreamer(mock_mode=True)
    streamer.connect()
    streamer.transport = MockSledTransport({"data.bin": bytes(range(250)) * 40})
    streamer.start()
    yield streamer
    streamer.stop()


def _no_open_streams(streamer):
    return not streamer.transport.link_mgr._streams


def test_fetch_progress(sled):
    seen = []
    assert sled.fetch_file("data.bin", progress=seen.append) == bytes(range(250)) * 40
    assert seen == [4096, 8192, 10000]
    assert _no_open_streams(sled)


def test_crc_error_is_retried_with_cleanup(sled, monkeypatch):
    link = sled.transport.link_mgr
    reads, closed = [], []
    send_read, send_close = link.send_read_file, link.send_close_file

    def corrupt_second_chunk(sid):
        send_read(sid)
        reads.append(sid)
        if len(reads) == 2:
            with link._lock:
                link._wire[-1] ^= 0xFF

    monkeypatch.setattr(link, "send_read_file", corrupt_second_chunk)
    monkeypatch.setattr(link, "send_close_file", lambda sid: (closed.append(sid), send_close(sid)))
    data = sled.fetch_file("data.bin")
    assert data == bytes(range(250)) * 40  # nothing left over from the first attempt
    assert closed == [reads[0]]
    assert _no_open_streams(sled)


def test_gives_up_after_the_attempt_limit(sled, monkeypatch):
    link = sled.transport.link_mgr
    opens = []
    send_open, send_read = link.send_open_file, link.send_read_file

    def corrupt(sid):
        send_read(sid)
        with link._lock:
            link._wire[-1] ^= 0xFF

    monkeypatch.setattr(link, "send_open_file", lambda n, mode="r": (opens.append(n), send_open(n, mode)))
    monkeypatch.setattr(link, "send_read_file", corrupt)
    with pytest.raises(FileIOFetchError, match="CRC error"):
        sled.fetch_file("data.bin", attempts=2)
    assert len(opens) == 2
    assert _no_open_streams(sled)


def test_cancel_closes_the_file_and_frees_the_channel(sled):
    cancel = threading.Event()
    with pytest.raises(FileIOFetchCanceled):
        sled.fetch_file("data.bin", cancel=cancel, progress=lambda _n: cancel.set())
    assert _no_open_streams(sled)
    assert len(sled.fetch_file("data.bin")) == 10000


def test_size_cap(sled):
    with pytest.raises(FileIOFetchError, match="larger than"):
        sled.fetch_file("data.bin", max_bytes=5000)
    assert _no_open_streams(sled)


@pytest.mark.parametrize("code,text", [
    (-13, "permission"), (-2, "not found"), (-3, "already open"), (-1, "invalid mode"),
    (-99, "-99"),
])
def test_open_errors_are_final_and_carry_the_code(sled, monkeypatch, code, text):
    link = sled.transport.link_mgr
    opens = []

    def refuse(path, mode="r"):
        opens.append(path)
        link.control_messages.put({
            "type": "openFileStatus",
            "data": {"path": path, "mode": mode, "streamIdentifier": code},
        })

    monkeypatch.setattr(link, "send_open_file", refuse)
    with pytest.raises(FileIOFetchError, match=text) as e:
        sled.fetch_file("data.bin")
    assert e.value.code == code
    assert len(opens) == 1
    probe = sled.probe("data.bin")
    assert (probe.ok, probe.code) == (False, code)
    assert text in probe.message


def test_probe_reads_nothing_and_closes(sled, monkeypatch):
    monkeypatch.setattr(sled.transport.link_mgr, "send_read_file", lambda _sid: pytest.fail("read"))
    assert sled.probe("data.bin").ok
    assert sled.probe("missing.bin").code == -2
    assert _no_open_streams(sled)


@pytest.mark.parametrize("name,ok", [
    ("calib.rsc", True), ("a-b_c(1).txt", True),
    ("", False), ("a/b", False), ("a\\b", False), ("a b", False), ("!x", False),
    ("..", False), (".", False), ("x\n", False), ("é.txt", False),
])
def test_name_validation(sled, monkeypatch, name, ok):
    assert is_valid_sled_filename(name) is ok
    if not ok:
        monkeypatch.setattr(sled.transport.link_mgr, "send_open_file", lambda *_a, **_k: pytest.fail("sent"))
        with pytest.raises(FileIOFetchError, match="not a valid"):
            sled.fetch_file(name)
        assert sled.probe(name).code == -13


# ------------------------------------------------------------- connecting --

class _RunningSled:
    """
    A sled whose iAP2 session outlived the previous host: no SYN, host packets accepted only
    with the next number in sequence, unacknowledged packets sent again and again.
    """

    def __init__(self, expected_seq, stale_ack):
        self.expected = expected_seq
        self.accepted, self.dropped = [], []
        self.unacked = [
            (200, stale_ack, self._json("batteryVoltageUpdate", voltage=3.9, percentage=80)),
            (201, (expected_seq - 1) & 0xFF, self._json("batteryVoltageUpdate", voltage=3.9, percentage=80)),
        ]
        self.next_seq = 202
        self.last_resend = 0.0
        self.out = []

    @staticmethod
    def _json(kind, **data):
        return pack_ea_payload(1, json.dumps({"type": kind, "data": data}).encode() + b"\0")

    def _send(self, payload):
        item = (self.next_seq, (self.expected - 1) & 0xFF, payload)
        self.next_seq += 1
        self.unacked.append(item)
        self.out.append(item)

    def write(self, data):
        parsed = parse_iap2_packet(data)
        if parsed is None:
            return
        _ctrl, seq, ack, _session, payload = parsed
        if seq != self.expected:
            self.dropped.append(seq)
            return
        self.unacked = [u for u in self.unacked if u[0] > ack]
        if not payload:
            return
        self.expected = (self.expected + 1) & 0xFF
        self.accepted.append(payload)
        if payload[4:6] == b"\xea\x00":
            self._send(self._json("sledInformation", operatingMode="operational"))
        elif b"openFile" in payload:
            self._send(self._json("openFileStatus", path="x", mode="r", streamIdentifier=7))

    def read(self, _pipe, _size):
        if not self.out and time.monotonic() - self.last_resend > 0.2:
            self.last_resend = time.monotonic()
            self.out = list(self.unacked)
        if not self.out:
            time.sleep(0.01)
            return b""
        seq, ack, payload = self.out.pop(0)
        return make_iap2_packet(ctrl=0x40, seq=seq, ack=ack, session=2, payload=payload)


@pytest.mark.parametrize("expected_seq", [10, 254])  # 254: the numbering wraps around
def test_reconnect_continues_the_running_session(expected_seq):
    sled = _RunningSled(expected_seq, stale_ack=expected_seq - 4)
    mgr = IAP2LinkManager(write_fn=sled.write, read_fn=sled.read, log_fn=lambda _m: None)
    mgr.start()
    try:
        assert mgr.link_ready.wait(timeout=5.0)
        assert mgr.wait_for_sled_information(3.0) == {"operatingMode": "operational"}
        mgr.send_open_file("x")
        assert mgr.wait_for_control("openFileStatus", timeout_s=3.0) is not None
        deadline = time.monotonic() + 3.0
        while sled.unacked and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        mgr.running = False
        mgr.join(timeout=2.0)
    assert mgr.joined_session
    assert sled.dropped == []
    assert sled.unacked == []
    assert [p[4:6] for p in sled.accepted[:3]] == [b"\x1d\x02", b"\xea\x01", b"\xea\x00"]


def test_fresh_connect_is_not_treated_as_a_running_session():
    assert _run_startup(_startup_packets()).joined_session is False


class _FakeInterface:
    is_open = True
    path = "fake"
    closed = 0

    def close(self):
        self.closed += 1

    def __init__(self, calls):
        self.calls = calls

    def open(self):
        return True

    def control_transfer(self, _rt, _req, alt, index):
        self.calls.append((index, alt))
        return True

    def set_alt_setting(self, _alt):
        return True

    def reset_pipe(self, _ep):
        pass


def test_winusb_connect_does_not_wait_for_sled_information(monkeypatch, caplog):
    """It only arrives once the endpoints are read, i.e. after connect() returns."""
    caplog.set_level("INFO", logger="rosedud")

    class Link(winusb_backend.IAP2LinkManager):
        def start(self):
            self.link_ready.set()

    monkeypatch.setattr(winusb_backend, "IAP2LinkManager", Link)
    calls = []
    t = winusb_backend.WinUsbTransport()
    t.intf0 = t.intf1 = t.intf2 = _FakeInterface(calls)
    started = time.monotonic()
    assert t.connect()
    assert time.monotonic() - started < 4.0
    assert calls == [(2, 0), (1, 0), (1, 1), (2, 1)]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("gone", [True, False])
def test_winusb_reopens_a_dead_handle(monkeypatch, caplog, gone):
    """The sled restarted right after we opened it: silent handle, then a working one."""
    caplog.set_level("INFO", logger="rosedud")
    links = []

    class Link(winusb_backend.IAP2LinkManager):
        def start(self):
            links.append(self)
            if len(links) == 2:
                self.link_ready.set()

    monkeypatch.setattr(winusb_backend, "IAP2LinkManager", Link)
    monkeypatch.setattr(winusb_backend, "HANDSHAKE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(winusb_backend, "get_interface_path", lambda _g: None if gone else "fake")
    t = winusb_backend.WinUsbTransport()
    t.intf0 = t.intf1 = t.intf2 = _FakeInterface([])
    assert t.connect()
    assert len(links) == 2 and t.intf0.closed == 1
    assert links[0].running is False and t.link_mgr is links[1]
    assert "reopening" in caplog.text


# -------------------------------------------------------------- saved files --

def _write(folder, files, *names):
    for n in names:
        sled_files.save_file(str(folder), n, files[n])


def test_save_file_replaces_atomically(tmp_path):
    folder = str(tmp_path / "new")
    sled_files.save_file(folder, "a.txt", b"one")
    path = sled_files.save_file(folder, "a.txt", b"two")
    assert open(path, "rb").read() == b"two"
    assert os.listdir(folder) == ["a.txt"]


def test_calib_crc():
    calib = build_mock_calib()
    assert sled_files.calib_crc_ok(calib) is True
    assert sled_files.calib_crc_ok(calib.replace(b"1.25", b"1.26")) is False
    assert sled_files.calib_crc_ok(b"no crc line") is None


def test_prepare_calibration_extracts_from_the_archive(tmp_path):
    _write(tmp_path, build_mock_files(), "CameraFiles.zip")
    (tmp_path / "calib.rsc").write_bytes(b"left over from something else")
    got = sled_files.prepare_calibration(str(tmp_path))
    assert (tmp_path / "calib.rsc").read_bytes() == build_mock_calib()
    assert os.path.basename(got.lcf_path) == MOCK_MAP_NAME
    assert got.notes == []


def test_map_named_in_calib_is_preferred_and_paths_are_flattened():
    grid = np.zeros((18, 13))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("maps/first_LCFMap.fff", b"wrong")
        zf.writestr("../../evil/right_LCFMap.fff", build_synthetic_fff(grid, grid))
    calib, (name, data) = sled_files.extract_from_camera_zip(buf.getvalue(), "right_LCFMap.fff")
    assert calib is None
    assert name == "right_LCFMap.fff" and data != b"wrong"


def test_prepare_calibration_failures(tmp_path):
    (tmp_path / "calib.rsc").write_bytes(build_mock_calib())  # not enough without the archive
    with pytest.raises(ValueError, match="download CameraFiles.zip"):
        sled_files.prepare_calibration(str(tmp_path))
    damaged = bytearray(build_mock_files()["CameraFiles.zip"])
    damaged[60] ^= 0xFF
    (tmp_path / "CameraFiles.zip").write_bytes(bytes(damaged))
    with pytest.raises(ValueError, match="damaged"):
        sled_files.prepare_calibration(str(tmp_path))
    for member, error in (("calib.rsc", "no calibration values"), ("other.txt", "contains no")):
        with zipfile.ZipFile(tmp_path / "CameraFiles.zip", "w") as zf:
            zf.writestr(member, b"junk")
        with pytest.raises(ValueError, match=error):
            sled_files.prepare_calibration(str(tmp_path))


# ---------------------------------------------------------------------- CLI --

def test_cli_fetch_mock(tmp_path):
    import rosedud.app as flir_app

    args = flir_app.parse_args(["--mock", "--fetch", "version.txt", "--out", str(tmp_path)])
    assert flir_app.run_fetch(args) == 0
    assert (tmp_path / "version.txt").read_bytes() == build_mock_files()["version.txt"]
    args = flir_app.parse_args(["--mock", "--fetch", "nope.txt", "--out", str(tmp_path)])
    assert flir_app.run_fetch(args) == 1


# ------------------------------------------------------------------- dialog --

@pytest.fixture
def gui(tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    import rosedud.app as flir_app
    from rosedud.calib import FlirCalibration

    app = QApplication.instance() or QApplication(sys.argv)
    monkeypatch.setattr(flir_app, "CAMERA_FILES_DIR", str(tmp_path / "camera_files"))
    calib = FlirCalibration()
    streamer = FlirUsbStreamer(calib=calib, mock_mode=True)
    streamer.connect()
    streamer.start()
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    viewer = flir_app.FlirViewerApp(streamer, calib, str(tmp_path), settings)
    viewer.timer.stop()
    viewer._open_camera_files()

    def pump(until, timeout=20.0):
        deadline = time.monotonic() + timeout
        while not until():
            assert time.monotonic() < deadline, "timed out"
            app.processEvents()
            time.sleep(0.01)

    yield viewer, viewer._files_dialog, pump
    viewer.close()
    app.processEvents()


def _status(dialog):
    return {dialog.table.item(r, 0).text(): dialog.table.item(r, 2).text()
            for r in range(dialog.table.rowCount())}


def test_dialog_download_all_and_use_as_calibration(gui):
    viewer, dialog, pump = gui
    assert dialog.folder.endswith("mock")
    assert not viewer.chk_fusion_factory.isEnabled()

    dialog.btn_all.click()
    assert dialog.busy and not dialog.btn_all.isEnabled() and dialog.btn_cancel.isEnabled()
    pump(lambda: not dialog.busy)
    status = _status(dialog)
    assert status.pop("lepton-cal-workaround.txt") == "Not on this unit"
    assert set(status.values()) == {"Downloaded"}
    assert "calib.rsc" not in status  # only exists inside CameraFiles.zip
    row = dialog._all_names().index("version.txt")
    version = build_mock_files()["version.txt"]
    assert dialog.table.item(row, 3).text() == str(len(version))
    assert dialog.table.item(row, 4).toolTip() == hashlib.sha256(version).hexdigest()
    # Video kept running during the transfers.
    assert viewer.streamer.get_latest_frame(timeout=1.0) is not None

    dialog.btn_use.click()
    assert viewer.calib.fusion_magnification == 1.25
    assert viewer.calib.lcf_active
    assert viewer.chk_fusion_factory.isChecked() and viewer.slider_fusion_distance.isEnabled()
    assert viewer.fusion_distance_m == pytest.approx(2.0)
    # Synthetic calibration must never be remembered for a real sled.
    assert viewer.settings.value("calibration/calib_path") is None


def test_dialog_check_manual_name_and_cancel(gui):
    _viewer, dialog, pump = gui
    dialog.edit_name.setText("other.txt")
    dialog.btn_add.click()
    assert dialog._selected_names() == ["other.txt"]
    dialog.btn_check.click()
    pump(lambda: not dialog.busy)
    assert _status(dialog)["other.txt"] == "Not on this unit"
    assert _status(dialog)["CameraFiles.zip"] == "Available"
    assert not os.path.exists(dialog.folder)

    dialog.btn_all.click()
    dialog.btn_cancel.click()
    pump(lambda: not dialog.busy)
    assert "Canceled." in dialog.log.toPlainText()
    assert "Downloaded" not in _status(dialog).values()


def test_calibration_is_remembered_and_forgotten(gui, tmp_path):
    import rosedud.app as flir_app

    viewer, dialog, _pump = gui
    _write(tmp_path / "real", build_mock_files(), "CameraFiles.zip")
    files = sled_files.prepare_calibration(str(tmp_path / "real"))
    viewer.streamer.mock_mode = False
    viewer._use_calibration(files)

    def resolve(*argv):
        return flir_app.resolve_calibration_paths(flir_app.parse_args(list(argv)), viewer.settings)

    assert resolve() == (files.calib_path, files.lcf_path)
    other = tmp_path / "other.rsc"
    other.write_bytes(b"x")
    assert resolve("--calib", str(other)) == (str(other), files.lcf_path)
    # A damaged remembered map is skipped instead of stopping the app.
    with open(files.lcf_path, "wb") as f:
        f.write(b"FFF\0")
    assert resolve()[1] is None
    dialog.btn_forget.click()
    assert resolve()[0] != files.calib_path
