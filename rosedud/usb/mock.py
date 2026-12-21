"""
Synthetic FileIO peer for mock mode: answers openFile / readFile / closeFile with made-up
files, using the real packet framing, so the file dialog works without hardware.
"""

from __future__ import annotations

import io
import queue
import threading
import time
import zipfile
import zlib
from typing import Dict, Optional

import numpy as np

from rosedud.lcf import build_synthetic_fff
from rosedud.usb.iap2 import is_valid_sled_filename, pack_fileio_packet

MOCK_MAP_NAME = "mock_LCFMap.fff"


def build_mock_calib() -> bytes:
    """A made-up calib.rsc, ending in its CRC line like the real one."""
    fusion = ".calib.visual.fusion.leExFOL2"
    body = "\r\n".join((
        "# Synthetic calibration for mock mode",
        f"{fusion}.C0X double 0",
        f"{fusion}.C0Y double 0",
        f"{fusion}.C1X double -10",
        f"{fusion}.C1Y double -20",
        f"{fusion}.magnQuote double 1.25",
        f"{fusion}.rotAngle double 0",
        f"{fusion}.fixFusionDistance double 2",
        f'.calib.lensCorr.ds_we_ap_fi_leExFOL2.fileName text "{MOCK_MAP_NAME}"',
        "",
    )).encode()
    return body + b"# CRC32 %08x\r\n" % zlib.crc32(body)


def build_mock_files() -> Dict[str, bytes]:
    """Made-up file contents; nothing here comes from a real unit."""
    grid = np.zeros((18, 13))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("CameraFiles/system/calib.rsc", build_mock_calib())
        zf.writestr(f"CameraFiles/system/maps/{MOCK_MAP_NAME}", build_synthetic_fff(grid, grid))
    return {
        "CameraFiles.zip": buf.getvalue(),
        "manufacturing_data.txt": b"mock data, no real serial numbers\n",
        "version.txt": b"mock\n",
        "version_dv.txt": b"version_dv=0.0.0\n",
        "version_op.txt": b"version_op=0.0.0\n",
        "version_up.txt": b"version_up=0.0.0\n",
    }


class MockSledLink:
    """The part of IAP2LinkManager that file transfers use, backed by a dict of files."""

    def __init__(self, files: Dict[str, bytes], chunk_size: int = 4096):
        self.files = files
        self.chunk_size = chunk_size
        self.link_ready = threading.Event()
        self.link_ready.set()
        self.sled_info = {"operatingMode": "mock"}
        self.control_messages: queue.Queue = queue.Queue()
        self._streams: Dict[int, list] = {}  # id -> [name, read position]
        self._next_id = 3
        self._wire = bytearray()
        self._lock = threading.Lock()

    def drain_control_messages(self) -> None:
        while not self.control_messages.empty():
            self.control_messages.get_nowait()

    def wait_for_control(self, msg_type: str, timeout_s: float) -> Optional[dict]:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                msg = self.control_messages.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if msg["type"] == msg_type:
                return msg

    def send_open_file(self, path: str, mode: str = "r") -> None:
        with self._lock:
            if mode != "r" or not is_valid_sled_filename(path):
                sid = -13
            elif path not in self.files:
                sid = -2
            elif any(name == path for name, _pos in self._streams.values()):
                sid = -3
            else:
                sid = self._next_id
                self._next_id += 1
                self._streams[sid] = [path, 0]
        self.control_messages.put({
            "type": "openFileStatus",
            "data": {"path": path, "mode": mode, "streamIdentifier": sid},
        })

    def send_read_file(self, stream_id: int) -> None:
        with self._lock:
            stream = self._streams.get(stream_id)
            if stream is None:
                return
            name, pos = stream
            chunk = self.files[name][pos:pos + self.chunk_size]
            stream[1] += len(chunk)
            self._wire += pack_fileio_packet(chunk, stream_id)
            if not chunk:
                del self._streams[stream_id]  # like the sled, close at end of file

    def send_close_file(self, stream_id: int) -> None:
        with self._lock:
            status = 0 if self._streams.pop(stream_id, None) else -2
        self.control_messages.put({
            "type": "fileClosed", "data": {"streamIdentifier": stream_id, "status": status},
        })

    def read_wire(self, size: int) -> bytes:
        with self._lock:
            out = bytes(self._wire[:size])
            del self._wire[:size]
            return out


class MockSledTransport:
    def __init__(self, files: Optional[Dict[str, bytes]] = None):
        self.link_mgr = MockSledLink(build_mock_files() if files is None else files)

    def connect(self, timeout_sec: float = 15.0) -> bool:
        return True

    def read_fileio(self, size: int = 4096, timeout_ms: int = 50) -> bytes:
        return self.link_mgr.read_wire(size)

    def read_frame(self, size: int = 65536, timeout_ms: int = 500) -> bytes:
        return b""

    def close(self) -> None:
        pass
