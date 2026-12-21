"""
Files on the sled's calibration partition: known names, saving, and using them.

The sled has no directory listing, so the names have to be known. This module holds
names and descriptions only; the contents are specific to each unit.
"""

from __future__ import annotations

import io
import os
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rosedud.calib import FlirCalibration
from rosedud.lcf import LensCorrectionMap

CALIB_NAME = "calib.rsc"
CAMERA_ZIP_NAME = "CameraFiles.zip"
LCF_SUFFIX = "_lcfmap.fff"
MAX_ZIP_MEMBER_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class SledFile:
    name: str
    description: str


KNOWN_FILES: Tuple[SledFile, ...] = (
    SledFile(CAMERA_ZIP_NAME, "Factory calibration: calib.rsc and the lens-correction map"),
    SledFile("manufacturing_data.txt", "Serial and part numbers (private)"),
    SledFile("version.txt", "Log of firmware updates applied to this unit"),
    SledFile("version_dv.txt", "Firmware version file (dv)"),
    SledFile("version_op.txt", "Operational firmware version"),
    SledFile("version_up.txt", "Updater firmware version"),
    SledFile("lepton-cal-workaround.txt", "Marker: the sled patched the Lepton's calibration"),
)


def save_file(folder: str, name: str, data: bytes) -> str:
    """Write *data* to folder/name, replacing an existing file only once fully written."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    tmp = path + ".part"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def calib_crc_ok(data: bytes) -> Optional[bool]:
    """Check calib.rsc's own "# CRC32 <hex>" last line. None if it has no such line."""
    m = re.search(rb"# CRC32 ([0-9a-fA-F]{8})\s*\Z", data)
    if m is None:
        return None
    return zlib.crc32(data[:m.start()]) == int(m.group(1), 16)


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    if info.file_size > MAX_ZIP_MEMBER_BYTES:
        raise ValueError(f"{info.filename} is implausibly large ({info.file_size} bytes)")
    return zf.read(info)  # checks the member's CRC


def _base_name(info: zipfile.ZipInfo) -> str:
    return info.filename.replace("\\", "/").rsplit("/", 1)[-1]


def extract_from_camera_zip(
    data: bytes, map_name: Optional[str] = None
) -> Tuple[Optional[bytes], Optional[Tuple[str, bytes]]]:
    """
    (calib.rsc contents, (map file name, map contents)) from a CameraFiles.zip; either is
    None when missing. *map_name* is the map calib.rsc refers to; without a match, the
    first lens-correction map is taken. ValueError if the archive is damaged.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            files = [i for i in zf.infolist() if not i.is_dir()]
            calib = next((i for i in files if _base_name(i).lower() == CALIB_NAME), None)
            maps = [i for i in files if _base_name(i).lower().endswith(LCF_SUFFIX)]
            wanted = (map_name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
            lcf = next((i for i in maps if _base_name(i).lower() == wanted),
                       maps[0] if maps else None)
            return (
                _read_member(zf, calib) if calib else None,
                (_base_name(lcf), _read_member(zf, lcf)) if lcf else None,
            )
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as e:
        raise ValueError(f"{CAMERA_ZIP_NAME} is damaged: {e}") from e


@dataclass
class CalibrationFiles:
    calib_path: str
    lcf_path: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def prepare_calibration(folder: str) -> CalibrationFiles:
    """
    Extract calib.rsc and the lens-correction map from the CameraFiles.zip in *folder*, next
    to it, and check both. ValueError if the archive is missing or has no usable calib.rsc.
    """
    notes: List[str] = []
    zip_path = os.path.join(folder, CAMERA_ZIP_NAME)
    if not os.path.isfile(zip_path):
        raise ValueError(f"download {CAMERA_ZIP_NAME} first")
    with open(zip_path, "rb") as f:
        zip_data = f.read()

    calib_data, _ = extract_from_camera_zip(zip_data)
    if calib_data is None:
        raise ValueError(f"{CAMERA_ZIP_NAME} contains no {CALIB_NAME}")
    if b".calib." not in calib_data:
        raise ValueError(f"{CALIB_NAME} holds no calibration values")
    if calib_crc_ok(calib_data) is False:
        notes.append(f"Warning: {CALIB_NAME} fails its own CRC check and may be damaged")
    calib_path = save_file(folder, CALIB_NAME, calib_data)
    parsed = FlirCalibration(calib_path)

    _, lcf = extract_from_camera_zip(zip_data, parsed.lcf_file_name)
    if lcf is None:
        notes.append(f"{CAMERA_ZIP_NAME} contains no lens-correction map")
        return CalibrationFiles(calib_path, None, notes)
    name, data = lcf
    try:
        LensCorrectionMap.from_bytes(data)
    except (ValueError, struct.error) as e:
        raise ValueError(f"{name} is not a usable lens-correction map: {e}") from e
    return CalibrationFiles(calib_path, save_file(folder, name, data), notes)
