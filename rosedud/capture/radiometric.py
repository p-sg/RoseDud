"""Radiometric JPEG writer and reader: a normal photo plus thermal counts."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from rosedud.capture.fff import (
    FffRecord,
    embed_fff_in_jpeg,
    extract_flir_payload,
    insert_app1_segments,
    read_fff,
    records_by_tag,
    write_fff,
)
from rosedud.fusion import COLORMAPS, apply_palette

TAG_RAW = 0x01
TAG_EMBEDDED = 0x0E
TAG_CAMERA_INFO = 0x20
TAG_MEASUREMENT = 0x21
TAG_PALETTE = 0x22
TAG_PIP = 0x2A

RAW_WIDTH = 120
RAW_HEIGHT = 160
EMBED_WIDTH = 480
EMBED_HEIGHT = 640
CAMERA_INFO_SIZE = 2476
MAKE = "FLIR Systems AB"
MODEL = "FLIR ONE"
SOFTWARE = "RoseDud"

# Generic overlay colors from the public palette layout (Y, Cr, Cb).
_PALETTE_SPECIALS = bytes(
    [170, 128, 128, 50, 128, 128, 67, 216, 98, 41, 110, 240, 100, 128, 128, 100, 110, 240]
)
# Empty measurement block of the size the Gen 1 app files always carry.
_MEASUREMENT = bytes.fromhex(
    "01000c0024000000000000000000000104000400000001000100000001000202"
    "010040000000000000000000000000003c00500031000000"
)


@dataclass
class RadiometricJpeg:
    raw_counts: np.ndarray
    planck: Dict[str, float]
    camera_info: Dict[str, Any]
    embedded_visual: Optional[np.ndarray]
    visible_jpeg: bytes
    visible_bgr: np.ndarray
    palette_name: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)


def map_conversion_to_flir(conversion: Dict[str, Any]) -> Dict[str, float]:
    """Map RoseDud's conversion dict onto the Planck fields a FLIR reader uses."""
    gain = float(conversion.get("gain", 1.0))
    offset = float(conversion["offset"])
    return {
        "R1": float(conversion["R"]) * gain,
        "B": float(conversion["B"]),
        "F": float(conversion["F"]),
        "R2": 1.0,
        "O": -offset,
    }


def flir_raw_to_celsius(
    raw: np.ndarray,
    planck: Dict[str, float],
    *,
    emissivity: float = 1.0,
    reflected_temp_k: float = 293.15,
    atmospheric_temp_k: float = 293.15,
    transmission: float = 1.0,
) -> np.ndarray:
    """Independent FLIR-form conversion, including CameraInfo emissivity."""
    r1 = float(planck["R1"])
    b = float(planck["B"])
    f = float(planck["F"])
    r2 = float(planck["R2"])
    offset = float(planck["O"])
    signal = r2 * (np.asarray(raw, dtype=np.float64) + offset)
    eps = max(float(emissivity), 1e-3)
    tau = float(transmission)
    if not 0.0 < tau <= 1.0:
        tau = 1.0
    if eps != 1.0 or tau != 1.0:
        s_refl = r1 / (np.exp(b / float(reflected_temp_k)) - f)
        s_atm = r1 / (np.exp(b / float(atmospheric_temp_k)) - f)
        signal = (signal - (1.0 - eps) * tau * s_refl - (1.0 - tau) * s_atm) / (eps * tau)
    signal = np.maximum(signal, 1e-6)
    ratio = np.maximum(r1 / signal + f, 1.0001)
    return (b / np.log(ratio) - 273.15).astype(np.float32)


def portrait_raw_from_frame(thermal_raw: np.ndarray, calib, lcf_applied: bool) -> np.ndarray:
    """Portrait raw counts, lens-corrected when that correction was applied to the frame."""
    raw = thermal_raw
    if lcf_applied:
        raw = calib.apply_lcf(raw)
    return cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)


def upsample_raw_2x(portrait_raw: np.ndarray) -> np.ndarray:
    """
    60×80 portrait counts -> 120×160 by repeating each pixel 2×2. Interpolating would
    lower the peak of small hot spots, so the file keeps the exact counts.
    """
    raw = np.asarray(portrait_raw, dtype=np.uint16)
    if raw.shape != (80, 60):
        raise ValueError(f"portrait raw must be 80x60, got {raw.shape}")
    return raw.repeat(2, axis=0).repeat(2, axis=1)


def _image_header(pixel_type: int, width: int, height: int, extra: int = 0) -> bytes:
    header = bytearray(32)
    struct.pack_into("<HHH", header, 0, pixel_type, width, height)
    # Valid area: first/last column, then first/last row (both start at 0).
    struct.pack_into("<HHHH", header, 10, 0, width - 1, 0, height - 1)
    if extra:
        struct.pack_into("<H", header, 20, extra)
    return bytes(header)


def _put_f32(buf: bytearray, offset: int, value: float) -> None:
    struct.pack_into("<f", buf, offset, float(value))


def _put_str(buf: bytearray, offset: int, text: str, size: int) -> None:
    raw = text.encode("ascii", "replace")[: size - 1]
    buf[offset : offset + size] = b"\x00" * size
    buf[offset : offset + len(raw)] = raw


def palette_ycrcb(palette_idx: int) -> Tuple[str, np.ndarray]:
    """256 YCrCb colors for a RoseDud palette index."""
    name = COLORMAPS[palette_idx][0]
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape(256, 1)
    bgr = apply_palette(ramp, 0.0, 1.0, palette_idx).reshape(1, 256, 3)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).reshape(256, 3)
    return name, ycrcb


def _palette_record(palette_idx: int) -> bytes:
    name, colors = palette_ycrcb(palette_idx)
    rec = bytearray(112 + 3 * len(colors))
    struct.pack_into("<H", rec, 0, len(colors))
    rec[6:24] = _PALETTE_SPECIALS
    filename = "".join(ch for ch in name.lower() if ch.isalnum()) + ".pal"
    _put_str(rec, 48, filename, 32)
    _put_str(rec, 80, name, 32)
    rec[112:] = colors.astype(np.uint8).tobytes()
    return bytes(rec)


def _pip_record() -> bytes:
    rec = bytearray(96)
    struct.pack_into("<f", rec, 0, 1.0)
    struct.pack_into("<hhhh", rec, 8, 0, RAW_WIDTH - 1, 0, RAW_HEIGHT - 1)
    return bytes(rec)


def _camera_info_record(
    raw_up: np.ndarray,
    planck: Dict[str, float],
    *,
    emissivity: float,
    reflected_temp_k: float,
    atmospheric_temp_k: float,
    distance_m: float,
    transmission: float,
    when: float,
) -> bytes:
    rec = bytearray(CAMERA_INFO_SIZE)
    rec[0:32] = _image_header(1, RAW_WIDTH, RAW_HEIGHT)
    struct.pack_into("<H", rec, 18, 14)
    struct.pack_into("<H", rec, 20, 5)
    _put_f32(rec, 0x20, emissivity)
    _put_f32(rec, 0x24, distance_m)
    _put_f32(rec, 0x28, reflected_temp_k)
    _put_f32(rec, 0x2C, atmospheric_temp_k)
    _put_f32(rec, 0x30, atmospheric_temp_k)
    _put_f32(rec, 0x34, transmission)
    _put_f32(rec, 0x3C, 0.5)
    _put_f32(rec, 0x40, 6.0)
    _put_f32(rec, 0x58, planck["R1"])
    _put_f32(rec, 0x5C, planck["B"])
    _put_f32(rec, 0x60, planck["F"])
    # Atmosphere model: alpha 1/2 (0x70, 0x74) and beta 1/2 (0x78, 0x7C) stay 0, so readers
    # get a transmission of exactly 1 at any distance. RoseDud does not model the air, and
    # FLIR's usual constants would shift hot objects by a degree or more.
    _put_f32(rec, 0x80, 1.9)
    _put_f32(rec, 0x8C, 8.0)
    # Wide clip range so a reader does not reject the frame; values are kelvin.
    for offset, value in (
        (0x90, 393.15),
        (0x94, 233.15),
        (0x98, 423.15),
        (0x9C, 213.15),
        (0xA0, 393.15),
        (0xA4, 233.15),
        (0xA8, 423.15),
        (0xAC, 213.15),
    ):
        _put_f32(rec, offset, value)
    struct.pack_into("<f", rec, 0xB0, 4.0)
    _put_str(rec, 0xD4, MODEL, 32)
    _put_str(rec, 0x114, SOFTWARE, 16)
    struct.pack_into("<i", rec, 0x308, int(round(planck["O"])))
    _put_f32(rec, 0x30C, planck["R2"])
    struct.pack_into("<HH", rec, 0x310, int(raw_up.min()), int(raw_up.max()))
    local = datetime.fromtimestamp(when).astimezone()
    tz_min = int(local.utcoffset().total_seconds() // 60) if local.utcoffset() else 0
    millis = int((when % 1) * 1000)
    struct.pack_into("<IIh", rec, 0x384, int(when), millis, tz_min)
    return bytes(rec)


def _exif_app1(width: int, height: int, when: float) -> bytes:
    """Minimal little-endian Exif APP1 payload (after the JPEG APP1 marker)."""
    stamp = datetime.fromtimestamp(when).strftime("%Y:%m:%d %H:%M:%S").encode("ascii")
    make = MAKE.encode("ascii") + b"\x00"
    model = MODEL.encode("ascii") + b"\x00"
    software = SOFTWARE.encode("ascii") + b"\x00"

    def rational(num: int, den: int = 1) -> bytes:
        return struct.pack("<II", num, den)

    # TIFF header + IFDs. Offsets are from the start of the TIFF block.
    tiff = bytearray()
    tiff.extend(b"II*\x00")
    tiff.extend(struct.pack("<I", 8))

    ifd0_count = 10
    ifd0_size = 2 + ifd0_count * 12 + 4
    extra_off = 8 + ifd0_size
    extras = bytearray()

    def add_extra(data: bytes) -> int:
        nonlocal extras
        if len(data) <= 4:
            raise ValueError("inline")
        off = extra_off + len(extras)
        extras.extend(data)
        if len(extras) % 2:
            extras.extend(b"\x00")
        return off

    make_off = add_extra(make)
    model_off = add_extra(model)
    software_off = add_extra(software)
    datetime_off = add_extra(stamp + b"\x00")
    xres_off = add_extra(rational(72))
    yres_off = add_extra(rational(72))

    exif_ifd_off = extra_off + len(extras)
    exif_count = 6
    exif_size = 2 + exif_count * 12 + 4
    exif_extra_off = exif_ifd_off + exif_size
    dto_off = exif_extra_off
    dtd_off = dto_off + 20

    def entry(tag: int, typ: int, count: int, value: bytes) -> bytes:
        if len(value) < 4:
            value = value + b"\x00" * (4 - len(value))
        return struct.pack("<HHI", tag, typ, count) + value[:4]

    ifd0 = bytearray(struct.pack("<H", ifd0_count))
    ifd0.extend(entry(0x010F, 2, len(make), struct.pack("<I", make_off)))
    ifd0.extend(entry(0x0110, 2, len(model), struct.pack("<I", model_off)))
    ifd0.extend(entry(0x0112, 3, 1, struct.pack("<HH", 1, 0)))
    ifd0.extend(entry(0x011A, 5, 1, struct.pack("<I", xres_off)))
    ifd0.extend(entry(0x011B, 5, 1, struct.pack("<I", yres_off)))
    ifd0.extend(entry(0x0128, 3, 1, struct.pack("<HH", 2, 0)))
    ifd0.extend(entry(0x0131, 2, len(software), struct.pack("<I", software_off)))
    ifd0.extend(entry(0x0132, 2, 20, struct.pack("<I", datetime_off)))
    ifd0.extend(entry(0x0213, 3, 1, struct.pack("<HH", 1, 0)))
    ifd0.extend(entry(0x8769, 4, 1, struct.pack("<I", exif_ifd_off)))
    ifd0.extend(struct.pack("<I", 0))

    exif = bytearray(struct.pack("<H", exif_count))
    exif.extend(entry(0x9000, 7, 4, b"0220"))
    exif.extend(entry(0x9003, 2, 20, struct.pack("<I", dto_off)))
    exif.extend(entry(0x9004, 2, 20, struct.pack("<I", dtd_off)))
    exif.extend(entry(0xA001, 3, 1, struct.pack("<HH", 1, 0)))
    exif.extend(entry(0xA002, 4, 1, struct.pack("<I", width)))
    exif.extend(entry(0xA003, 4, 1, struct.pack("<I", height)))
    exif.extend(struct.pack("<I", 0))

    tiff.extend(ifd0)
    tiff.extend(extras)
    tiff.extend(exif)
    tiff.extend(stamp + b"\x00")
    tiff.extend(stamp + b"\x00")
    return b"Exif\x00\x00" + bytes(tiff)


def _encode_visible_jpeg(view_bgr: np.ndarray, when: float) -> bytes:
    ok, encoded = cv2.imencode(".jpg", view_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise OSError("cannot encode visible JPEG")
    jpeg = encoded.tobytes()
    height, width = view_bgr.shape[:2]
    return insert_app1_segments(jpeg, [_exif_app1(width, height, when)])


def _bgr_to_ycbcr_bytes(image_bgr: np.ndarray) -> bytes:
    if image_bgr.shape[1] != EMBED_WIDTH or image_bgr.shape[0] != EMBED_HEIGHT:
        image_bgr = cv2.resize(image_bgr, (EMBED_WIDTH, EMBED_HEIGHT), interpolation=cv2.INTER_LINEAR)
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    ycbcr = ycrcb[:, :, [0, 2, 1]]
    return ycbcr.tobytes()


def _ycbcr_bytes_to_bgr(payload: bytes, width: int, height: int) -> np.ndarray:
    ycbcr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
    ycrcb = ycbcr[:, :, [0, 2, 1]]
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def write_radiometric_jpeg(
    path: str,
    view_bgr: np.ndarray,
    raw_portrait: np.ndarray,
    visual_bgr: Optional[np.ndarray],
    conversion: Dict[str, Any],
    *,
    emissivity: Optional[float] = None,
    reflected_temp_k: Optional[float] = None,
    atmospheric_temp_k: Optional[float] = None,
    distance_m: float = 1.0,
    palette_idx: int = 0,
    when: Optional[float] = None,
    upsample: bool = True,
) -> None:
    """
    Write a radiometric JPEG. ``view_bgr`` is the composed view, ``raw_portrait`` is
    portrait uint16 counts (80×60, or 160×120 if ``upsample`` is False), ``visual_bgr``
    is the visual camera image or None.
    """
    when = time.time() if when is None else when
    conversion = dict(conversion)
    emissivity = float(conversion.get("emissivity", 1.0) if emissivity is None else emissivity)
    reflected_temp_k = float(
        conversion.get("reflected_temp_k", 293.15) if reflected_temp_k is None else reflected_temp_k
    )
    atmospheric_temp_k = float(
        conversion.get("atmospheric_temp_k", 293.15)
        if atmospheric_temp_k is None
        else atmospheric_temp_k
    )
    transmission = float(conversion.get("transmission", 1.0))
    raw_up = upsample_raw_2x(raw_portrait) if upsample else np.asarray(raw_portrait, dtype=np.uint16)
    if raw_up.shape != (RAW_HEIGHT, RAW_WIDTH):
        raise ValueError(f"raw thermal must be {RAW_HEIGHT}x{RAW_WIDTH}, got {raw_up.shape}")

    planck = map_conversion_to_flir(conversion)
    raw_record = _image_header(2, RAW_WIDTH, RAW_HEIGHT) + raw_up.astype("<u2").tobytes()
    records = [
        FffRecord(
            TAG_CAMERA_INFO,
            _camera_info_record(
                raw_up,
                planck,
                emissivity=emissivity,
                reflected_temp_k=reflected_temp_k,
                atmospheric_temp_k=atmospheric_temp_k,
                distance_m=float(distance_m),
                transmission=transmission,
                when=when,
            ),
            version=114,
        ),
        FffRecord(TAG_PALETTE, _palette_record(palette_idx), version=104),
        FffRecord(TAG_MEASUREMENT, _MEASUREMENT, version=261),
        FffRecord(TAG_RAW, raw_record, subtype=2, version=101),
        FffRecord(TAG_PIP, _pip_record(), version=101),
    ]
    if visual_bgr is not None:
        embedded = _image_header(3, EMBED_WIDTH, EMBED_HEIGHT, extra=5) + _bgr_to_ycbcr_bytes(visual_bgr)
        records.append(FffRecord(TAG_EMBEDDED, embedded, subtype=2, version=100))

    jpeg = _encode_visible_jpeg(np.asarray(view_bgr), when)
    out = embed_fff_in_jpeg(jpeg, write_fff(records))
    with open(path, "wb") as f:
        f.write(out)


def _read_camera_info(blob: bytes) -> Dict[str, Any]:
    def f32(off: int) -> float:
        return struct.unpack_from("<f", blob, off)[0]

    def text(off: int, size: int) -> str:
        return blob[off : off + size].split(b"\x00", 1)[0].decode("latin1", "replace")

    return {
        "emissivity": f32(0x20),
        "distance_m": f32(0x24),
        "reflected_temp_k": f32(0x28),
        "atmospheric_temp_k": f32(0x2C),
        "transmission": f32(0x34),
        "R1": f32(0x58),
        "B": f32(0x5C),
        "F": f32(0x60),
        "O": struct.unpack_from("<i", blob, 0x308)[0],
        "R2": f32(0x30C),
        "model": text(0xD4, 32),
        "serial": text(0x104, 16),
        "software": text(0x114, 16),
        "raw_min": struct.unpack_from("<H", blob, 0x310)[0],
        "raw_max": struct.unpack_from("<H", blob, 0x312)[0],
    }


def read_radiometric_jpeg(path: str) -> RadiometricJpeg:
    with open(path, "rb") as f:
        jpeg = f.read()
    fff = read_fff(extract_flir_payload(jpeg))
    by_tag = records_by_tag(fff)
    raw_blob = by_tag[TAG_RAW].data
    pixel_type, width, height = struct.unpack_from("<HHH", raw_blob, 0)
    if pixel_type != 2:
        raise ValueError(f"unsupported raw type {pixel_type}")
    raw = np.frombuffer(raw_blob[32:], dtype="<u2").reshape(height, width).copy()
    info = _read_camera_info(by_tag[TAG_CAMERA_INFO].data)
    pal = by_tag.get(TAG_PALETTE)
    palette_name = ""
    if pal is not None:
        palette_name = pal.data[80:112].split(b"\x00", 1)[0].decode("latin1", "replace")
    embedded = None
    if TAG_EMBEDDED in by_tag:
        emb = by_tag[TAG_EMBEDDED].data
        etype, ewidth, eheight = struct.unpack_from("<HHH", emb, 0)
        if etype == 3 and len(emb) >= 32 + ewidth * eheight * 3:
            embedded = _ycbcr_bytes_to_bgr(emb[32 : 32 + ewidth * eheight * 3], ewidth, eheight)
    visible = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if visible is None:
        raise ValueError("visible JPEG did not decode")
    planck = {k: float(info[k]) for k in ("R1", "B", "F", "R2", "O")}
    return RadiometricJpeg(
        raw_counts=raw,
        planck=planck,
        camera_info=info,
        embedded_visual=embedded,
        visible_jpeg=jpeg,
        visible_bgr=visible,
        palette_name=palette_name,
    )
