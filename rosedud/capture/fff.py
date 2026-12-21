"""FFF container and FLIR APP1 chunks used by radiometric JPEG files."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

FFF_MAGIC = b"FFF\x00"
FFF_VERSION = 100
INDEX_OFFSET = 64
INDEX_SLOTS = 14
INDEX_ENTRY_SIZE = 32
FIRST_RECORD_OFFSET = 512
APP1_CHUNK_MAX = 65524
FLIR_APP1_PREFIX = b"FLIR\x00\x01"


@dataclass
class FffRecord:
    tag: int
    data: bytes
    subtype: int = 1
    version: int = 100
    ident: int = 1


@dataclass
class FffFile:
    records: List[FffRecord]
    raw: bytes


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _align(offset: int, alignment: int = 4) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def _swap32_words(buf: bytes) -> bytes:
    out = bytearray(buf)
    for i in range(0, len(out) - 3, 4):
        out[i : i + 4] = out[i : i + 4][::-1]
    return bytes(out)


def _index_entry_to_le(entry: bytes) -> bytes:
    tag, subtype, version, ident, offset, length = struct.unpack_from(">HHIIII", entry, 0)
    crc = struct.unpack_from(">I", entry, 28)[0]
    out = bytearray(INDEX_ENTRY_SIZE)
    struct.pack_into("<HHIIII", out, 0, tag, subtype, version, ident, offset, length)
    struct.pack_into("<I", out, 28, crc)
    return bytes(out)


def header_crc(header: bytes, directory: bytes) -> int:
    """CRC-32 of the header and directory after converting both from BE to LE."""
    if len(header) != INDEX_OFFSET:
        raise ValueError("FFF header must be 64 bytes")
    header_crc0 = bytearray(header)
    header_crc0[60:64] = b"\x00\x00\x00\x00"
    le_header = _swap32_words(bytes(header_crc0))
    le_index = b"".join(
        _index_entry_to_le(directory[i : i + INDEX_ENTRY_SIZE])
        for i in range(0, len(directory), INDEX_ENTRY_SIZE)
    )
    return _crc32(le_header + le_index)


def write_fff(records: Sequence[FffRecord], slots: int = INDEX_SLOTS) -> bytes:
    """Pack records into an FFF container with a 14-slot directory by default."""
    if len(records) > slots:
        raise ValueError("too many FFF records for the directory")

    blobs: List[Tuple[FffRecord, int]] = []
    offset = FIRST_RECORD_OFFSET
    body = bytearray()
    for record in records:
        offset = _align(offset)
        pad = offset - (FIRST_RECORD_OFFSET + len(body))
        if pad:
            body.extend(b"\x00" * pad)
        blobs.append((record, offset))
        body.extend(record.data)
        offset += len(record.data)

    directory = bytearray(slots * INDEX_ENTRY_SIZE)
    for i, (record, rec_off) in enumerate(blobs):
        crc = _crc32(record.data)
        struct.pack_into(
            ">HHIIIIII",
            directory,
            i * INDEX_ENTRY_SIZE,
            record.tag,
            record.subtype,
            record.version,
            record.ident,
            rec_off,
            len(record.data),
            0,
            0,
        )
        struct.pack_into(">I", directory, i * INDEX_ENTRY_SIZE + 28, crc)

    total = FIRST_RECORD_OFFSET + len(body)
    header = bytearray(INDEX_OFFSET)
    header[0:4] = FFF_MAGIC
    struct.pack_into(">III", header, 20, FFF_VERSION, INDEX_OFFSET, slots)
    struct.pack_into(">I", header, 32, 2)
    struct.pack_into(">I", header, 52, total)
    crc = header_crc(bytes(header), bytes(directory))
    struct.pack_into(">I", header, 60, crc)

    out = bytearray(total)
    out[0:INDEX_OFFSET] = header
    out[INDEX_OFFSET : INDEX_OFFSET + len(directory)] = directory
    out[FIRST_RECORD_OFFSET:] = body
    return bytes(out)


def read_fff(data: bytes) -> FffFile:
    """Parse an FFF container. Raises ValueError if the header or a CRC is wrong."""
    if len(data) < FIRST_RECORD_OFFSET or not data.startswith(FFF_MAGIC):
        raise ValueError("not an FFF container")
    version, index_off, slots = struct.unpack_from(">III", data, 20)
    if version < 100 or version >= 200:
        raise ValueError(f"unsupported FFF version {version}")
    if index_off + slots * INDEX_ENTRY_SIZE > len(data):
        raise ValueError("FFF directory is truncated")
    header = data[:INDEX_OFFSET]
    directory = data[index_off : index_off + slots * INDEX_ENTRY_SIZE]
    stored = struct.unpack_from(">I", header, 60)[0]
    if stored and stored != header_crc(header, directory):
        raise ValueError("FFF header CRC mismatch")

    records: List[FffRecord] = []
    for i in range(slots):
        pos = i * INDEX_ENTRY_SIZE
        tag, subtype, version, ident, offset, length = struct.unpack_from(">HHIIII", directory, pos)
        if tag == 0:
            continue
        crc = struct.unpack_from(">I", directory, pos + 28)[0]
        blob = data[offset : offset + length]
        if len(blob) != length:
            raise ValueError(f"FFF record {tag:#x} is truncated")
        if crc and crc != _crc32(blob):
            raise ValueError(f"FFF record {tag:#x} CRC mismatch")
        records.append(FffRecord(tag=tag, data=blob, subtype=subtype, version=version, ident=ident))
    return FffFile(records=records, raw=data)


def records_by_tag(fff: FffFile) -> Dict[int, FffRecord]:
    return {record.tag: record for record in fff.records}


def split_app1_chunks(payload: bytes) -> List[bytes]:
    """Split an FFF payload into FLIR APP1 chunk bodies (prefix + index + bytes)."""
    if not payload:
        raise ValueError("empty FFF payload")
    chunks = [payload[i : i + APP1_CHUNK_MAX] for i in range(0, len(payload), APP1_CHUNK_MAX)]
    last = len(chunks) - 1
    if last > 255:
        raise ValueError("FFF payload needs more than 256 APP1 chunks")
    out = []
    for i, chunk in enumerate(chunks):
        out.append(FLIR_APP1_PREFIX + bytes((i, last)) + chunk)
    return out


def join_app1_chunks(chunks: Iterable[bytes]) -> bytes:
    """Reassemble FLIR APP1 chunk bodies into the FFF payload."""
    by_index: Dict[int, bytes] = {}
    last: Optional[int] = None
    version: Optional[int] = None
    for chunk in chunks:
        if len(chunk) < 8 or chunk[:4] != b"FLIR" or chunk[4] != 0:
            raise ValueError("not a FLIR APP1 chunk")
        version = chunk[5]
        idx, chunk_last = chunk[6], chunk[7]
        if last is None:
            last = chunk_last
        elif last != chunk_last:
            raise ValueError("FLIR APP1 last-index mismatch")
        by_index[idx] = chunk[8:]
    if last is None or version is None:
        raise ValueError("no FLIR APP1 chunks")
    missing = [i for i in range(last + 1) if i not in by_index]
    if missing:
        raise ValueError(f"missing FLIR APP1 chunks {missing}")
    return b"".join(by_index[i] for i in range(last + 1))


def jpeg_segments(data: bytes) -> List[Tuple[int, bytes, int]]:
    """Return (marker, payload, offset) for each JPEG segment up to SOS."""
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    segments = []
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            raise ValueError(f"lost JPEG marker sync at {i}")
        marker = data[i + 1]
        if marker == 0xDA:
            segments.append((marker, b"", i))
            return segments
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = struct.unpack_from(">H", data, i + 2)[0]
        payload = data[i + 4 : i + 2 + length]
        segments.append((marker, payload, i))
        i += 2 + length
    raise ValueError("JPEG SOS not found")


def _pack_segment(marker: int, payload: bytes) -> bytes:
    return b"\xff" + bytes((marker,)) + struct.pack(">H", len(payload) + 2) + payload


def insert_app1_segments(jpeg: bytes, app1_payloads: Sequence[bytes]) -> bytes:
    """Insert APP1 segments after any existing APP0/Exif APP1, before image data."""
    segments = jpeg_segments(jpeg)
    out = bytearray(b"\xff\xd8")
    inserted = False
    for marker, payload, offset in segments:
        if marker == 0xDA:
            if not inserted:
                for app1 in app1_payloads:
                    out.extend(_pack_segment(0xE1, app1))
            out.extend(jpeg[offset:])
            return bytes(out)
        # Keep the original segment bytes so existing APP0/Exif stay intact.
        length = struct.unpack_from(">H", jpeg, offset + 2)[0]
        raw = jpeg[offset : offset + 2 + length]
        is_prefix = marker == 0xE0 or (marker == 0xE1 and payload.startswith(b"Exif\x00\x00"))
        if not inserted and not is_prefix:
            for app1 in app1_payloads:
                out.extend(_pack_segment(0xE1, app1))
            inserted = True
        out.extend(raw)
    raise ValueError("JPEG SOS not found")


def extract_flir_payload(jpeg: bytes) -> bytes:
    chunks = []
    for marker, payload, _ in jpeg_segments(jpeg):
        if marker == 0xE1 and payload.startswith(b"FLIR\x00"):
            chunks.append(payload)
    return join_app1_chunks(chunks)


def embed_fff_in_jpeg(jpeg: bytes, fff: bytes) -> bytes:
    return insert_app1_segments(jpeg, split_app1_chunks(fff))
