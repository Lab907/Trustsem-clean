from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Iterable, Tuple

from .encoder import PreparedPayload


MAGIC = b"TSP1"
VERSION = 1
DEFAULT_CHUNK_BYTES = 1200
MAX_CHUNK_BYTES = 1400
FLAG_FIRST = 0x01
FLAG_LAST = 0x02

# Network byte order. No transmitter identity is carried in this header.
# magic, version, flags, header_bytes, chunk_index, chunk_count, chunk_bytes,
# reserved, total_payload_bytes, whole_crc32, chunk_crc32, image_tag, sha256
HEADER = struct.Struct("!4sBBHHHHHIII16s32s")


@dataclass(frozen=True)
class DatagramHeader:
    flags: int
    chunk_index: int
    chunk_count: int
    chunk_bytes: int
    total_payload_bytes: int
    whole_crc32: int
    chunk_crc32: int
    image_tag: bytes
    payload_sha256: bytes


def build_datagrams(
    prepared: PreparedPayload,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> Tuple[bytes, ...]:
    """Split one immutable 65,536-byte payload into Wi-Fi application PDUs."""
    if not 1 <= chunk_bytes <= MAX_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be in [1,{MAX_CHUNK_BYTES}]")
    payload = prepared.payload_bytes
    if len(payload) != 65536:
        raise ValueError(f"expected 65,536 payload bytes, got {len(payload)}")
    payload_sha = bytes.fromhex(prepared.payload_sha256)
    if hashlib.sha256(payload).digest() != payload_sha:
        raise ValueError("PreparedPayload SHA256 does not match its bytes")
    image_tag = hashlib.sha256(prepared.image_uid.encode("utf-8")).digest()[:16]
    whole_crc = zlib.crc32(payload) & 0xFFFFFFFF
    chunk_count = math.ceil(len(payload) / chunk_bytes)
    output = []
    for index in range(chunk_count):
        chunk = payload[index * chunk_bytes : (index + 1) * chunk_bytes]
        flags = 0
        if index == 0:
            flags |= FLAG_FIRST
        if index == chunk_count - 1:
            flags |= FLAG_LAST
        header = HEADER.pack(
            MAGIC,
            VERSION,
            flags,
            HEADER.size,
            index,
            chunk_count,
            len(chunk),
            0,
            len(payload),
            whole_crc,
            zlib.crc32(chunk) & 0xFFFFFFFF,
            image_tag,
            payload_sha,
        )
        output.append(header + chunk)
    return tuple(output)


def parse_datagram(datagram: bytes) -> tuple[DatagramHeader, bytes]:
    if len(datagram) < HEADER.size:
        raise ValueError("datagram is shorter than the TrustSem header")
    values = HEADER.unpack_from(datagram)
    (
        magic,
        version,
        flags,
        header_bytes,
        chunk_index,
        chunk_count,
        chunk_bytes,
        reserved,
        total_payload_bytes,
        whole_crc32,
        chunk_crc32,
        image_tag,
        payload_sha256,
    ) = values
    if magic != MAGIC or version != VERSION or header_bytes != HEADER.size:
        raise ValueError("unknown TrustSem PDU format")
    if reserved != 0:
        raise ValueError("reserved field must be zero")
    chunk = datagram[HEADER.size:]
    if len(chunk) != chunk_bytes:
        raise ValueError("chunk length does not match header")
    if zlib.crc32(chunk) & 0xFFFFFFFF != chunk_crc32:
        raise ValueError("chunk CRC32 mismatch")
    return (
        DatagramHeader(
            flags=flags,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            chunk_bytes=chunk_bytes,
            total_payload_bytes=total_payload_bytes,
            whole_crc32=whole_crc32,
            chunk_crc32=chunk_crc32,
            image_tag=image_tag,
            payload_sha256=payload_sha256,
        ),
        chunk,
    )


def reassemble_datagrams(datagrams: Iterable[bytes]) -> bytes:
    """Reference integrity check for receiver-side implementation and tests."""
    parsed = [parse_datagram(value) for value in datagrams]
    if not parsed:
        raise ValueError("no datagrams supplied")
    first = parsed[0][0]
    common = (
        first.chunk_count,
        first.total_payload_bytes,
        first.whole_crc32,
        first.image_tag,
        first.payload_sha256,
    )
    by_index = {}
    for header, chunk in parsed:
        candidate = (
            header.chunk_count,
            header.total_payload_bytes,
            header.whole_crc32,
            header.image_tag,
            header.payload_sha256,
        )
        if candidate != common:
            raise ValueError("datagrams do not belong to one payload")
        if header.chunk_index in by_index:
            raise ValueError(f"duplicate chunk {header.chunk_index}")
        by_index[header.chunk_index] = chunk
    expected_indices = set(range(first.chunk_count))
    if set(by_index) != expected_indices:
        raise ValueError("one or more chunks are missing")
    payload = b"".join(by_index[index] for index in range(first.chunk_count))
    if len(payload) != first.total_payload_bytes:
        raise ValueError("reassembled payload length mismatch")
    if zlib.crc32(payload) & 0xFFFFFFFF != first.whole_crc32:
        raise ValueError("whole-payload CRC32 mismatch")
    if hashlib.sha256(payload).digest() != first.payload_sha256:
        raise ValueError("whole-payload SHA256 mismatch")
    return payload
