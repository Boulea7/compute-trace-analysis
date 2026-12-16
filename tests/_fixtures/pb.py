"""Wire-format protobuf encoding, deterministic RNG and gzip output helpers."""

from __future__ import annotations

import gzip
import pathlib
import struct

_MASK64 = (1 << 64) - 1


def encode_varint(value: int) -> bytes:
    """Encodes a signed or unsigned 64-bit integer as a protobuf varint."""
    raw = value & _MASK64
    out = bytearray()
    while raw > 0x7F:
        out.append((raw & 0x7F) | 0x80)
        raw >>= 7
    out.append(raw)
    return bytes(out)


def encode_zigzag32(value: int) -> int:
    """Zigzag-encodes a signed 32-bit integer."""
    return ((value << 1) ^ (value >> 31)) & 0xFFFFFFFF


def encode_zigzag64(value: int) -> int:
    """Zigzag-encodes a signed 64-bit integer."""
    return ((value << 1) ^ (value >> 63)) & _MASK64


def tag(field_number: int, wire_type: int) -> bytes:
    """Encodes a protobuf field tag."""
    return encode_varint((field_number << 3) | wire_type)


def field_varint(
    field_number: int, value: int, *, omit_zero: bool = True
) -> bytes:
    """Encodes a varint field (wire type 0)."""
    if omit_zero and value == 0:
        return b""
    return tag(field_number, 0) + encode_varint(value)


def field_fixed64(
    field_number: int, fmt: str, value: int | float, *, omit_zero: bool = True
) -> bytes:
    """Encodes a 64-bit fixed/double field (wire type 1)."""
    if omit_zero and value == 0:
        return b""
    return tag(field_number, 1) + struct.pack(fmt, value)


def field_fixed32(
    field_number: int, fmt: str, value: int | float, *, omit_zero: bool = True
) -> bytes:
    """Encodes a 32-bit fixed/float field (wire type 5)."""
    if omit_zero and value == 0:
        return b""
    return tag(field_number, 5) + struct.pack(fmt, value)


def field_bytes(
    field_number: int, payload: bytes, *, omit_empty: bool = True
) -> bytes:
    """Encodes a length-delimited bytes/message field (wire type 2)."""
    if omit_empty and not payload:
        return b""
    return tag(field_number, 2) + encode_varint(len(payload)) + payload


def field_str(
    field_number: int, text: str, *, omit_empty: bool = True
) -> bytes:
    """Encodes a length-delimited UTF-8 string field (wire type 2)."""
    return field_bytes(
        field_number, text.encode("utf-8"), omit_empty=omit_empty
    )


def delimited(payload: bytes) -> bytes:
    """Prefixes a serialized message with its varint byte length."""
    return encode_varint(len(payload)) + payload


def write_bytes_maybe_gz(path: pathlib.Path, data: bytes) -> pathlib.Path:
    """Writes ``data`` to ``path``, gzip-compressing if suffix is ``.gz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "wb") as gz:
            gz.write(data)
    else:
        path.write_bytes(data)
    return path


def _mix64(x: int) -> int:
    """Splitmix64 finalizer matching ``native/src/util/util.hpp``."""
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _rotl64(x: int, k: int) -> int:
    """64-bit left rotation."""
    return ((x << k) | (x >> (64 - k))) & _MASK64


class Rng:
    """Deterministic xoshiro256** RNG seeded via splitmix64."""

    __slots__ = ("_s",)

    def __init__(self, seed: int) -> None:
        """Initialises the 256-bit state from ``seed``."""
        s = seed & _MASK64
        state: list[int] = []
        for _ in range(4):
            s = (s + 0x9E3779B97F4A7C15) & _MASK64
            state.append(_mix64(s))
        self._s = state

    def next_u64(self) -> int:
        """Returns the next unsigned 64-bit integer."""
        s = self._s
        result = (_rotl64((s[1] * 5) & _MASK64, 7) * 9) & _MASK64
        t = (s[1] << 17) & _MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl64(s[3], 45)
        return result

    def range(self, lo: int, hi: int) -> int:
        """Returns a uniform integer in ``[lo, hi]``."""
        return lo + (self.next_u64() % (hi - lo + 1))

    def unit(self) -> float:
        """Returns a uniform float in ``[0.0, 1.0)``."""
        return float(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)
