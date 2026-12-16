"""Streaming plain and gzip file reader with strict trailer validation."""

from __future__ import annotations

from collections.abc import Iterator
import zlib

_GZIP_MAGIC = b"\x1f\x8b"


def is_gzip_file(path: str) -> bool:
    """Returns True if ``path`` has a ``.gz`` suffix or starts with gzip magic.

    Args:
        path: File path to inspect.

    Returns:
        True when the file should be gunzipped.

    Raises:
        RuntimeError: If the file cannot be opened.
    """
    if path.endswith((".gz", ".GZ")):
        return True
    try:
        with open(path, "rb") as fh:
            head = fh.read(2)
    except OSError as exc:
        raise RuntimeError(f"cannot open {path}") from exc
    return head == _GZIP_MAGIC


def iter_blocks(path: str, block_bytes: int) -> Iterator[bytes]:
    """Yields decompressed byte blocks of at most ``block_bytes`` bytes.

    Supports both plain files and single/multi-member gzip files, enforcing
    strict gzip CRC and trailer verification at EOF.

    Args:
        path: Path to a plain or gzipped file.
        block_bytes: Maximum block size yielded per step (>= 1).

    Yields:
        Non-empty ``bytes`` chunks.

    Raises:
        RuntimeError: If the file cannot be opened, read, or is truncated gzip.
    """
    use_gz = is_gzip_file(path)
    try:
        with open(path, "rb") as fh:
            if not use_gz:
                while True:
                    block = fh.read(block_bytes)
                    if not block:
                        break
                    yield block
                return

            # Read compressed bytes in reasonably sized raw chunks (at least
            # 64 KiB for good I/O efficiency) while strictly bounding each
            # decompressed output chunk to ``block_bytes``.
            raw_chunk = max(block_bytes, 65536)
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            saw_any = False
            while True:
                raw = fh.read(raw_chunk)
                if not raw:
                    break
                saw_any = True
                pending = raw
                while pending:
                    out = decomp.decompress(pending, block_bytes)
                    if out:
                        yield out
                    if decomp.eof:
                        unused = decomp.unused_data
                        if unused:
                            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            pending = unused
                        else:
                            pending = b""
                    else:
                        pending = decomp.unconsumed_tail
            tail = decomp.flush()
            if tail:
                for off in range(0, len(tail), block_bytes):
                    yield tail[off : off + block_bytes]
            if saw_any and not decomp.eof:
                raise RuntimeError("gzip read failed: truncated file")
    except zlib.error as exc:
        raise RuntimeError(f"gzip read failed: {exc}") from exc
    except OSError as exc:
        raise RuntimeError(f"cannot open {path}: {exc}") from exc
