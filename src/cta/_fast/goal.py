"""High-performance GOAL text schedule reader using mmap + Cython nogil."""

from __future__ import annotations

from concurrent import futures
import mmap
import os
import stat
import time
from typing import Any

import numpy as np

from cta._fast import _goal

_ARRAY_COLUMNS: tuple[tuple[str, Any], ...] = (
    ("rank", np.uint32),
    ("node_id", np.uint64),
    ("name_end", np.uint64),
    ("name_bytes", np.uint8),
    ("op_class", np.uint8),
    ("duration_ns", np.uint64),
    ("size_bytes", np.uint64),
    ("src_rank", np.int32),
    ("dst_rank", np.int32),
    ("message_tag", np.uint32),
    ("cpu", np.uint16),
    ("nic", np.uint16),
    ("edge_rank", np.uint32),
    ("edge_src", np.uint64),
    ("edge_dst", np.uint64),
    ("edge_kind", np.uint8),
)


def _empty_result(scan_s: float = 0.0, finish_s: float = 0.0) -> dict[str, Any]:
    """Returns an empty GOAL columns dictionary with exact NumPy dtypes."""
    out: dict[str, Any] = {
        name: np.empty(0, dtype=dtype) for name, dtype in _ARRAY_COLUMNS
    }
    out["timing"] = {"scan": scan_s, "finish": finish_s}
    return out


def _merge_pieces(
    pieces: list[dict[str, np.ndarray]],
    scan_s: float,
    finish_s: float,
) -> dict[str, Any]:
    """Concatenates per-piece arrays in file order, rebasing ``name_end``."""
    if not pieces:
        return _empty_result(scan_s, finish_s)
    if len(pieces) == 1:
        out: dict[str, Any] = dict(pieces[0])
        out["timing"] = {"scan": scan_s, "finish": finish_s}
        return out

    rebased_ends: list[np.ndarray] = []
    byte_base = np.uint64(0)
    for piece in pieces:
        ends = piece["name_end"]
        if len(ends):
            rebased_ends.append(ends + byte_base)
        byte_base = np.uint64(int(byte_base) + len(piece["name_bytes"]))

    merged: dict[str, Any] = {}
    for name, dtype in _ARRAY_COLUMNS:
        if name == "name_end":
            merged[name] = (
                np.concatenate(rebased_ends)
                if rebased_ends
                else np.empty(0, dtype=dtype)
            )
        else:
            parts = [piece[name] for piece in pieces if len(piece[name])]
            merged[name] = (
                np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
            )
    merged["timing"] = {"scan": scan_s, "finish": finish_s}
    return merged


def _read_buffer(
    buf: memoryview, workers: int, chunk_bytes: int
) -> dict[str, Any]:
    """Scans rank splits and parses GOAL pieces across worker threads."""
    t0 = time.perf_counter()
    splits = _goal.find_rank_splits(buf, chunk_bytes)
    t_scan = time.perf_counter()
    if len(splits) <= 1 or workers <= 1:
        pieces = [_goal.parse_piece(buf, begin, end) for begin, end in splits]
    else:
        max_w = min(workers, len(splits))
        with futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [
                pool.submit(_goal.parse_piece, buf, begin, end)
                for begin, end in splits
            ]
            pieces = [fut.result() for fut in futs]
    t_done = time.perf_counter()
    return _merge_pieces(pieces, t_scan - t0, t_done - t_scan)


def read_goal(
    path: str,
    threads: int = 0,
    chunk_bytes: int = 32 << 20,
) -> dict[str, Any]:
    """Reads a GOAL text schedule (.goal) into node and edge NumPy columns.

    Args:
        path: Path to the ``.goal`` file (or FIFO/pipe).
        threads: Worker threads (0 = all usable CPUs).
        chunk_bytes: Target byte size between rank-header split points.

    Returns:
        Dictionary of NumPy arrays and ``timing``.

    Raises:
        ValueError: On invalid arguments, invalid UTF-8, or overflowing numbers.
        RuntimeError: If the file cannot be opened or read.
    """
    if threads < 0:
        raise ValueError("threads must be >= 0")
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be at least 1")
    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads

    try:
        with open(path, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raw = fh.read()
                if not raw:
                    return _empty_result()
                return _read_buffer(memoryview(raw), workers, chunk_bytes)
            if st.st_size == 0:
                return _empty_result()
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                view = memoryview(mapped)
                try:
                    return _read_buffer(view, workers, chunk_bytes)
                finally:
                    view.release()
    except OSError as exc:
        raise RuntimeError(f"cannot open {path}") from exc
