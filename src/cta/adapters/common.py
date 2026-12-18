"""File helpers shared by the trace adapters.

Sniffing the start of a (possibly gzip-compressed) file, writing an adapter's
tables as Parquet, decoding flat UTF-8 string buffers through Arrow, and
reading the rank out of a per-rank file name.
"""

from __future__ import annotations

from collections.abc import Iterable
import gzip
import pathlib
import re
import zlib

import numpy as np
import polars as pl

from cta.adapters import _arrow
from cta.ingest import cache

# A rank needs an explicit ``rank``/``.r`` prefix. A bare ``.<digits>`` is
# often a timestamp (``worker0.<ns>.pt.trace.json``) or a version
# (``llama3.1.nsys-rep``), so it only counts in Chakra's ``<name>.<rank>.et``,
# and only up to 5 digits there, so a date such as ``trace.20250101.et`` does
# not become a world size of 20 million.
_RANK_RE = re.compile(r"(?:rank[_.-]?|\.r)(\d+)(?:\.[^.]+)+$", re.IGNORECASE)
_ET_RANK_RE = re.compile(r"\.(\d{1,5})\.et$", re.IGNORECASE)
# Ranks are stored as Int32.
_MAX_RANK = 2**31 - 1
_DIGITS_RE = re.compile(r"(\d+)")


def peek_text(path: pathlib.Path, max_bytes: int = 8192) -> str:
    """Returns the first decompressed text bytes of a file, or '' on error."""
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rb") as gz:
                return gz.read(max_bytes).decode("utf-8", errors="ignore")
        with path.open("rb") as fh:
            return fh.read(max_bytes).decode("utf-8", errors="ignore")
    except (OSError, EOFError, zlib.error):
        return ""


def write_tables(
    out_dir: pathlib.Path, tables: dict[str, pl.DataFrame]
) -> dict[str, pathlib.Path]:
    """Writes tables as LZ4 Parquet files and caches them in session RAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table_paths: dict[str, pathlib.Path] = {}
    for table_name, table in tables.items():
        table_path = out_dir / f"{table_name}.parquet"
        table.write_parquet(table_path, compression="lz4")
        cache.put_table(table_path, table)
        table_paths[table_name] = table_path
    return table_paths


def infer_rank(path: pathlib.Path, fallback: int) -> int:
    """Returns the rank encoded in a per-rank trace file name.

    Recognises names such as ``..._rank3.sqlite``, ``trace.rank3.et``,
    ``trace.r3.json`` and Chakra's ``trace.3.et``. Other dot-separated digits,
    such as the timestamp in PyTorch Profiler's
    ``<worker>.<timestamp_ns>.pt.trace.json`` or the version in
    ``llama3.1.nsys-rep``, are not ranks.

    Args:
        path: The trace file.
        fallback: Rank to return when the name encodes none, or encodes one
            too large for the Int32 rank columns.

    Returns:
        The encoded rank, else ``fallback``.
    """
    match = _RANK_RE.search(path.name) or _ET_RANK_RE.search(path.name)
    if match is None:
        return fallback
    rank = int(match.group(1))
    return rank if rank <= _MAX_RANK else fallback


def sort_paths(paths: Iterable[pathlib.Path]) -> list[pathlib.Path]:
    """Sorts paths with the numbers in them compared by value.

    A file whose name encodes no rank gets its position in this order, so
    ``ddp.10.sqlite`` must come after ``ddp.9.sqlite``, not after
    ``ddp.1.sqlite``.

    Args:
        paths: The paths to sort.

    Returns:
        The paths in order; equal numbers fall back to the plain path string.
    """

    def key(path: pathlib.Path) -> tuple[list[str | int], str]:
        text = str(path)
        # re.split with a group alternates text and digit runs, starting with
        # text, so equal positions always hold the same type.
        parts: list[str | int] = [
            int(part) if index % 2 else part
            for index, part in enumerate(_DIGITS_RE.split(text))
        ]
        return parts, text

    return sorted(paths, key=key)


def fallback_positions(
    paths: Iterable[pathlib.Path],
) -> dict[pathlib.Path, int]:
    """Returns each path's position in ``sort_paths`` order.

    Readers pass it to ``infer_rank`` as the rank of a file whose name
    encodes none, and still read the files in plain sorted order, so their
    tables keep the same row order.

    Args:
        paths: The files of one artifact.

    Returns:
        Each path mapped to its position.
    """
    return {path: index for index, path in enumerate(sort_paths(paths))}


def strings_from_ends(ends: np.ndarray, byte_buf: np.ndarray) -> pl.Series:
    """Decodes flat UTF-8 string bytes with end offsets into a Polars Series."""
    if len(ends) == 0:
        return pl.Series([], dtype=pl.String)
    return pl.Series(
        pl.from_arrow(_arrow.large_string_from_ends(ends, byte_buf))
    )
