"""High-performance Chakra .et reader using mmap + Cython nogil decoder."""

from __future__ import annotations

from concurrent import futures
import mmap
import os
from typing import Any

import numpy as np

from cta._fast import _chakra


def _read_one_file(path: str, rank: int) -> dict[str, Any]:
    """Memory-maps and decodes a single Chakra .et file without holding GIL."""
    try:
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size == 0:
                return _chakra.parse_file(b"", rank, path)
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                view = memoryview(mapped)
                try:
                    return _chakra.parse_file(view, rank, path)
                finally:
                    view.release()
    except OSError as exc:
        raise RuntimeError(f"cannot open {path}") from exc


def _intern_merge(
    global_map: dict[str, int],
    global_items: list[str],
    local_items: list[str],
    local_codes: np.ndarray,
) -> np.ndarray:
    """Remaps a file's local dictionary codes into the merged dictionary."""
    if not len(local_codes):
        return np.empty(0, dtype=np.int32)
    remap = np.empty(len(local_items), dtype=np.int32)
    for i, text in enumerate(local_items):
        code = global_map.get(text)
        if code is None:
            code = len(global_items)
            global_map[text] = code
            global_items.append(text)
        remap[i] = code
    return remap[local_codes]


def read_chakra(
    paths: list[str],
    ranks: list[int],
    threads: int = 0,
) -> dict[str, Any]:
    """Reads Chakra .et protobuf files in parallel and merges in file order.

    Args:
        paths: Paths to the ``.et`` files, one per rank.
        ranks: Rank id for each corresponding file.
        threads: Worker threads (0 = all usable CPUs).

    Returns:
        Dictionary of merged dictionary-coded node and edge NumPy columns.

    Raises:
        ValueError: If ``paths`` and ``ranks`` differ in length, ``threads`` is
            negative, or any file is truncated or corrupt.
        RuntimeError: If a file cannot be opened.
    """
    if len(paths) != len(ranks):
        raise ValueError("paths and ranks must have the same length")
    if threads < 0:
        raise ValueError("threads must be >= 0")

    if not paths:
        return {
            "names": [],
            "comm_types": [],
            "pg_names": [],
            "rank": np.empty(0, dtype=np.uint32),
            "node_id": np.empty(0, dtype=np.uint64),
            "name": np.empty(0, dtype=np.int32),
            "op_class": np.empty(0, dtype=np.uint8),
            "comm_type": np.empty(0, dtype=np.int32),
            "pg_name": np.empty(0, dtype=np.int32),
            "duration_ns": np.empty(0, dtype=np.uint64),
            "size_bytes": np.empty(0, dtype=np.uint64),
            "num_ops": np.empty(0, dtype=np.uint64),
            "src_rank": np.empty(0, dtype=np.int32),
            "dst_rank": np.empty(0, dtype=np.int32),
            "message_tag": np.empty(0, dtype=np.uint32),
            "edge_rank": np.empty(0, dtype=np.uint32),
            "edge_src": np.empty(0, dtype=np.uint64),
            "edge_dst": np.empty(0, dtype=np.uint64),
            "edge_kind": np.empty(0, dtype=np.uint8),
        }

    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads
    workers = max(1, min(workers, len(paths)))
    if workers == 1:
        parts = [
            _read_one_file(path, rank)
            for path, rank in zip(paths, ranks, strict=True)
        ]
    else:
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_read_one_file, path, rank)
                for path, rank in zip(paths, ranks, strict=True)
            ]
            parts = [fut.result() for fut in futs]

    names_map: dict[str, int] = {}
    names: list[str] = []
    comm_map: dict[str, int] = {}
    comm_types: list[str] = []
    pg_map: dict[str, int] = {}
    pg_names: list[str] = []

    rank_parts: list[np.ndarray] = []
    node_id_parts: list[np.ndarray] = []
    name_parts: list[np.ndarray] = []
    op_class_parts: list[np.ndarray] = []
    comm_type_parts: list[np.ndarray] = []
    pg_name_parts: list[np.ndarray] = []
    dur_parts: list[np.ndarray] = []
    size_parts: list[np.ndarray] = []
    num_ops_parts: list[np.ndarray] = []
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    tag_parts: list[np.ndarray] = []

    edge_rank_parts: list[np.ndarray] = []
    edge_src_parts: list[np.ndarray] = []
    edge_dst_parts: list[np.ndarray] = []
    edge_kind_parts: list[np.ndarray] = []

    for part in parts:
        # Register local strings in file order even if the file has rows,
        # matching the exact first-seen dictionary ordering of the C++ merger.
        file_rank = np.uint32(part["rank"])
        n_nodes = len(part["node_id"])
        if n_nodes:
            rank_parts.append(np.full(n_nodes, file_rank, dtype=np.uint32))
            node_id_parts.append(part["node_id"])
            name_parts.append(
                _intern_merge(names_map, names, part["names"], part["name"])
            )
            op_class_parts.append(part["op_class"])
            comm_type_parts.append(
                _intern_merge(
                    comm_map, comm_types, part["comm_types"], part["comm_type"]
                )
            )
            pg_name_parts.append(
                _intern_merge(
                    pg_map, pg_names, part["pg_names"], part["pg_name"]
                )
            )
            dur_parts.append(part["duration_ns"])
            size_parts.append(part["size_bytes"])
            num_ops_parts.append(part["num_ops"])
            src_parts.append(part["src_rank"])
            dst_parts.append(part["dst_rank"])
            tag_parts.append(part["message_tag"])
        n_edges = len(part["edge_src"])
        if n_edges:
            edge_rank_parts.append(np.full(n_edges, file_rank, dtype=np.uint32))
            edge_src_parts.append(part["edge_src"])
            edge_dst_parts.append(part["edge_dst"])
            edge_kind_parts.append(part["edge_kind"])

    def _cat(arrs: list[np.ndarray], dtype: Any) -> np.ndarray:
        if not arrs:
            return np.empty(0, dtype=dtype)
        return arrs[0] if len(arrs) == 1 else np.concatenate(arrs)

    return {
        "names": names,
        "comm_types": comm_types,
        "pg_names": pg_names,
        "rank": _cat(rank_parts, np.uint32),
        "node_id": _cat(node_id_parts, np.uint64),
        "name": _cat(name_parts, np.int32),
        "op_class": _cat(op_class_parts, np.uint8),
        "comm_type": _cat(comm_type_parts, np.int32),
        "pg_name": _cat(pg_name_parts, np.int32),
        "duration_ns": _cat(dur_parts, np.uint64),
        "size_bytes": _cat(size_parts, np.uint64),
        "num_ops": _cat(num_ops_parts, np.uint64),
        "src_rank": _cat(src_parts, np.int32),
        "dst_rank": _cat(dst_parts, np.int32),
        "message_tag": _cat(tag_parts, np.uint32),
        "edge_rank": _cat(edge_rank_parts, np.uint32),
        "edge_src": _cat(edge_src_parts, np.uint64),
        "edge_dst": _cat(edge_dst_parts, np.uint64),
        "edge_kind": _cat(edge_kind_parts, np.uint8),
    }
