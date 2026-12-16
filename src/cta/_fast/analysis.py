"""High-performance interval nesting and execution-graph DAG kernels."""

from __future__ import annotations

from concurrent import futures
import os
import time
from typing import Any

import numpy as np

from cta._fast import _analysis


def _usable_cpus() -> int:
    """Returns the number of CPUs available to the current process."""
    return max(1, os.cpu_count() or 1)


def innermost_range_walk(
    parent: np.ndarray,
    ends: np.ndarray,
    range_ids: np.ndarray,
    query_ns: np.ndarray,
    latest: np.ndarray,
    miss_indices: np.ndarray,
    out_range_ids: np.ndarray,
) -> None:
    """Walks enclosing range parents in C without the GIL."""
    _analysis.innermost_range_walk(
        np.ascontiguousarray(parent, dtype=np.int64),
        np.ascontiguousarray(ends, dtype=np.int64),
        np.ascontiguousarray(range_ids, dtype=np.int64),
        np.ascontiguousarray(query_ns, dtype=np.int64),
        np.ascontiguousarray(latest, dtype=np.int64),
        np.ascontiguousarray(miss_indices, dtype=np.int64),
        out_range_ids,
    )


def nesting_parents(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Returns the enclosing range of each sorted range, or -1 for none.

    Args:
        starts: Range start times in ascending order (int64).
        ends: Range end times (int64).

    Returns:
        Array of enclosing range indices (int64), with -1 when unenclosed.
    """
    return _analysis.nesting_parents(
        np.ascontiguousarray(starts, dtype=np.int64),
        np.ascontiguousarray(ends, dtype=np.int64),
    )


def build_dag_edges(
    rank: np.ndarray,
    node_id: np.ndarray,
    is_send: np.ndarray,
    is_recv: np.ndarray,
    src_rank: np.ndarray,
    dst_rank: np.ndarray,
    tag: np.ndarray,
    e_rank: np.ndarray,
    e_src: np.ndarray,
    e_dst: np.ndarray,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Resolves intra-rank dependencies and inter-rank send/recv links.

    Args:
        rank: Rank of each node (uint64).
        node_id: Node id within its rank (uint64).
        is_send: Boolean mask marking send nodes.
        is_recv: Boolean mask marking receive nodes.
        src_rank: Channel source rank per node (int64).
        dst_rank: Channel destination rank per node (int64).
        tag: Channel message tag per node (int64).
        e_rank: Rank of each intra-rank dependency edge (uint64).
        e_src: Source node id of each dependency edge (uint64).
        e_dst: Destination node id of each dependency edge (uint64).
        threads: Worker threads for dependency lookup (0 = all usable CPUs).

    Returns:
        ``(edge_src_u32, edge_dst_u32, timing)`` where ``timing`` reports
        seconds spent indexing, resolving dependencies and linking P2P pairs.
    """
    rank_c = np.ascontiguousarray(rank, dtype=np.uint64)
    node_id_c = np.ascontiguousarray(node_id, dtype=np.uint64)
    is_send_c = np.ascontiguousarray(is_send, dtype=np.uint8)
    is_recv_c = np.ascontiguousarray(is_recv, dtype=np.uint8)
    src_rank_c = np.ascontiguousarray(src_rank, dtype=np.int64)
    dst_rank_c = np.ascontiguousarray(dst_rank, dtype=np.int64)
    tag_c = np.ascontiguousarray(tag, dtype=np.int64)
    e_rank_c = np.ascontiguousarray(e_rank, dtype=np.uint64)
    e_src_c = np.ascontiguousarray(e_src, dtype=np.uint64)
    e_dst_c = np.ascontiguousarray(e_dst, dtype=np.uint64)

    n = len(rank_c)
    if (
        len(node_id_c) != n
        or len(is_send_c) != n
        or len(is_recv_c) != n
        or len(src_rank_c) != n
        or len(dst_rank_c) != n
        or len(tag_c) != n
    ):
        raise ValueError("per-vertex arrays must have the same length")
    m = len(e_rank_c)
    if len(e_src_c) != m or len(e_dst_c) != m:
        raise ValueError("per-edge arrays must have the same length")
    if n >= 0xFFFFFFFF:
        raise ValueError("too many vertices")
    if threads < 0:
        raise ValueError("threads must be >= 0")
    workers = _usable_cpus() if threads == 0 else threads

    t0 = time.perf_counter()
    index = _analysis.VertexIndex(rank_c, node_id_c)
    t1 = time.perf_counter()

    blocks = max(1, min(workers, m // 65536 + 1))
    if blocks == 1:
        dep_parts = [index.lookup_block(0, m, e_rank_c, e_src_c, e_dst_c)]
    else:
        ranges = [
            (m * b // blocks, m * (b + 1) // blocks) for b in range(blocks)
        ]
        with futures.ThreadPoolExecutor(max_workers=blocks) as pool:
            futs = [
                pool.submit(
                    index.lookup_block, begin, end, e_rank_c, e_src_c, e_dst_c
                )
                for begin, end in ranges
            ]
            dep_parts = [fut.result() for fut in futs]
    t2 = time.perf_counter()

    p2p_src, p2p_dst = _analysis.link_point_to_point(
        is_send_c, is_recv_c, src_rank_c, dst_rank_c, tag_c
    )
    src_parts = [part[0] for part in dep_parts if len(part[0])]
    dst_parts = [part[1] for part in dep_parts if len(part[1])]
    if len(p2p_src):
        src_parts.append(p2p_src)
        dst_parts.append(p2p_dst)
    if src_parts:
        out_src = (
            src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        )
        out_dst = (
            dst_parts[0] if len(dst_parts) == 1 else np.concatenate(dst_parts)
        )
    else:
        out_src = np.empty(0, dtype=np.uint32)
        out_dst = np.empty(0, dtype=np.uint32)
    t3 = time.perf_counter()

    timing = {
        "index": t1 - t0,
        "dependencies": t2 - t1,
        "link": t3 - t2,
    }
    return out_src, out_dst, timing


def solve_dag(
    weights: np.ndarray,
    is_comm: np.ndarray,
    is_compute: np.ndarray,
    size_bytes: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
) -> dict[str, Any]:
    """Computes critical path, depth and slack statistics of an execution DAG.

    Args:
        weights: Duration of each vertex in nanoseconds (float64).
        is_comm: Boolean mask marking communication vertices.
        is_compute: Boolean mask marking compute vertices.
        size_bytes: Message/tensor bytes per vertex (int64).
        edge_src: Source vertex id per edge (uint32).
        edge_dst: Destination vertex id per edge (uint32).

    Returns:
        Dictionary with keys ``num_edges``, ``unordered``, ``depth``,
        ``makespan``, ``critical_compute``, ``critical_comm``,
        ``critical_comm_bytes``, ``mean_slack`` and ``zero_slack_ratio``.
    """
    return _analysis.solve_dag(
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(is_comm, dtype=np.uint8),
        np.ascontiguousarray(is_compute, dtype=np.uint8),
        np.ascontiguousarray(size_bytes, dtype=np.int64),
        np.ascontiguousarray(edge_src, dtype=np.uint32),
        np.ascontiguousarray(edge_dst, dtype=np.uint32),
    )


def timeline_overlap(
    compute_starts: np.ndarray,
    compute_ends: np.ndarray,
    comm_starts: np.ndarray,
    comm_ends: np.ndarray,
    *,
    window_start: int | None = None,
    window_end: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Splits a timeline into ``(window, compute, comm, overlap, idle)`` ns."""
    return _analysis.timeline_overlap(
        np.ascontiguousarray(compute_starts, dtype=np.int64),
        np.ascontiguousarray(compute_ends, dtype=np.int64),
        np.ascontiguousarray(comm_starts, dtype=np.int64),
        np.ascontiguousarray(comm_ends, dtype=np.int64),
        window_start is not None,
        0 if window_start is None else int(window_start),
        window_end is not None,
        0 if window_end is None else int(window_end),
    )
