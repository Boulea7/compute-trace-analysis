"""Critical-path and slack analysis of multi-rank execution graphs."""

from __future__ import annotations

from concurrent import futures
import dataclasses
import os
import time
import warnings

import numpy as np
import polars as pl

from cta.analysis import _dag

# Nominal 400GbE (50 GB/s) LogGP parameters, used ONLY when comm ops have no
# recorded duration_ns (e.g. GOAL).
_NOMINAL_LATENCY_NS = 500.0
_NOMINAL_OVERHEAD_NS = 150.0
_NOMINAL_INV_BW_NS_PER_BYTE = 0.02  # 50 GB/s


@dataclasses.dataclass(slots=True, frozen=True)
class DagStats:
    """Size, critical path and slack statistics of an execution graph.

    Attributes:
        num_nodes: Number of nodes (ops) across all ranks.
        num_edges: Number of distinct edges: intra-rank dependencies plus
            matched inter-rank send -> recv links.
        dag_depth: Number of nodes on the path with the most nodes,
            whatever their durations.
        critical_path_ns: Length of the critical path (the makespan).
        cp_compute_ns: Compute time on the critical path.
        cp_exposed_comm_ns: Communication time on the critical path.
        cp_comm_bytes: Bytes moved by the communication ops on the critical
            path. A send -> recv transfer counts once, whether one or both
            of its ends are on the path.
        mean_slack_ns: Mean slack over all nodes.
        zero_slack_ratio: Fraction of nodes with (near-)zero slack.
    """

    num_nodes: int
    num_edges: int
    dag_depth: int
    critical_path_ns: float
    cp_compute_ns: float
    cp_exposed_comm_ns: float
    cp_comm_bytes: int
    mean_slack_ns: float
    zero_slack_ratio: float


@dataclasses.dataclass(slots=True, frozen=True)
class DagGraph:
    """An execution graph in columnar array form.

    Vertex ``i`` is row ``i`` of the node table it was built from.

    Attributes:
        num_nodes: Number of vertices.
        weights_ns: Time of each vertex: the recorded duration, or a nominal
            400GbE cost for a communication op without one.
        is_comm: Whether each vertex is a communication op.
        is_compute: Whether each vertex is a compute op.
        size_bytes: Bytes moved by each vertex.
        matched_send: For a receive linked to a send, the send's vertex;
            -1 for every other vertex.
        edge_src: Source vertex of each edge (an edge can repeat).
        edge_dst: Destination vertex of each edge.
    """

    num_nodes: int
    weights_ns: np.ndarray
    is_comm: np.ndarray
    is_compute: np.ndarray
    size_bytes: np.ndarray
    matched_send: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray


def prepare_dag(nodes: pl.DataFrame, edges: pl.DataFrame) -> DagGraph:
    """Turns the node and edge tables into columnar graph arrays.

    The graph spans all ranks: intra-rank dependency edges plus inter-rank
    links that pair the k-th send with the k-th receive of each
    (src_rank, dst_rank, message_tag) channel. Comm ops without a recorded
    duration are weighted with a nominal 400GbE LogGP cost; a send/recv pair
    splits that cost between its two ends. A null, negative or non-finite
    duration gives a ``RuntimeWarning``.

    Args:
        nodes: One row per op; see ``solve_distributed_dag``.
        edges: One row per intra-rank dependency; see
            ``solve_distributed_dag``.

    Returns:
        The graph; empty for a table without nodes.
    """
    graph, bad_durations = _prepare_dag(nodes, edges)
    _warn_bad_durations(bad_durations, graph.num_nodes)
    return graph


def _prepare_dag(
    nodes: pl.DataFrame, edges: pl.DataFrame
) -> tuple[DagGraph, int]:
    """Returns ``prepare_dag``'s graph and the count of bad durations."""
    num_nodes = nodes.height
    if num_nodes == 0:
        empty = np.empty(0)
        empty_graph = DagGraph(
            0,
            empty.astype(np.float64),
            empty.astype(np.bool_),
            empty.astype(np.bool_),
            empty.astype(np.int64),
            empty.astype(np.int64),
            empty.astype(np.uint32),
            empty.astype(np.uint32),
        )
        return empty_graph, 0
    # Contiguous global vertex ids 0..N-1 across all ranks.
    indexed = nodes.with_row_index("vid")
    edge_src, edge_dst, matched_send = _global_edges(indexed, edges)

    op_class = indexed["op_class"]
    is_comm = op_class.str.starts_with("comm_").fill_null(False).to_numpy()
    is_compute = (op_class == "compute").fill_null(False).to_numpy()
    is_p2p = (
        op_class.is_in(["comm_send", "comm_recv"]).fill_null(False).to_numpy()
    )
    duration_ns = indexed["duration_ns"].cast(pl.Float64).to_numpy()
    size_bytes = (
        indexed["size_bytes"]
        .fill_null(0)
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    graph = DagGraph(
        num_nodes=num_nodes,
        weights_ns=_node_weights_ns(duration_ns, is_comm, is_p2p, size_bytes),
        is_comm=np.ascontiguousarray(is_comm),
        is_compute=np.ascontiguousarray(is_compute),
        size_bytes=np.ascontiguousarray(size_bytes),
        matched_send=matched_send,
        edge_src=np.ascontiguousarray(edge_src, dtype=np.uint32),
        edge_dst=np.ascontiguousarray(edge_dst, dtype=np.uint32),
    )
    return graph, int(np.count_nonzero(_is_bad_duration(duration_ns)))


def _warn_bad_durations(count: int, num_nodes: int) -> None:
    """Warns, at the caller of the public function, about bad durations."""
    if count:
        warnings.warn(
            f"{count} of {num_nodes} nodes have a null, negative or "
            "non-finite duration_ns; critical-path results are approximate.",
            RuntimeWarning,
            stacklevel=3,
        )


def solve_distributed_dag(nodes: pl.DataFrame, edges: pl.DataFrame) -> DagStats:
    """Computes the critical path and slack of a multi-rank execution graph.

    The graph spans all ranks: intra-rank dependency edges plus inter-rank
    links that pair the k-th send with the k-th receive of each
    (src_rank, dst_rank, message_tag) channel. A Kahn topological
    longest-path pass, O(V + E), finds the critical path and a backward
    pass the slack of every node. Where predecessors tie on finish time and
    depth, the lowest vertex id is the critical-path parent, so the path
    does not depend on the order of the rows. Comm ops without a recorded
    duration are weighted with a nominal 400GbE LogGP cost; a send/recv
    pair splits that cost between its two ends. The bytes of a transfer
    whose send and receive are both on the critical path count once.

    If the graph has a cycle, a ``RuntimeWarning`` is issued and the
    results are approximate: the nodes on or behind the cycle are ordered
    by a depth-first search in row order, and each edge that points back to
    an earlier node in that order is left out.

    A null, negative or non-finite duration also gives a
    ``RuntimeWarning``; such a node weighs nothing, or the nominal cost if
    it is a comm op. Edge rows with a null rank or node id are left out, as
    are links for a send or receive whose channel has a null field.

    Args:
        nodes: One row per op, with columns ``rank``, ``node_id``,
            ``op_class`` (``"compute"``, ``"comm_send"``, ``"comm_recv"`` or
            another ``"comm_*"`` class), ``duration_ns``, ``size_bytes``,
            ``src_rank``, ``dst_rank`` and ``message_tag``.
        edges: One row per intra-rank dependency, with columns ``rank``,
            ``src_id`` and ``dst_id`` (node ids within that rank).

    Returns:
        The graph statistics; all zero for a graph without nodes.

    Raises:
        ValueError: If a node has a null ``rank`` or ``node_id``.
    """
    graph, bad_durations = _prepare_dag(nodes, edges)
    _warn_bad_durations(bad_durations, graph.num_nodes)
    num_nodes = graph.num_nodes
    if num_nodes == 0:
        return DagStats(0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)

    solved = _dag.solve_dag(
        np.ascontiguousarray(graph.weights_ns, dtype=np.float64),
        np.ascontiguousarray(graph.is_comm, dtype=np.uint8),
        np.ascontiguousarray(graph.is_compute, dtype=np.uint8),
        np.ascontiguousarray(graph.size_bytes, dtype=np.int64),
        np.ascontiguousarray(graph.matched_send, dtype=np.int64),
        np.ascontiguousarray(graph.edge_src, dtype=np.uint32),
        np.ascontiguousarray(graph.edge_dst, dtype=np.uint32),
    )
    if solved["unordered"]:
        warnings.warn(
            f"Execution graph has a cycle ({solved['unordered']} of "
            f"{num_nodes} nodes unordered); "
            "critical-path results are approximate.",
            RuntimeWarning,
            stacklevel=2,
        )
    return DagStats(
        num_nodes=num_nodes,
        num_edges=solved["num_edges"],
        dag_depth=solved["depth"],
        critical_path_ns=solved["makespan"],
        cp_compute_ns=solved["critical_compute"],
        cp_exposed_comm_ns=solved["critical_comm"],
        cp_comm_bytes=solved["critical_comm_bytes"],
        mean_slack_ns=solved["mean_slack"],
        zero_slack_ratio=solved["zero_slack_ratio"],
    )


def _key(column: pl.Series) -> np.ndarray:
    """Returns an integer column as 64-bit keys that are equal when values are.

    Unsigned columns keep their value; signed ones are read as the bit pattern
    of their 64-bit value, so the same number in a signed and an unsigned
    column gives the same key.

    Raises:
        ValueError: If the column has a null.
    """
    if column.null_count():
        raise ValueError(f"column {column.name!r} has null values")
    if column.dtype.is_unsigned_integer():
        return column.cast(pl.UInt64).to_numpy()
    return column.cast(pl.Int64).to_numpy().view(np.uint64)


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
    dep_src, dep_dst, p2p_src, p2p_dst, timing = _resolve_edges(
        rank,
        node_id,
        is_send,
        is_recv,
        src_rank,
        dst_rank,
        tag,
        e_rank,
        e_src,
        e_dst,
        threads,
    )
    return (
        _concatenate([dep_src, p2p_src]),
        _concatenate([dep_dst, p2p_dst]),
        timing,
    )


def _resolve_edges(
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
    threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Returns ``build_dag_edges``'s dependency and P2P edges apart.

    Returns:
        ``(dep_src, dep_dst, p2p_src, p2p_dst, timing)``: the resolved
        intra-rank dependency edges, each send linked to its receive, and
        the timing that ``build_dag_edges`` reports.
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
    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads

    t0 = time.perf_counter()
    index = _dag.VertexIndex(rank_c, node_id_c)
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

    p2p_src, p2p_dst = _dag.link_point_to_point(
        is_send_c, is_recv_c, src_rank_c, dst_rank_c, tag_c
    )
    t3 = time.perf_counter()

    timing = {
        "index": t1 - t0,
        "dependencies": t2 - t1,
        "link": t3 - t2,
    }
    return (
        _concatenate([part[0] for part in dep_parts]),
        _concatenate([part[1] for part in dep_parts]),
        p2p_src,
        p2p_dst,
        timing,
    )


def _concatenate(parts: list[np.ndarray]) -> np.ndarray:
    """Returns the non-empty parts joined, or an empty uint32 array."""
    parts = [part for part in parts if len(part)]
    if not parts:
        return np.empty(0, dtype=np.uint32)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _global_edges(
    indexed: pl.DataFrame, edges: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the edges between vertices and the send matched to each recv.

    A vertex is a row of ``indexed``. Each intra-rank dependency becomes an
    edge between the rows that hold its two node ids, and the k-th send of
    each point-to-point channel (src_rank, dst_rank, message_tag) is linked to
    its k-th receive.

    Args:
        indexed: The nodes.
        edges: Intra-rank dependency edges in per-rank node ids.

    Returns:
        Two equally long arrays, edge sources and edge destinations (an
        edge can appear more than once), and per vertex the vertex of the
        send linked to it, or -1 if it is not a linked receive.

    Raises:
        ValueError: If a node has a null ``rank`` or ``node_id``.
    """
    channel = ["src_rank", "dst_rank", "message_tag"]
    linkable = pl.all_horizontal(pl.col(channel).is_not_null())
    links = indexed.select(
        pl.col(channel).cast(pl.Int64).fill_null(0),
        is_send=(pl.col("op_class") == "comm_send").fill_null(False) & linkable,
        is_recv=(pl.col("op_class") == "comm_recv").fill_null(False) & linkable,
    )
    edges = edges.drop_nulls(["rank", "src_id", "dst_id"])
    dep_src, dep_dst, p2p_src, p2p_dst, _ = _resolve_edges(
        _key(indexed["rank"]),
        _key(indexed["node_id"]),
        links["is_send"].to_numpy(),
        links["is_recv"].to_numpy(),
        links["src_rank"].to_numpy(),
        links["dst_rank"].to_numpy(),
        links["message_tag"].to_numpy(),
        _key(edges["rank"]),
        _key(edges["src_id"]),
        _key(edges["dst_id"]),
        0,
    )
    matched_send = np.full(indexed.height, -1, dtype=np.int64)
    matched_send[p2p_dst] = p2p_src
    return (
        _concatenate([dep_src, p2p_src]),
        _concatenate([dep_dst, p2p_dst]),
        matched_send,
    )


def _nominal_comm_cost_ns(size_bytes: np.ndarray) -> np.ndarray:
    """Returns the nominal LogGP cost of moving ``size_bytes`` over the wire."""
    return (
        _NOMINAL_LATENCY_NS
        + 2 * _NOMINAL_OVERHEAD_NS
        + size_bytes * _NOMINAL_INV_BW_NS_PER_BYTE
    )


def _node_weights_ns(
    duration_ns: np.ndarray,
    is_comm: np.ndarray,
    is_p2p: np.ndarray,
    size_bytes: np.ndarray,
) -> np.ndarray:
    """Returns node weights: the recorded duration, or a nominal comm cost.

    Comm ops without a positive, finite recorded duration get the nominal
    wire cost; for a send or recv it is halved, since each end carries half
    of it. Other ops with a negative or non-finite duration (a null reads
    as NaN) weigh nothing.

    Args:
        duration_ns: Recorded duration of each node.
        is_comm: Whether each node is a communication op.
        is_p2p: Whether each node is a send or a receive.
        size_bytes: Bytes moved by each node.

    Returns:
        The weight of each node.
    """
    weights_ns = duration_ns.copy()
    weights_ns[_is_bad_duration(weights_ns)] = 0.0
    is_unrecorded_comm = is_comm & (weights_ns <= 0.0)
    if np.any(is_unrecorded_comm):
        is_unrecorded_p2p = is_p2p & is_unrecorded_comm
        is_collective = is_unrecorded_comm & ~is_unrecorded_p2p
        weights_ns[is_unrecorded_p2p] = 0.5 * _nominal_comm_cost_ns(
            size_bytes[is_unrecorded_p2p]
        )
        weights_ns[is_collective] = _nominal_comm_cost_ns(
            size_bytes[is_collective]
        )
    return weights_ns


def _is_bad_duration(duration_ns: np.ndarray) -> np.ndarray:
    """Returns which durations are negative or not finite."""
    return ~np.isfinite(duration_ns) | (duration_ns < 0.0)
