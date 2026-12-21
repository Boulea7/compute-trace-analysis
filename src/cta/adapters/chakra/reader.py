"""Chakra-ET (.et protobuf and host execution trace JSON) adapter.

Both formats are written as three tables: ``nodes`` (one row per execution
trace node), ``edges`` (data and control dependencies) and ``traffic`` (bytes
sent between each pair of ranks, with collectives expanded to the peer traffic
of their usual algorithm).
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np
import orjson
import polars as pl

from cta import models
from cta import plugins
from cta.adapters import common
from cta.adapters.chakra import _parser

NODES_SCHEMA = pl.Schema(
    {
        "rank": pl.UInt32(),
        "node_id": pl.UInt64(),
        "name": pl.String(),
        "op_class": pl.String(),
        "comm_type": pl.String(),
        "duration_ns": pl.UInt64(),
        "size_bytes": pl.UInt64(),
        "src_rank": pl.Int32(),
        "dst_rank": pl.Int32(),
        "message_tag": pl.UInt32(),
        "num_ops": pl.UInt64(),
        # Process group of a collective or point-to-point op (Chakra's pg_name
        # attribute); "" when the trace does not say.
        "pg_name": pl.String(),
        # GOAL's "cpu N" and "nic N": which CPU and NIC of the rank run the
        # op; 0 for formats without them.
        "cpu": pl.UInt16(),
        "nic": pl.UInt16(),
    }
)

EDGES_SCHEMA = pl.Schema(
    {
        "rank": pl.UInt32(),
        "src_id": pl.UInt64(),
        "dst_id": pl.UInt64(),
        "dep_kind": pl.String(),
    }
)

TRAFFIC_SCHEMA = pl.Schema(
    {
        "src_rank": pl.UInt32(),
        "dst_rank": pl.UInt32(),
        "message_count": pl.UInt64(),
        "total_bytes": pl.UInt64(),
    }
)

# Collectives whose ring algorithm sends (P-1)/P of the buffer to the next rank.
_RING_COLLECTIVES = (
    "ALL_GATHER",
    "REDUCE_SCATTER",
    "REDUCE_SCATTER_BLOCK",
    "BROADCAST",
    "REDUCE",
)

# Host execution trace op names: lowercase substrings -> (op_class, comm_type).
# The first matching entry wins; names matching none are compute.
_HOST_OP_PATTERNS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("allreduce", "all_reduce"), "comm_coll", "ALL_REDUCE"),
    (("allgather", "all_gather"), "comm_coll", "ALL_GATHER"),
    (("reducescatter", "reduce_scatter"), "comm_coll", "REDUCE_SCATTER"),
    (("alltoall", "all_to_all"), "comm_coll", "ALL_TO_ALL"),
    (("send",), "comm_send", "SEND"),
    (("recv",), "comm_recv", "RECV"),
)


def _collective_traffic(nodes: pl.DataFrame, world_size: int) -> pl.DataFrame:
    """Expands every collective into the peer traffic of its usual algorithm.

    Ring AllReduce sends ``2 * (P-1)/P * B`` bytes to the next rank over
    ``2 * (P-1)`` steps; ring AllGather, ReduceScatter, Broadcast and Reduce
    send ``(P-1)/P * B`` over ``P-1`` steps; AllToAll sends ``B/P`` to every
    other rank. Other collectives generate no rows.

    Collectives are counted per (rank, type, size) first, so the work does not
    grow with the number of collectives, only with the number of distinct
    sizes. The per-collective byte counts are rounded down before they are
    multiplied by the count, as when each collective is expanded on its own.

    Args:
        nodes: The ``nodes`` table.
        world_size: The number of ranks P.

    Returns:
        Traffic rows per (src_rank, dst_rank), not yet summed.
    """
    groups = (
        nodes.filter(
            (pl.col("op_class") == "comm_coll") & (pl.col("size_bytes") > 0)
        )
        .group_by("rank", "comm_type", "size_bytes")
        .len()
        .select(
            pl.col("rank").alias("src_rank"),
            "comm_type",
            pl.col("size_bytes"),
            pl.col("len").cast(pl.UInt64).alias("count"),
        )
    )
    size = pl.col("size_bytes")
    count = pl.col("count")
    ranks = pl.lit(world_size, dtype=pl.UInt64)
    next_rank = ((pl.col("src_rank") + 1) % world_size).cast(pl.UInt32)

    all_reduce = groups.filter(pl.col("comm_type") == "ALL_REDUCE").select(
        "src_rank",
        next_rank.alias("dst_rank"),
        (count * (2 * (world_size - 1))).alias("message_count"),
        (count * ((size * (2 * (world_size - 1))) // ranks)).alias(
            "total_bytes"
        ),
    )
    ring = groups.filter(pl.col("comm_type").is_in(_RING_COLLECTIVES)).select(
        "src_rank",
        next_rank.alias("dst_rank"),
        (count * (world_size - 1)).alias("message_count"),
        (count * ((size * (world_size - 1)) // ranks)).alias("total_bytes"),
    )
    all_to_all = (
        groups.filter(pl.col("comm_type") == "ALL_TO_ALL")
        .join(
            pl.DataFrame(
                {"dst_rank": pl.int_range(world_size, eager=True)}
            ).cast({"dst_rank": pl.UInt32}),
            how="cross",
        )
        .filter(pl.col("dst_rank") != pl.col("src_rank"))
        .select(
            "src_rank",
            "dst_rank",
            count.alias("message_count"),
            (count * (size // ranks)).alias("total_bytes"),
        )
    )
    return pl.concat(
        [all_reduce, ring, all_to_all], how="vertical_relaxed"
    ).cast(TRAFFIC_SCHEMA)


def _build_traffic_df(nodes: pl.DataFrame, world_size: int) -> pl.DataFrame:
    """Builds the ``traffic`` table (bytes per src/dst rank pair) of nodes.

    Point-to-point sends contribute their explicit (src_rank, dst_rank). With
    more than one rank, collectives also contribute the peer traffic of their
    ring (or AllToAll) algorithm. Rows are sorted by (src_rank, dst_rank).
    """
    if nodes.is_empty():
        return pl.DataFrame(schema=TRAFFIC_SCHEMA)

    p2p_traffic = (
        nodes.filter(
            (pl.col("op_class") == "comm_send") & (pl.col("dst_rank") >= 0)
        )
        .group_by(
            [
                pl.col("rank").alias("src_rank"),
                pl.col("dst_rank").cast(pl.UInt32),
            ]
        )
        .agg(
            pl.len().cast(pl.UInt64).alias("message_count"),
            pl.col("size_bytes").sum().cast(pl.UInt64).alias("total_bytes"),
        )
        .cast(TRAFFIC_SCHEMA)
    )
    if world_size <= 1:
        return p2p_traffic.sort("src_rank", "dst_rank")
    return (
        pl.concat(
            [p2p_traffic, _collective_traffic(nodes, world_size)],
            how="vertical_relaxed",
        )
        .group_by("src_rank", "dst_rank")
        .agg(pl.col("message_count").sum(), pl.col("total_bytes").sum())
        .sort("src_rank", "dst_rank")
        .cast(TRAFFIC_SCHEMA)
    )


def _write_tables(
    artifact: models.TraceArtifact,
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    out_dir: pathlib.Path,
) -> dict[str, pathlib.Path]:
    """Writes the ``nodes``, ``edges`` and ``traffic`` Parquet tables.

    The world size used for collective traffic is the larger of the
    artifact's world size and the highest rank seen plus one.
    """
    # PyTorch's observer lists its process root node as its own parent; one
    # self-loop leaves the whole graph unordered.
    edges = edges.filter(pl.col("src_id") != pl.col("dst_id"))
    ranks_seen = (
        int(np.max(nodes["rank"].to_numpy())) + 1 if nodes.height else 1
    )
    world_size = max(artifact.world_size, ranks_seen)
    traffic = _build_traffic_df(nodes, world_size)

    return common.write_tables(
        out_dir,
        {
            "nodes": nodes,
            "edges": edges,
            "traffic": traffic,
        },
    )


# Codes the parser gives to the op classes and dependency kinds.
_OP_CLASSES = {
    0: "other",
    1: "memory",
    2: "compute",
    3: "comm_send",
    4: "comm_recv",
    5: "comm_coll",
    6: "storage",
    7: "data_op",
}
_DEPENDENCY_KINDS = {0: "data", 1: "ctrl"}


def _decode(codes: np.ndarray, dictionary: list[str]) -> pl.Series:
    """Returns the strings that dictionary codes stand for."""
    return pl.Series(dictionary, dtype=pl.String).gather(codes)


@plugins.register_adapter("chakra", version="1.4")
class ChakraAdapter:
    """Reads Chakra .et protobuf execution traces (one file per rank).

    Attributes:
        format_name: The registered trace format name, ``"chakra"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "chakra"
    version = "1.4"

    def detect(self, path: pathlib.Path) -> bool:
        """Checks whether a file is a Chakra .et trace.

        Args:
            path: The candidate file.

        Returns:
            True if the file has the .et suffix.
        """
        return path.suffix.lower() == ".et"

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts the artifact's .et files to nodes/edges/traffic tables.

        Each file's rank comes from its name, else from its position when the
        paths are sorted with numbers compared by value (``common.sort_paths``).

        Args:
            artifact: The Chakra .et artifact to read.
            out_dir: The directory to write the Parquet tables to.

        Returns:
            The table names ``"nodes"``, ``"edges"`` and ``"traffic"`` mapped
            to their Parquet paths.
        """
        paths = sorted(artifact.paths)
        positions = common.fallback_positions(paths)
        ranks = [common.infer_rank(path, positions[path]) for path in paths]
        columns = _parser.read_chakra([str(path) for path in paths], ranks)
        op_codes = columns["op_class"]
        n_nodes = len(op_codes)
        if n_nodes:
            pg_names = (
                _decode(columns["pg_name"], columns["pg_names"])
                if "pg_name" in columns
                else pl.repeat("", n_nodes, eager=True)
            )
            nodes = pl.DataFrame(
                {
                    "rank": columns["rank"],
                    "node_id": columns["node_id"],
                    "name": _decode(columns["name"], columns["names"]),
                    "op_class": pl.Series(op_codes).replace_strict(
                        _OP_CLASSES, return_dtype=pl.String
                    ),
                    "comm_type": _decode(
                        columns["comm_type"], columns["comm_types"]
                    ),
                    "duration_ns": columns["duration_ns"],
                    "size_bytes": columns["size_bytes"],
                    "src_rank": columns["src_rank"],
                    "dst_rank": columns["dst_rank"],
                    "message_tag": columns["message_tag"],
                    "num_ops": columns["num_ops"],
                    "pg_name": pg_names,
                    "cpu": np.zeros(n_nodes, dtype=np.uint16),
                    "nic": np.zeros(n_nodes, dtype=np.uint16),
                },
                schema=NODES_SCHEMA,
            )
        else:
            nodes = pl.DataFrame(schema=NODES_SCHEMA)

        edge_kinds = columns["edge_kind"]
        if len(edge_kinds):
            edges = pl.DataFrame(
                {
                    "rank": columns["edge_rank"],
                    "src_id": columns["edge_src"],
                    "dst_id": columns["edge_dst"],
                    "dep_kind": pl.Series(edge_kinds).replace_strict(
                        _DEPENDENCY_KINDS, return_dtype=pl.String
                    ),
                },
                schema=EDGES_SCHEMA,
            )
        else:
            edges = pl.DataFrame(schema=EDGES_SCHEMA)
        return _write_tables(artifact, nodes, edges, out_dir)


# PyTorch records a collective twice: the dispatcher's op (``c10d::allreduce_``)
# and the backend's range (``nccl:all_reduce``).
_DISPATCH_PREFIXES = ("c10d::", "_c10d_functional::")
_BACKEND_PREFIXES = ("nccl:", "gloo:", "ucc:", "mpi:", "xccl:")


def _classify_host_op(name: str) -> tuple[str, str]:
    """Returns the (op_class, comm_type) of a host execution trace op name."""
    lower_name = name.lower()
    for patterns, op_class, comm_type in _HOST_OP_PATTERNS:
        if any(pattern in lower_name for pattern in patterns):
            return op_class, comm_type
    # Matched by namespace only: "broadcast" and "reduce" also name tensor ops
    # (``aten::broadcast_to``, ``aten::index_reduce``).
    for prefix in (*_DISPATCH_PREFIXES, *_BACKEND_PREFIXES):
        if lower_name.startswith(prefix):
            op = lower_name.removeprefix(prefix)
            if op.startswith("broadcast"):
                return "comm_coll", "BROADCAST"
            if op.rstrip("_") == "reduce":
                return "comm_coll", "REDUCE"
    return "compute", ""


def _tensor_bytes(value: Any) -> int:
    """Returns the bytes of the tensors in one host trace argument.

    A tensor is recorded as ``[tensor_id, storage_id, offset, numel, itemsize,
    device]``, and lists of tensors nest.
    """
    if not isinstance(value, list):
        return 0
    if (
        len(value) == 6
        and isinstance(value[5], str)
        and all(isinstance(item, int) for item in value[:5])
    ):
        return value[3] * value[4]
    return sum(_tensor_bytes(item) for item in value)


def _buffer_bytes(node: dict[str, Any]) -> int:
    """Returns the buffer of a communication op: its largest tensor argument.

    That is the message of a send or receive, the buffer of an all-reduce or
    broadcast, the gathered output of an all-gather and the input of a
    reduce-scatter.
    """
    largest = 0
    for side in ("inputs", "outputs"):
        record = node.get(side)
        if isinstance(record, dict):
            values = record.get("values") or ()
            largest = max([largest, *(_tensor_bytes(v) for v in values)])
    return largest


def _argument(node: dict[str, Any], name: str) -> int | None:
    """Returns an op's integer argument, found by name in its ``op_schema``."""
    schema = ""
    for attr in node.get("attrs") or ():
        if isinstance(attr, dict) and attr.get("name") == "op_schema":
            schema = str(attr.get("value", ""))
    params = schema.partition("(")[2].partition(")")[0].split(",")
    names = [p.split("=")[0].split()[-1] for p in params if p.strip()]
    record = node.get("inputs")
    values = record.get("values") if isinstance(record, dict) else None
    if name not in names or not values or names.index(name) >= len(values):
        return None
    value = values[names.index(name)]
    return value if isinstance(value, int) else None


_OBSERVER_NODE_PREFIX = "[pytorch|profiler|execution_trace|"


def _node_attr(node: dict[str, Any], name: str) -> Any:
    """Returns the value of a host trace node's attribute, or None."""
    for attr in node.get("attrs") or ():
        if isinstance(attr, dict) and attr.get("name") == name:
            return attr.get("value")
    return None


def _observer_ops(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, int | None]] | None:
    """Returns the ops of a PyTorch observer trace and their own times.

    PyTorch's ExecutionTraceObserver gives each op an ``rf_id`` attribute and
    its enclosing op as ``ctrl_deps``, with no durations. The ops come back
    in id order, which is the order they started in, without the process
    and thread entries. An op's own time is its Kineto duration from
    ``cta_op_times`` less those of the ops directly inside it; an op
    Kineto missed counts the time of the timed ops inside it. All times are
    None when the trace has no Kineto durations.

    Args:
        payload: The parsed host trace.

    Returns:
        The ops and each op id's own time in nanoseconds, or None for a trace
        not written by the observer.
    """
    nodes = [
        node for node in payload.get("nodes", ()) if isinstance(node, dict)
    ]
    if not any(_node_attr(node, "rf_id") is not None for node in nodes):
        return None
    ops = sorted(
        (
            node
            for node in nodes
            if not str(node.get("name", "")).startswith(_OBSERVER_NODE_PREFIX)
        ),
        key=lambda node: _safe_int(node.get("id"), 0),
    )
    kineto_us: dict[int, float] = {}
    for entry in payload.get("cta_op_times") or ():
        if isinstance(entry, list) and len(entry) == 2:
            rf_id, dur_us = entry
            kineto_us[_safe_int(rf_id, -1)] = dur_us
    inclusive: dict[int, int] = {}
    for op in ops:
        rf_id = _node_attr(op, "rf_id")
        if rf_id is not None and _safe_int(rf_id, -1) in kineto_us:
            inclusive[_safe_int(op.get("id"), 0)] = _safe_duration_ns(
                kineto_us[_safe_int(rf_id, -1)]
            )
    if not inclusive:
        return ops, {_safe_int(op.get("id"), 0): None for op in ops}
    inside: dict[int, int] = {}
    own: dict[int, int | None] = {}
    for op in reversed(ops):
        op_id = _safe_int(op.get("id"), 0)
        total = inclusive.get(op_id, inside.get(op_id, 0))
        own[op_id] = max(0, total - inside.get(op_id, 0))
        parent = op.get("ctrl_deps")
        if isinstance(parent, int):
            inside[parent] = inside.get(parent, 0) + total
    return ops, own


def _drop_backend_twins(
    names: list[str],
    op_classes: list[str],
    comm_types: list[str],
    sizes: list[int],
) -> None:
    """Counts a transfer once when both of its records are in one trace.

    Each dispatcher record cancels one backend record of the same type, which
    becomes ``"other"``. A backend record without a twin is kept.
    """
    unpaired: dict[str, int] = {}
    for name, op_class, comm_type in zip(
        names, op_classes, comm_types, strict=True
    ):
        if op_class.startswith("comm_") and name.startswith(_DISPATCH_PREFIXES):
            unpaired[comm_type] = unpaired.get(comm_type, 0) + 1
    for index, name in enumerate(names):
        comm_type = comm_types[index]
        if unpaired.get(comm_type) and name.startswith(_BACKEND_PREFIXES):
            unpaired[comm_type] -= 1
            op_classes[index], comm_types[index], sizes[index] = "other", "", 0


_INT64_MAX = (1 << 63) - 1
_INT64_MIN = -(1 << 63)
_INT64_UPPER_FLOAT = float(1 << 63)


def _safe_int(value: Any, default: int = 0) -> int:
    """Converts a JSON number to int if it fits in int64, else default."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value if _INT64_MIN <= value <= _INT64_MAX else default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if (
        not math.isfinite(numeric)
        or numeric < _INT64_MIN
        or numeric >= _INT64_UPPER_FLOAT
    ):
        return default
    return int(numeric)


def _safe_duration_ns(value: Any, default_us: float = 1.0) -> int:
    """Converts a microsecond duration to non-negative int64 nanoseconds."""
    if value is None or isinstance(value, bool):
        return int(default_us * 1000.0)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    ns = numeric * 1000.0
    if not math.isfinite(ns) or ns < 0.0 or ns >= _INT64_UPPER_FLOAT:
        return 0
    return int(ns)


@plugins.register_adapter("chakra_host", version="1.6")
class ChakraHostAdapter:
    """Reads host execution trace JSON files.

    Op classes and collective types are inferred from the node names. A trace
    from PyTorch's ExecutionTraceObserver records each op's enclosing op, not
    its dependencies, so its ops are chained in the order they started, which
    assumes a rank's threads do not run ops at the same time. Each op weighs
    its own time, from the Kineto durations ``cta profile chakra`` adds, or
    has a null duration without them.

    Attributes:
        format_name: The registered trace format name, ``"chakra_host"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "chakra_host"
    version = "1.6"

    def detect(self, path: pathlib.Path) -> bool:
        """Checks whether a file is a host execution trace JSON file.

        Args:
            path: The candidate file.

        Returns:
            True for a .json file whose name mentions chakra, host_et or
            execution_trace, or whose first 4 KiB hold the ``ctrl_deps``,
            ``nodes`` and ``schema`` keys.
        """
        if path.suffix.lower() != ".json":
            return False
        lower_name = path.name.lower()
        if (
            "chakra" in lower_name
            or "host_et" in lower_name
            or "execution_trace" in lower_name
        ):
            return True
        head = common.peek_text(path, 4096)
        return (
            '"ctrl_deps"' in head and '"nodes"' in head and '"schema"' in head
        )

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts the artifact's host ET files to nodes/edges/traffic tables.

        Each file's rank comes from its name, else from its position when the
        paths are sorted with numbers compared by value (``common.sort_paths``).

        Args:
            artifact: The host execution trace artifact to read.
            out_dir: The directory to write the Parquet tables to.

        Returns:
            The table names ``"nodes"``, ``"edges"`` and ``"traffic"`` mapped
            to their Parquet paths.
        """
        n_rank: list[int] = []
        n_id: list[int] = []
        n_name: list[str] = []
        n_op_class: list[str] = []
        n_comm_type: list[str] = []
        n_dur: list[int | None] = []
        n_size: list[int] = []
        n_src: list[int] = []
        n_dst: list[int] = []
        n_tag: list[int] = []
        n_pg: list[str] = []

        e_rank: list[int] = []
        e_src: list[int] = []
        e_dst: list[int] = []
        e_kind: list[str] = []

        positions = common.fallback_positions(artifact.paths)
        for path in sorted(artifact.paths):
            rank = common.infer_rank(path, positions[path])
            payload = orjson.loads(path.read_bytes())
            first = len(n_id)
            observer = _observer_ops(payload)
            for node in (
                payload.get("nodes", ()) if observer is None else observer[0]
            ):
                node_id = _safe_int(node["id"], 0)
                name = str(node.get("name", ""))
                op_class, comm_type = _classify_host_op(name)
                duration_ns: int | None
                if observer is None:
                    raw_dur = node.get("dur_us", node.get("duration_micros"))
                    duration_ns = _safe_duration_ns(raw_dur, default_us=1.0)
                else:
                    duration_ns = observer[1][node_id]
                raw_bytes = node.get("comm_bytes", node.get("tensor_bytes"))
                if raw_bytes is None and op_class.startswith("comm_"):
                    # PyTorch records sizes only in the tensor arguments.
                    raw_bytes = _buffer_bytes(node)
                size_bytes = max(0, _safe_int(raw_bytes, 0))
                default_src = rank if op_class == "comm_send" else -1
                default_dst = rank if op_class == "comm_recv" else -1
                peer_src, peer_dst, tag = None, None, None
                if op_class in ("comm_send", "comm_recv"):
                    peer_src = _argument(node, "src")
                    peer_dst = _argument(node, "dst")
                    tag = _argument(node, "tag")
                src_rank = _safe_int(
                    node.get("comm_src", node.get("src_rank", peer_src)),
                    default_src,
                )
                dst_rank = _safe_int(
                    node.get("comm_dst", node.get("dst_rank", peer_dst)),
                    default_dst,
                )
                message_tag = max(
                    0,
                    _safe_int(node.get("comm_tag", node.get("tag", tag)), 0),
                )

                n_rank.append(rank)
                n_id.append(node_id)
                n_name.append(name)
                n_op_class.append(op_class)
                n_comm_type.append(comm_type)
                n_dur.append(duration_ns)
                n_size.append(size_bytes)
                n_src.append(src_rank)
                n_dst.append(dst_rank)
                n_tag.append(message_tag)
                n_pg.append(str(node.get("pg_name", "") or ""))

                if observer is not None:
                    if len(n_id) - 1 > first:
                        e_rank.append(rank)
                        e_src.append(n_id[-2])
                        e_dst.append(node_id)
                        e_kind.append("ctrl")
                    continue
                ctrl_deps = node.get("ctrl_deps") or ()
                if isinstance(ctrl_deps, int):
                    ctrl_deps = (ctrl_deps,)
                for dep_id in ctrl_deps:
                    e_rank.append(rank)
                    e_src.append(int(dep_id))
                    e_dst.append(node_id)
                    e_kind.append("ctrl")

                data_deps = node.get("data_deps") or ()
                for dep_id in data_deps:
                    e_rank.append(rank)
                    e_src.append(int(dep_id))
                    e_dst.append(node_id)
                    e_kind.append("data")

            # Pairing is per trace file, i.e. per rank.
            op_classes, comm_types = n_op_class[first:], n_comm_type[first:]
            sizes = n_size[first:]
            _drop_backend_twins(n_name[first:], op_classes, comm_types, sizes)
            n_op_class[first:], n_comm_type[first:] = op_classes, comm_types
            n_size[first:] = sizes

        count = len(n_id)
        if count:
            nodes = pl.DataFrame(
                {
                    "rank": np.asarray(n_rank, dtype=np.uint32),
                    "node_id": np.asarray(n_id, dtype=np.uint64),
                    "name": pl.Series(n_name, dtype=pl.String),
                    "op_class": pl.Series(n_op_class, dtype=pl.String),
                    "comm_type": pl.Series(n_comm_type, dtype=pl.String),
                    "duration_ns": pl.Series(n_dur, dtype=pl.UInt64),
                    "size_bytes": np.asarray(n_size, dtype=np.uint64),
                    "src_rank": np.asarray(n_src, dtype=np.int32),
                    "dst_rank": np.asarray(n_dst, dtype=np.int32),
                    "message_tag": np.asarray(n_tag, dtype=np.uint32),
                    "num_ops": np.zeros(count, dtype=np.uint64),
                    "pg_name": pl.Series(n_pg, dtype=pl.String),
                    "cpu": np.zeros(count, dtype=np.uint16),
                    "nic": np.zeros(count, dtype=np.uint16),
                },
                schema=NODES_SCHEMA,
            )
        else:
            nodes = pl.DataFrame(schema=NODES_SCHEMA)

        if e_src:
            edges = pl.DataFrame(
                {
                    "rank": np.asarray(e_rank, dtype=np.uint32),
                    "src_id": np.asarray(e_src, dtype=np.uint64),
                    "dst_id": np.asarray(e_dst, dtype=np.uint64),
                    "dep_kind": pl.Series(e_kind, dtype=pl.String),
                },
                schema=EDGES_SCHEMA,
            )
        else:
            edges = pl.DataFrame(schema=EDGES_SCHEMA)
        return _write_tables(artifact, nodes, edges, out_dir)
