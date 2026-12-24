"""MPI and UCX calls of an Nsight Systems export as ``network_ops`` rows."""

from __future__ import annotations

import sqlite3

import polars as pl

from cta import table_schemas
from cta.analysis import network
from cta.analysis import step_slicing

# Calls come from MPI_* tables (with the communicator's size) and UCP submits.
# A call without a name or that never ended is left out.
_MPI_QUERY = """
SELECT e.start AS start_ns, e."end" AS end_ns, s.value AS name,
       COALESCE(CAST(e.commUid AS TEXT), '') AS "group",
       COALESCE(c.size, 0) AS group_size,
       COALESCE(e.size, 0) AS size, COALESCE(e.recvSize, 0) AS recv_size,
       COALESCE(e.remoteRank, -1) AS peer
FROM ({calls}) e
JOIN StringIds s ON s.id = e.textId
LEFT JOIN ({communicators}) c ON c.comm = e.comm
WHERE s.value IS NOT NULL AND e."end" > e.start
"""
# A handle can be reused, so its size only counts if it is the same each time.
_COMMUNICATORS = """
SELECT {key} AS comm, MAX(size) AS size FROM MPI_COMMUNICATORS
GROUP BY {key} HAVING MIN(size) = MAX(size)
"""
_NO_COMMUNICATORS = "SELECT NULL AS comm, 0 AS size"
# The peer of a point-to-point call is the remote rank in its communicator.
_MPI_CALLS = {
    "MPI_P2P_EVENTS": (
        'SELECT start, "end", textId, {comm_uid} AS commUid, {comm} AS comm, '
        "size, NULL AS recvSize, {remote_rank} AS remoteRank "
        "FROM MPI_P2P_EVENTS"
    ),
    "MPI_COLLECTIVES_EVENTS": (
        'SELECT start, "end", textId, {comm_uid} AS commUid, {comm} AS comm, '
        "size, recvSize, NULL AS remoteRank FROM MPI_COLLECTIVES_EVENTS"
    ),
}
# Restricts a table of calls to one process of a multi-process report.
_OF_PROCESS = (
    "SELECT * FROM {table} WHERE ((globalTid >> 24) & 16777215) = {process}"
)
_UCX_QUERY = """
SELECT e.start AS start_ns, e."end" AS end_ns, s.value AS name,
       COALESCE(e.packedSize, 0) AS size
FROM UCP_SUBMIT_EVENTS e JOIN StringIds s ON s.id = e.textId
WHERE s.value IS NOT NULL AND e."end" > e.start
"""


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Returns the column names of a table; none if it does not exist."""
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _mpi_query(
    conn: sqlite3.Connection, tables: set[str], process: int | None
) -> str:
    """Returns the query of the MPI calls, or '' without a table of them.

    Exports up to nsys 2025.5 name a communicator only by its handle, which
    differs between ranks. It then gives the group's size, but no group.
    """
    communicators = _columns(conn, "MPI_COMMUNICATORS")
    key = next((k for k in ("commUid", "commHandle") if k in communicators), "")
    calls = []
    for table, sql in _MPI_CALLS.items():
        if table not in tables:
            continue
        columns = _columns(conn, table)
        query = sql.format(
            comm_uid="commUid" if "commUid" in columns else "NULL",
            comm=key if key in columns else "NULL",
            remote_rank="remoteRank" if "remoteRank" in columns else "NULL",
        )
        source = f"FROM ({_of_process(conn, table, process)})"
        calls.append(query.replace(f"FROM {table}", source))
    if not calls:
        return ""
    return _MPI_QUERY.format(
        calls=" UNION ALL ".join(calls),
        communicators=(
            _COMMUNICATORS.format(key=key) if key else _NO_COMMUNICATORS
        ),
    )


def _of_process(
    conn: sqlite3.Connection, table: str, process: int | None
) -> str:
    """Returns the query of ``table``'s calls made by ``process``."""
    if process is None or "globalTid" not in _columns(conn, table):
        return f"SELECT * FROM {table}"
    return _OF_PROCESS.format(table=table, process=int(process))


def host_network_ops(
    conn: sqlite3.Connection,
    tables: set[str],
    rank: int,
    steps: pl.DataFrame | None,
    process: int | None = None,
) -> pl.DataFrame:
    """Reads the MPI and UCX calls of one rank's export.

    The message size follows nccl-tests' convention for the operation; see
    ``_message_bytes`` for how it is recovered from what nsys records.
    MPI functions that only post a transfer (``MPI_Isend``) and every UCX
    submit are marked ``posted``: their duration is not a transfer time.

    Args:
        conn: A connection to the SQLite export.
        tables: The table names of the export.
        rank: The rank written to every row.
        steps: The rank's step ranges (``step``, ``start_ns``, ``end_ns``),
            used to number the calls; calls outside every step get -1. None
            if the whole trace is step 0.
        process: Process id whose calls to read, or None for every call.

    Returns:
        A frame conforming to ``table_schemas.NETWORK_OPS``; empty when the
        export has no MPI or UCX tables, or no names for their calls.
    """
    if "StringIds" not in tables:
        return pl.DataFrame(schema=table_schemas.NETWORK_OPS)
    frames = []
    mpi_query = _mpi_query(conn, tables, process)
    if mpi_query:
        frames.append(_mpi_rows(pl.read_database(mpi_query, conn)))
    if "UCP_SUBMIT_EVENTS" in tables:
        source = f"({_of_process(conn, 'UCP_SUBMIT_EVENTS', process)})"
        query = _UCX_QUERY.replace("UCP_SUBMIT_EVENTS", source)
        frames.append(_ucx_rows(pl.read_database(query, conn)))
    frames = [frame for frame in frames if frame.height]
    if not frames:
        return pl.DataFrame(schema=table_schemas.NETWORK_OPS)
    ops = pl.concat(frames, how="vertical_relaxed")
    return (
        ops.with_columns(
            pl.lit(rank, dtype=pl.Int32).alias("rank"),
            pl.Series(
                "step", step_slicing.step_of(ops["start_ns"].to_numpy(), steps)
            ),
        )
        .select(list(table_schemas.NETWORK_OPS))
        .cast(table_schemas.NETWORK_OPS)
    )


def _mpi_rows(mpi: pl.DataFrame) -> pl.DataFrame:
    """Gives MPI rows the shared columns."""
    kinds = {name: network.mpi_op(name) for name in mpi["name"].unique()}
    rows = mpi.with_columns(
        pl.col("name")
        .replace_strict(
            {name: op for name, (op, _) in kinds.items()},
            return_dtype=pl.String,
        )
        .alias("op"),
        pl.col("name")
        .replace_strict(
            {name: posted for name, (_, posted) in kinds.items()},
            return_dtype=pl.Boolean,
        )
        .alias("posted"),
    )
    return rows.select(
        pl.lit("mpi").alias("api"),
        "op",
        "posted",
        "group",
        "group_size",
        "peer",
        _message_bytes().alias("bytes"),
        "start_ns",
        "end_ns",
    ).pipe(_with_host_columns)


def _message_bytes() -> pl.Expr:
    """Recovers the message size nccl-tests would report from nsys's numbers.

    nsys records ``size`` and ``recvSize`` as the buffer times the number of
    ranks (one less for ``MPI_IN_PLACE``) for most collectives, and as the
    plain per-rank buffer for the others. Measured on Open MPI 5 with 2, 3 and
    4 ranks:

    - allgather, alltoall, reduce_scatter_block: ``size`` is already the
      total (nccl-tests' size);
    - allreduce: ``size`` is the buffer times the group size, so it is
      divided by it;
    - broadcast: ``recvSize`` is the buffer on every rank;
    - reduce: ``size`` is the buffer; at an in-place root it is missing and
      ``recvSize`` is the buffer times (ranks - 1);
    - gather, scatter: the chunk each rank holds, times the group size.

    An ``MPI_IN_PLACE`` allreduce, allgather or alltoall cannot be told from
    a plain one, so its size is read as a plain call's. Other functions, and
    a communicator of unknown size, take the larger of the two numbers.
    """
    op, ranks = pl.col("op"), pl.col("group_size")
    send, recv = pl.col("size"), pl.col("recv_size")
    largest = pl.max_horizontal(send, recv)
    return (
        pl.when(ranks < 2)
        .then(largest)
        .when(op == "allreduce")
        .then(largest // ranks)
        .when(op == "broadcast")
        .then(recv)
        .when(op == "reduce")
        .then(pl.when(send > 0).then(send).otherwise(recv // (ranks - 1)))
        .when(op == "scatter")
        .then(recv * ranks)
        .when(op == "gather")
        .then(send * ranks)
        .otherwise(largest)
    )


def _ucx_rows(ucx: pl.DataFrame) -> pl.DataFrame:
    """Gives UCX submit rows the shared columns."""
    ops = {name: network.ucx_op(name) for name in ucx["name"].unique()}
    return ucx.select(
        pl.lit("ucx").alias("api"),
        pl.col("name").replace_strict(ops, return_dtype=pl.String).alias("op"),
        pl.lit(True).alias("posted"),
        pl.lit("").alias("group"),
        pl.lit(0).alias("group_size"),
        pl.lit(-1).alias("peer"),
        pl.col("size").alias("bytes"),
        "start_ns",
        "end_ns",
    ).pipe(_with_host_columns)


def _with_host_columns(rows: pl.DataFrame) -> pl.DataFrame:
    """Adds what host calls lack: no device, no stream, no algorithm."""
    return rows.with_columns(
        (pl.col("end_ns") - pl.col("start_ns")).alias("duration_ns"),
        pl.lit(-1).alias("launch_ns"),
        pl.lit(-1).alias("device"),
        pl.lit(-1).alias("stream"),
        pl.lit("").alias("algo"),
        pl.lit("").alias("proto"),
        pl.lit("").alias("dtype"),
    )
