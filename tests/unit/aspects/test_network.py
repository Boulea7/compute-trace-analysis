"""Tests for the network-ops table and the ``network`` aspect."""

from __future__ import annotations

import pathlib
import sqlite3

import numpy as np
import polars as pl
import pytest

from cta import models
from cta import plugins
from cta import table_schemas
from cta.adapters.kineto import reader
from cta.adapters.nsys import network_ops
from cta.analysis import network
from cta.ingest import discovery
from tests._fixtures import kineto as synth_kineto

REAL_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"
REAL_DDP_KINETO_DIR = REAL_DIR / "e" / "kineto"


def _kernels(names: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "name": names,
            "category": ["comm"] * len(names),
            "rank": [0] * len(names),
            "device": [0] * len(names),
            "stream": [7] * len(names),
            "step": [0] * len(names),
            "start_ns": [i * 1000 for i in range(len(names))],
            "end_ns": [i * 1000 + 500 for i in range(len(names))],
            "duration_ns": [500] * len(names),
            "bytes": [0] * len(names),
        }
    )


def test_kernel_name_gives_operation_algorithm_and_protocol() -> None:
    ops = network.ops_from_kernels(
        _kernels(
            [
                "ncclDevKernel_AllReduce_Sum_f32_RING_LL(args)",
                "ncclDevKernel_Broadcast_TREE_SIMPLE(x)",
                "ncclDevKernel_Generic_1(x)",
                # NCCL 2.32 drops the reduction and the protocol.
                "ncclDevKernel_AllReduce_f32_RING",
                "ncclDevKernel_SendRecv",
            ]
        )
    )
    assert ops["launch_ns"].to_list() == [-1] * 5
    assert ops["op"].to_list() == [
        "allreduce",
        "broadcast",
        "other",
        "allreduce",
        "sendrecv",
    ]
    assert ops["algo"].to_list() == ["RING", "TREE", "", "RING", ""]
    assert ops["proto"].to_list() == ["LL", "SIMPLE", "", "", ""]
    assert ops["bytes"].to_list() == [0, 0, 0, 0, 0]


def test_collective_metadata_sets_operation_and_bytes() -> None:
    collective = pl.DataFrame(
        {
            "row": [0, 1],
            "collective": ["all_gather", "allreduce"],
            "dtype": ["Float", "Half"],
            "group": ["0", "0"],
            "in_elems": [10, 100],
            "out_elems": [20, 100],
            "group_size": [2, 2],
        }
    )
    ops = network.ops_from_kernels(
        _kernels(
            ["ncclDevKernel_AllGather_RING_LL(x)", "ncclDevKernel_Generic_1(x)"]
        ),
        collective,
    )
    assert ops["op"].to_list() == ["allgather", "allreduce"]
    # An allgather counts its output; an allreduce its input.
    assert ops["bytes"].to_list() == [80, 200]
    assert ops["group_size"].to_list() == [2, 2]


def test_pytorch_collective_aliases_use_base_ops_and_message_sizes() -> None:
    collective = pl.DataFrame(
        {
            "row": [0, 1, 2, 3],
            "collective": [
                "allgather_into_tensor_coalesced",
                "reduce_scatter_tensor_coalesced",
                "all_to_allv",
                "gather_single",
            ],
            "dtype": ["Float"] * 4,
            "group": ["0"] * 4,
            "in_elems": [1000, 4000, 1000, 1000],
            "out_elems": [4000, 1000, 1000, 4000],
            "group_size": [4] * 4,
        }
    )
    ops = network.ops_from_kernels(
        _kernels(["ncclDevKernel_Generic_1(x)"] * 4), collective
    )
    assert ops["op"].to_list() == [
        "allgather",
        "reducescatter",
        "alltoall",
        "gather",
    ]
    assert ops["bytes"].to_list() == [16000, 16000, 4000, 4000]


def test_nccl2_collective_names_use_base_ops_and_message_sizes() -> None:
    collective = pl.DataFrame(
        {
            "row": [0, 1, 2, 3],
            "collective": [
                "allGatherSingleImpl",
                "reduceScatterSingleImpl",
                "allToAllSingleImpl",
                "all_to_all_v_single",
            ],
            "dtype": ["Float"] * 4,
            "group": ["0"] * 4,
            "in_elems": [1000, 4000, 1000, 1000],
            "out_elems": [4000, 1000, 1000, 1000],
            "group_size": [4] * 4,
        }
    )
    ops = network.ops_from_kernels(
        _kernels(["ncclDevKernel_Generic_1(x)"] * 4), collective
    )
    assert ops["op"].to_list() == [
        "allgather",
        "reducescatter",
        "alltoall",
        "alltoall",
    ]
    assert ops["bytes"].to_list() == [16000, 16000, 4000, 4000]


def test_coalesced_kernel_takes_the_sizes_of_its_cpu_record(
    tmp_path: pathlib.Path,
) -> None:
    trace = synth_kineto.write_coalesced_trace(tmp_path / "t.json")
    artifact = models.TraceArtifact(
        format="kineto", paths=(trace,), world_size=1
    )
    paths = reader.KinetoAdapter().ingest(artifact, tmp_path / "o")
    ops = pl.read_parquet(paths["network_ops"]).sort("start_ns")
    assert ops["op"].to_list() == ["allgather"] * 4
    assert ops["bytes"].to_list() == [64000, 64000, 64000, 0]
    assert ops["group_size"].to_list() == [4, 4, 4, 0]


def test_busbw_factors_and_buckets() -> None:
    assert network.busbw_factor("allreduce", 4) == pytest.approx(1.5)
    assert network.busbw_factor("allgather", 4) == pytest.approx(0.75)
    assert network.busbw_factor("broadcast", 4) == 1.0
    assert network.busbw_factor("allreduce", 1) == 1.0
    labels = network.bucket_bytes(np.array([0, 100, 5 << 20, 1 << 30]))
    assert list(labels) == ["unknown", "<1KB", "1-16MB", ">256MB"]


def _ops(
    durations_ns: dict[int, list[int]], size: int, api: str = "nccl"
) -> pl.DataFrame:
    rows = [
        {
            "rank": rank,
            "device": rank,
            "stream": 7,
            "step": 0,
            "api": api,
            "op": "allreduce",
            "posted": False,
            # The launch is 300 ns before the start, 100 ns on rank 1.
            "launch_ns": 1000 * i - (300 if rank == 0 else 100),
            "algo": "RING",
            "proto": "LL",
            "dtype": "Float",
            "group": "0",
            "group_size": 2,
            "peer": -1,
            "bytes": size,
            "start_ns": 1000 * i,
            "end_ns": 1000 * i + d,
            "duration_ns": d,
        }
        for rank, durations in durations_ns.items()
        for i, d in enumerate(durations)
    ]
    return pl.DataFrame(rows, schema=table_schemas.NETWORK_OPS)


def test_bandwidth_and_wait_skew() -> None:
    ops = _ops({0: [1000, 1000], 1: [400, 1000]}, size=2_000_000)
    per_key = network.per_operation(ops).row(0, named=True)
    assert (per_key["api"], per_key["op"], per_key["bucket"]) == (
        "nccl",
        "allreduce",
        "1-16MB",
    )
    assert per_key["calls"] == 4
    # 8 MB in 3.4 us of summed call time; two ranks make the factor 1.
    assert per_key["timed_bytes"] / per_key["timed_ns"] == pytest.approx(
        8_000_000 / 3400
    )
    assert per_key["weighted_bytes"] == per_key["timed_bytes"]
    skew = network.wait_skew_us(ops)
    # Call 0 differs by 600 ns between the ranks, call 1 by none.
    assert skew["skew_us"].to_list() == [pytest.approx(0.3)]


def test_bandwidth_counts_devices_in_the_same_process_group() -> None:
    gpu = _ops({i: [100_000] for i in range(8)}, 10_000_000).with_columns(
        rank=pl.lit(0), group_size=pl.lit(0)
    )
    host = gpu.head(1).with_columns(api=pl.lit("mpi"), device=pl.lit(-1))
    other = gpu.head(1).with_columns(group=pl.lit("1"), device=pl.lit(8))
    send = gpu.head(1).with_columns(op=pl.lit("sendrecv"), device=pl.lit(9))
    rows = network.per_operation(pl.concat([gpu, host, other, send])).filter(
        pl.col("op") == "allreduce"
    )
    weighted = dict(rows.select("api", "weighted_bytes").iter_rows())
    assert weighted == {"nccl": 150_000_000, "mpi": 10_000_000}
    assert network.wait_skew_us(gpu)["skew_us"].to_list() == [0.0]


def test_wait_skew_pairs_calls_by_rank_and_device() -> None:
    ops = _ops({0: [900, 200], 1: [400, 300], 2: [700, 900]}, 1024)
    ops = ops.with_columns(
        rank=pl.col("rank") // 2, device=pl.col("device") % 2
    )
    skew = network.wait_skew_us(ops.reverse())
    assert skew["skew_us"].to_list() == [pytest.approx(0.6)]


@pytest.mark.parametrize(
    ("api", "op"),
    [("p2p", "copy"), ("nccl", "sendrecv"), ("xla", "send"), ("xla", "recv")],
)
def test_point_to_point_calls_still_match_only_across_ranks(
    api: str, op: str
) -> None:
    ops = _ops({0: [10_000], 1: [12_000]}, 1024, api).with_columns(
        op=pl.lit(op), start_ns=pl.col("device") * 1_000_000
    )
    ops = ops.with_columns(end_ns=pl.col("start_ns") + pl.col("duration_ns"))
    assert network.wait_skew_us(ops)["skew_us"].to_list() == [2.0]
    same_rank = ops.with_columns(rank=pl.lit(0))
    assert network.wait_skew_us(same_rank).is_empty()


def test_launch_gap_is_start_minus_launch() -> None:
    ops = _ops({0: [1000, 1000], 1: [400, 1000]}, size=1)
    gap = network.launch_gap_us(ops)
    # Two calls at 300 ns and two at 100 ns.
    assert gap["gap_us"].to_list() == [pytest.approx(0.2)]
    unknown = ops.with_columns(launch_ns=pl.lit(-1))
    assert network.launch_gap_us(unknown).is_empty()


def test_posted_calls_are_counted_but_not_timed() -> None:
    ops = _ops({0: [1000], 1: [1000]}, size=2_000_000).with_columns(
        posted=pl.lit(True)
    )
    per_key = network.per_operation(ops).row(0, named=True)
    assert per_key["calls"] == 2
    assert per_key["bytes"] == 4_000_000
    assert per_key["timed_bytes"] == per_key["timed_ns"] == 0
    assert network.wait_skew_us(ops).is_empty()


def test_mpi_and_ucx_names() -> None:
    assert network.mpi_op("MPI_Allreduce") == ("allreduce", False)
    assert network.mpi_op("MPI_Bcast") == ("broadcast", False)
    assert network.mpi_op("MPI_Isend") == ("send", True)
    assert network.mpi_op("MPI_Reduce_scatter_block") == (
        "reducescatter",
        False,
    )
    assert network.mpi_op("MPI_Ireduce_scatter") == ("reducescatter", True)
    # "I" at the start of a name does not mean nonblocking.
    assert network.mpi_op("MPI_Init") == ("init", False)
    assert network.ucx_op("ucp_tag_send_nbx") == "send"
    assert network.ucx_op("ucp_ep_create") == "other"


def _mpi_export() -> sqlite3.Connection:
    """An in-memory export with MPI calls, a communicator and a UCX submit."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES (1, 'MPI_Allreduce'), (2, 'MPI_Isend'),
            (3, 'MPI_Bcast'), (4, 'ucp_tag_send_nbx');
        CREATE TABLE MPI_COMMUNICATORS (commUid INTEGER, size INTEGER);
        INSERT INTO MPI_COMMUNICATORS VALUES (7, 4);
        CREATE TABLE MPI_COLLECTIVES_EVENTS (start INTEGER, "end" INTEGER,
            textId INTEGER, commUid INTEGER, size INTEGER, recvSize INTEGER);
        INSERT INTO MPI_COLLECTIVES_EVENTS VALUES
            (1000, 3000, 1, 7, 16384, 16384), (5000, 6000, 3, 7, NULL, 128);
        CREATE TABLE MPI_P2P_EVENTS (start INTEGER, "end" INTEGER,
            textId INTEGER, commUid INTEGER, size INTEGER,
            remoteRank INTEGER);
        INSERT INTO MPI_P2P_EVENTS VALUES (1500, 1600, 2, 7, 1024, 1);
        CREATE TABLE UCP_SUBMIT_EVENTS (start INTEGER, "end" INTEGER,
            textId INTEGER, packedSize INTEGER);
        INSERT INTO UCP_SUBMIT_EVENTS VALUES (1520, 1550, 4, 1024);
        """
    )
    return conn


def test_host_ops_from_an_export() -> None:
    conn = _mpi_export()
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    steps = pl.DataFrame(
        {"step": [0, 1], "start_ns": [0, 4000], "end_ns": [3500, 9000]}
    )
    ops = network_ops.host_network_ops(conn, tables, rank=3, steps=steps)
    assert ops.schema == table_schemas.NETWORK_OPS
    rows = {(r["api"], r["op"]): r for r in ops.iter_rows(named=True)}
    allreduce = rows["mpi", "allreduce"]
    # nsys records the buffer times the four ranks; the buffer is 4096 bytes.
    assert allreduce["bytes"] == 4096
    assert allreduce["group_size"] == 4
    assert allreduce["rank"] == 3
    assert allreduce["step"] == 0
    # A broadcast receiver only knows the receive size.
    assert rows["mpi", "broadcast"]["bytes"] == 128
    assert rows["mpi", "broadcast"]["step"] == 1
    assert rows["mpi", "send"]["posted"]
    assert rows["mpi", "send"]["peer"] == 1
    assert rows["mpi", "allreduce"]["peer"] == -1
    assert rows["ucx", "send"]["peer"] == -1
    assert rows["ucx", "send"]["posted"]
    assert rows["ucx", "send"]["bytes"] == 1024


def _host_ops(
    conn: sqlite3.Connection, steps: pl.DataFrame | None = None
) -> pl.DataFrame:
    """The MPI and UCX calls of an export, in start order."""
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    ops = network_ops.host_network_ops(conn, tables, 0, steps)
    assert ops.schema == table_schemas.NETWORK_OPS
    return ops.sort("start_ns")


def test_export_without_strings_gives_no_host_ops() -> None:
    conn = _mpi_export()
    conn.execute("DROP TABLE StringIds")
    assert _host_ops(conn).is_empty()


def test_mpi_calls_without_a_communicator_table_are_kept() -> None:
    conn = _mpi_export()
    conn.execute("DROP TABLE MPI_COMMUNICATORS")
    mpi = _host_ops(conn).filter(pl.col("api") == "mpi")
    assert mpi["op"].to_list() == ["allreduce", "send", "broadcast"]
    assert mpi["group"].to_list() == ["7", "7", "7"]
    assert mpi["group_size"].to_list() == [0, 0, 0]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE StringIds SET value = NULL WHERE id IN (1, 4)",
        'UPDATE {table} SET "end" = NULL WHERE textId IN (1, 4)',
        'UPDATE {table} SET "end" = start WHERE textId IN (1, 4)',
    ],
)
def test_host_calls_without_a_name_or_an_end_are_left_out(change: str) -> None:
    conn = _mpi_export()
    for table in ("MPI_COLLECTIVES_EVENTS", "UCP_SUBMIT_EVENTS"):
        conn.execute(change.format(table=table))
    assert _host_ops(conn)["op"].to_list() == ["send", "broadcast"]


def test_export_whose_host_calls_have_no_names_gives_no_rows() -> None:
    conn = _mpi_export()
    conn.execute("UPDATE StringIds SET value = NULL")
    assert _host_ops(conn).is_empty()


def test_mpi_call_without_a_communicator_has_an_empty_group() -> None:
    conn = _mpi_export()
    conn.execute("UPDATE MPI_COLLECTIVES_EVENTS SET commUid = NULL")
    allreduce = _host_ops(conn).row(0, named=True)
    assert (allreduce["group"], allreduce["group_size"]) == ("", 0)


@pytest.mark.parametrize(
    ("sizes", "size"), [([4], 4), ([4, 4], 4), ([4, 2], 0)]
)
def test_communicator_known_only_by_its_handle(
    sizes: list[int], size: int
) -> None:
    conn = _mpi_export()
    for table in (
        "MPI_COMMUNICATORS",
        "MPI_COLLECTIVES_EVENTS",
        "MPI_P2P_EVENTS",
    ):
        conn.execute(f"ALTER TABLE {table} RENAME COLUMN commUid TO commHandle")
    conn.execute("DELETE FROM MPI_COMMUNICATORS")
    conn.executemany(
        "INSERT INTO MPI_COMMUNICATORS VALUES (7, ?)", [(n,) for n in sizes]
    )
    mpi = _host_ops(conn).filter(pl.col("api") == "mpi")
    assert mpi["group"].to_list() == ["", "", ""]
    assert mpi["group_size"].to_list() == [size] * 3


def test_host_calls_of_an_unmarked_trace_are_all_in_step_zero() -> None:
    assert _host_ops(_mpi_export())["step"].to_list() == [0, 0, 0, 0]


# (function, size, recvSize) as nsys recorded them for a 4096-byte buffer on
# four Open MPI ranks, and the size nccl-tests would report.
_MEASURED = [
    ("MPI_Allgather", 16384, 16384, 16384),
    ("MPI_Allgatherv", 16384, 16384, 16384),
    ("MPI_Allreduce", 16384, 16384, 4096),
    ("MPI_Alltoall", 16384, 16384, 16384),
    ("MPI_Reduce_scatter_block", 16384, 16384, 16384),
    ("MPI_Bcast", 16384, 4096, 4096),  # root
    ("MPI_Bcast", 0, 4096, 4096),
    ("MPI_Gather", 4096, 16384, 16384),  # root
    ("MPI_Gather", 4096, 0, 16384),
    ("MPI_Scatter", 16384, 4096, 16384),  # root
    ("MPI_Scatter", 0, 4096, 16384),
    ("MPI_Reduce", 4096, 16384, 4096),  # root
    ("MPI_Reduce", 4096, 0, 4096),
    ("MPI_Reduce", 0, 12288, 4096),  # root, MPI_IN_PLACE
]


@pytest.mark.parametrize(("name", "size", "recv", "expected"), _MEASURED)
def test_mpi_message_size_convention(
    name: str, size: int, recv: int, expected: int
) -> None:
    mpi = pl.DataFrame(
        {
            "start_ns": [0],
            "end_ns": [10],
            "name": [name],
            "group": ["1"],
            "group_size": [4],
            "peer": [-1],
            "size": [size],
            "recv_size": [recv],
        }
    )
    assert network_ops._mpi_rows(mpi)["bytes"].to_list() == [expected]


def test_export_without_network_tables_gives_no_rows() -> None:
    conn = sqlite3.connect(":memory:")
    steps = pl.DataFrame(
        schema={"step": pl.Int32, "start_ns": pl.Int64, "end_ns": pl.Int64}
    )
    ops = network_ops.host_network_ops(conn, set(), 0, steps)
    assert ops.is_empty()
    assert ops.schema == table_schemas.NETWORK_OPS


def test_peer_copies_become_p2p_rows() -> None:
    kernels = _kernels(["Memcpy_P2P", "Memcpy_H2D"]).with_columns(
        category=pl.lit("memcpy"), bytes=pl.Series([4096, 8192])
    )
    ops = network.ops_from_kernels(kernels)
    assert ops["api"].to_list() == ["p2p"]
    assert ops["bytes"].to_list() == [4096]


def test_aspect_compares_two_apis(tmp_path: pathlib.Path) -> None:
    groups = []
    tables: dict[str, list[dict[str, pathlib.Path]]] = {}
    for name, api, duration in (
        ("mpi_run", "mpi", 2000),
        ("nccl_run", "nccl", 1000),
    ):
        path = tmp_path / f"{name}.parquet"
        _ops(
            {0: [duration] * 3, 1: [duration] * 3}, 1 << 22, api
        ).write_parquet(path)
        groups.append(models.TrialGroup(name, name, ()))
        tables[name] = [{"kineto.network_ops": path}] * 3
    result = plugins.ASPECTS["network"].run(
        tuple(groups), tables, models.AnalysisConfig()
    )
    rows = {r["metric"]: r for r in result.summary.iter_rows(named=True)}
    # Each group ran one API, so the per-API metrics do not overlap...
    assert "busbw_GBps|mpi|allreduce|1-16MB" in rows
    assert "busbw_GBps|nccl|allreduce|1-16MB" in rows
    # ...and the pooled table matches them by operation and size.
    pooled = result.details["by_operation"].row(0, named=True)
    assert pooled["key"] == "allreduce|1-16MB"
    assert pooled["nccl_run"] == pytest.approx(2 * pooled["mpi_run"])
    assert pooled["speedup"] == pytest.approx(2.0)


def _run_aspect(
    tmp_path: pathlib.Path,
    trials_by_group: dict[str, list[pl.DataFrame]],
    config: models.AnalysisConfig | None = None,
    steps: pl.DataFrame | None = None,
) -> models.AspectResult:
    groups = []
    tables: dict[str, list[dict[str, pathlib.Path]]] = {}
    for name, trials in trials_by_group.items():
        groups.append(models.TrialGroup(name, name, ()))
        tables[name] = []
        for i, ops in enumerate(trials):
            paths = {"kineto.network_ops": tmp_path / f"{name}_{i}.parquet"}
            ops.write_parquet(paths["kineto.network_ops"])
            if steps is not None:
                paths["kineto.steps"] = tmp_path / f"{name}_{i}_steps.parquet"
                steps.write_parquet(paths["kineto.steps"])
            tables[name].append(paths)
    return plugins.ASPECTS["network"].run(
        tuple(groups), tables, config or models.AnalysisConfig()
    )


def _summary(result: models.AspectResult, label: str) -> dict[str, float]:
    return dict(result.summary.select("metric", label).iter_rows())


def test_detail_tables_do_not_grow_with_the_trial_count(
    tmp_path: pathlib.Path,
) -> None:
    ops = _ops({0: [1000, 2000], 1: [1500, 2500]}, 1 << 22)
    result = _run_aspect(tmp_path, {"two": [ops] * 2, "three": [ops] * 3})
    for table in result.details.values():
        row = table.row(0, named=True)
        assert row["two"] == pytest.approx(row["three"])
        assert row["delta"] == pytest.approx(0.0)
        assert row["two_count"] == row["three_count"] == 4


def test_bucket_times_leave_out_posted_calls_and_add_up_to_comm_time(
    tmp_path: pathlib.Path,
) -> None:
    large = _ops({rank: [1000] for rank in range(8)}, 1 << 22)
    small = _ops({rank: [500] for rank in range(2)}, 100)
    posted = large.head(1).with_columns(
        posted=pl.lit(True), duration_ns=pl.lit(1_000_000, pl.Int64)
    )
    result = _run_aspect(tmp_path, {"run": [pl.concat([large, small, posted])]})
    rows = _summary(result, "run")
    assert rows["time_ms|nccl|allreduce|1-16MB"] == pytest.approx(0.001)
    assert rows["time_ms|nccl|allreduce|<1KB"] == pytest.approx(0.000125)
    assert rows["comm_time_ms|nccl"] == pytest.approx(0.001125)
    assert rows["comm_calls|nccl"] == 11
    by_api = dict(result.details["by_api"].select("key", "run").iter_rows())
    assert by_api["nccl|allreduce|1-16MB"] == pytest.approx(0.001)


def test_times_are_per_device_on_a_single_process_multi_gpu_trace(
    tmp_path: pathlib.Path,
) -> None:
    one_process = _ops({gpu: [1000] for gpu in range(8)}, 1 << 22)
    one_process = one_process.with_columns(rank=pl.lit(0, pl.Int32))
    eight_ranks = _ops({rank: [1000] for rank in range(8)}, 1 << 22)
    result = _run_aspect(
        tmp_path, {"process": [one_process], "ranks": [eight_ranks]}
    )
    rows = {row["metric"]: row for row in result.summary.iter_rows(named=True)}
    for metric in ("comm_time_ms|nccl", "time_ms|nccl|allreduce|1-16MB"):
        assert rows[metric]["baseline"] == pytest.approx(0.001)
        assert rows[metric]["candidate"] == pytest.approx(0.001)


def test_unsized_calls_get_no_bandwidth_row(tmp_path: pathlib.Path) -> None:
    sized = _ops({0: [1000], 1: [1000]}, 1 << 22)
    unsized = _ops({0: [1000], 1: [1000]}, 0)
    result = _run_aspect(tmp_path, {"run": [pl.concat([sized, unsized])]})
    assert result.details["by_operation"]["key"].to_list() == [
        "allreduce|1-16MB"
    ]
    assert "time_ms|nccl|allreduce|unknown" in _summary(result, "run")


@pytest.mark.parametrize("with_steps", [False, True])
def test_rank_and_device_filters_keep_host_calls(
    tmp_path: pathlib.Path, with_steps: bool
) -> None:
    gpu = _ops({rank: [1000] for rank in range(4)}, 1 << 22)
    host = _ops({rank: [1000] for rank in range(4)}, 1 << 22, "mpi")
    host = host.with_columns(device=pl.lit(-1))
    steps = pl.DataFrame(
        {
            "step": [0] * 4,
            "start_ns": [0] * 4,
            "end_ns": [10_000] * 4,
            "duration_ns": [10_000] * 4,
            "rank": list(range(4)),
        },
        schema=table_schemas.STEPS,
    )
    result = _run_aspect(
        tmp_path,
        {"run": [pl.concat([gpu, host])]},
        models.AnalysisConfig(ranks=(0, 1, 2), devices=(1, 2, 3)),
        steps if with_steps else None,
    )
    rows = _summary(result, "run")
    assert rows["comm_calls|nccl"] == 2
    assert rows["comm_calls|mpi"] == 3


@pytest.mark.skipif(
    not any((REAL_DIR / "f" / "annotated").rglob("*.trace.json.gz")),
    reason="real captures not fetched (python scripts/fetch_real_traces.py f)",
)
def test_real_jax_allreduce_pairs_devices_on_one_rank(
    tmp_path: pathlib.Path,
) -> None:
    bundle = discovery.resolve_bundle(REAL_DIR / "f" / "annotated")
    paths = plugins.ADAPTERS["jax"].ingest(bundle.artifacts["jax"], tmp_path)
    ops = pl.read_parquet(paths["network_ops"])
    calls = ops.filter(pl.col("api") == "nccl", pl.col("op") == "allreduce")
    assert set(calls["rank"]) == {0}
    assert set(calls["device"]) == {0, 1}
    by_device = [
        calls.filter(pl.col("device") == device)
        .sort("start_ns")
        .select("start_ns", "duration_ns")
        .rows()
        for device in (0, 1)
    ]
    spreads = []
    for (a, da), (b, db) in zip(*by_device, strict=True):
        assert max(a, b) < min(a + da, b + db)
        spreads.append(abs(da - db))

    skew = network.wait_skew_us(ops).filter(
        pl.col("api") == "nccl", pl.col("op") == "allreduce"
    )
    assert skew.height == 1
    assert skew["skew_us"].item() == pytest.approx(np.mean(spreads) / 1e3)


@pytest.mark.skipif(
    not (REAL_DDP_KINETO_DIR / "trace_rank1.json.gz").exists(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py)",
)
def test_real_ddp_traces_have_sized_collectives(tmp_path: pathlib.Path) -> None:
    artifact = models.TraceArtifact(
        format="kineto",
        paths=tuple(sorted(REAL_DDP_KINETO_DIR.glob("trace_rank*.json.gz"))),
        world_size=2,
    )
    paths = reader.KinetoAdapter().ingest(artifact, tmp_path)
    ops = pl.read_parquet(paths["network_ops"])
    kernels = pl.read_parquet(paths["kernels"])
    nccl = ops.filter(pl.col("api") == "nccl")
    assert nccl.height == kernels.filter(pl.col("category") == "comm").height
    assert set(ops["rank"].unique()) == {0, 1}
    allreduce = nccl.filter(pl.col("op") == "allreduce", pl.col("bytes") > 0)
    # 524800 float32 elements, seven times on each rank.
    assert allreduce.filter(pl.col("bytes") == 524800 * 4).height == 14
    assert set(allreduce["algo"]) == {"RING"}
    assert set(allreduce["group_size"]) == {2}


def _real_collectives(
    folder: pathlib.Path, tmp_path: pathlib.Path
) -> pl.DataFrame:
    artifact = models.TraceArtifact(
        format="kineto",
        paths=tuple(sorted(folder.glob("trace_rank*.json.gz"))),
        world_size=4,
    )
    paths = reader.KinetoAdapter().ingest(artifact, tmp_path)
    kernels = pl.read_parquet(paths["kernels"])
    nccl = pl.read_parquet(paths["network_ops"]).filter(pl.col("api") == "nccl")
    assert nccl.height == kernels.filter(pl.col("category") == "comm").height
    assert set(nccl["group_size"]) == {4}
    assert set(nccl["dtype"]) == {"Float"}
    return (
        nccl.group_by("rank", "op", "bytes").len().sort("rank", "op", "bytes")
    )


def _expected_collectives(
    all_gather: list[int], reduce_scatter: list[int]
) -> list[tuple[int, str, int, int]]:
    rows = []
    for rank in range(4):
        sizes = {
            "allgather": all_gather,
            "alltoall": sorted([16384, 400 * (4 * rank + 10)]),
            "gather": [8192],
            "reducescatter": reduce_scatter,
        }
        rows += [
            (rank, op, size, 3)
            for op, values in sizes.items()
            for size in values
        ]
    return rows


@pytest.mark.parametrize(
    ("backend", "all_gather", "reduce_scatter"),
    [("legacy", [64000], [32000]), ("nccl2", [16000, 48000], [8000, 24000])],
)
def test_real_coalesced_and_single_collectives(
    backend: str,
    all_gather: list[int],
    reduce_scatter: list[int],
    tmp_path: pathlib.Path,
) -> None:
    folder = REAL_DIR / "h" / backend
    if not (folder / "trace_rank3.json.gz").exists():
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py h)"
        )
    got = _real_collectives(folder, tmp_path)
    assert got.rows() == _expected_collectives(all_gather, reduce_scatter)
