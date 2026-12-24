"""Tests for the Nsight Systems SQLite adapter.

Small exports with the real Nsight Systems schema check how kernels are
attributed to steps and NVTX scopes and how memsets and ranks are read; real
captures from GPU nodes check per-rank, multi-GPU and GPU-metrics reports.
"""

from __future__ import annotations

import contextlib
import pathlib
import sqlite3
from typing import Any
import warnings

import polars as pl
import pytest

import cta
from cta import models
from cta import plugins
from cta.adapters.nsys import reader
from cta.viz import context as viz_context
from tests._fixtures import nsys as nsys_fixture

REAL_DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"


def _ingest(
    report_paths: list[pathlib.Path], out_dir: pathlib.Path
) -> dict[str, pl.DataFrame]:
    """Ingests Nsight Systems exports as one artifact and reads its tables.

    Args:
        report_paths: One SQLite export per rank, in any order.
        out_dir: Directory for the adapter's Parquet output; it is created.

    Returns:
        Every table the adapter wrote, keyed by table name.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = models.TraceArtifact(
        format="nsys",
        paths=tuple(sorted(report_paths)),
        world_size=len(report_paths),
    )
    table_paths = reader.NsysAdapter().ingest(artifact, out_dir)
    return {name: pl.read_parquet(path) for name, path in table_paths.items()}


def _write_nsys_export(
    db_path: pathlib.Path,
    *,
    kernels: list[tuple],
    nvtx: list[tuple],
    runtime: list[tuple],
    memset: list[tuple] | None = None,
) -> pathlib.Path:
    """Writes a minimal SQLite export with the real Nsight Systems schema.

    The string table maps id 1 to `gemm_kernel` and id 2 to
    `cudaLaunchKernel`, the name given to every runtime call.

    Args:
        db_path: Where to create the SQLite file.
        kernels: Kernel rows as `(name_id, start, end, device, stream,
            correlation_id)`.
        nvtx: NVTX ranges as `(text, start, end, thread_id)`.
        runtime: Runtime API calls as `(correlation_id, thread_id, start,
            end)`.
        memset: Memset rows as `(start, end, bytes, device, correlation_id)`,
            all on stream 7.

    Returns:
        `db_path`.
    """
    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            demangledName INTEGER, shortName INTEGER, start INTEGER,
            end INTEGER, deviceId INTEGER, streamId INTEGER,
            correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            nameId INTEGER, start INTEGER, end INTEGER,
            correlationId INTEGER, globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
            start INTEGER, end INTEGER, bytes INTEGER, deviceId INTEGER,
            streamId INTEGER, correlationId INTEGER);
        CREATE TABLE NVTX_EVENTS (
            eventType INTEGER, start INTEGER, end INTEGER, text TEXT,
            textId INTEGER, globalTid INTEGER);
        """
    )
    connection.executemany(
        "INSERT INTO StringIds VALUES (?, ?)",
        [(1, "gemm_kernel"), (2, "cudaLaunchKernel")],
    )
    # The name id fills both the demangled and the short name column.
    kernel_rows = [(name_id, name_id, *rest) for name_id, *rest in kernels]
    connection.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?)",
        kernel_rows,
    )
    runtime_rows = [
        (start, end, correlation_id, thread_id)
        for correlation_id, thread_id, start, end in runtime
    ]
    connection.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2, ?, ?, ?, ?)",
        runtime_rows,
    )
    connection.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?, ?, 7, ?)",
        memset or [],
    )
    nvtx_rows = [
        (start, end, text, thread_id) for text, start, end, thread_id in nvtx
    ]
    connection.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (59, ?, ?, ?, NULL, ?)", nvtx_rows
    )
    connection.commit()
    connection.close()
    return db_path


def test_kernel_attributed_to_launching_step_not_gpu_time(
    tmp_path: pathlib.Path,
) -> None:
    # Step 0's CPU range ends at 1_000. Its kernel is launched at 900 but only
    # runs at 1_500, inside step 1's CPU range.
    db_path = _write_nsys_export(
        tmp_path / "a.sqlite",
        kernels=[(1, 1_500, 1_900, 0, 7, 11), (1, 2_500, 2_900, 0, 7, 12)],
        nvtx=[
            ("ProfilerStep#0", 0, 1_000, 5),
            ("ProfilerStep#1", 1_100, 2_100, 5),
        ],
        runtime=[(11, 5, 900, 910), (12, 5, 1_900, 1_910)],
    )
    kernels = _ingest([db_path], tmp_path / "o1")["kernels"].sort("start_ns")
    # A lookup by GPU time would give [1, -1].
    assert kernels["step"].to_list() == [0, 1]


def test_scope_is_innermost_range_even_after_sibling_ended(
    tmp_path: pathlib.Path,
) -> None:
    # `outer` (0..1000) contains the inner range A (100..200). The launch at
    # 500 is inside `outer` only, because A has already ended.
    db_path = _write_nsys_export(
        tmp_path / "b.sqlite",
        kernels=[(1, 600, 700, 0, 7, 1), (1, 150, 180, 0, 7, 2)],
        nvtx=[
            ("ProfilerStep#0", 0, 1_000, 5),
            ("outer", 0, 1_000, 5),
            ("A", 100, 200, 5),
        ],
        runtime=[(1, 5, 500, 505), (2, 5, 150, 155)],
    )
    kernels = _ingest([db_path], tmp_path / "o2")["kernels"].sort("start_ns")
    # A lookup that only checks the latest-starting range would give "" for
    # the second kernel.
    assert kernels["scope"].to_list() == ["A", "outer"]


def test_memset_device_and_rank_are_ingested(tmp_path: pathlib.Path) -> None:
    rank0_db_path = _write_nsys_export(
        tmp_path / "x_rank0.sqlite",
        kernels=[(1, 10, 20, 0, 7, 1)],
        nvtx=[("ProfilerStep#0", 0, 100, 5)],
        runtime=[(1, 5, 5, 6)],
        memset=[(30, 40, 512, 0, 2)],
    )
    rank1_db_path = _write_nsys_export(
        tmp_path / "x_rank1.sqlite",
        kernels=[(1, 10, 20, 1, 7, 1)],
        nvtx=[("ProfilerStep#0", 0, 100, 5)],
        runtime=[(1, 5, 5, 6)],
    )
    tables = _ingest([rank0_db_path, rank1_db_path], tmp_path / "o3")
    kernels = tables["kernels"]
    # Both reports are read, not just the first.
    assert sorted(kernels["rank"].unique().to_list()) == [0, 1]
    assert kernels.filter(pl.col("rank") == 1)["device"].to_list() == [1]
    memsets = kernels.filter(pl.col("name") == "Memset")
    assert memsets["bytes"].to_list() == [512]
    assert tables["steps"].group_by("rank").len().height == 2


def test_missing_step_markers_warns(tmp_path: pathlib.Path) -> None:
    db_path = _write_nsys_export(
        tmp_path / "c.sqlite",
        kernels=[(1, 10, 20, 0, 7, 1)],
        nvtx=[],
        runtime=[(1, 5, 5, 6)],
    )
    with pytest.warns(RuntimeWarning, match="no NVTX step markers"):
        _ingest([db_path], tmp_path / "o4")


@pytest.mark.skipif(
    not (REAL_DATA_DIR / "b" / "ranks_rank0.sqlite").exists(),
    reason="local-only nsys captures in b/ (not in the public dataset)",
)
def test_real_per_rank_and_multi_gpu_reports(tmp_path: pathlib.Path) -> None:
    rank_reports = [
        REAL_DATA_DIR / "b" / "ranks_rank0.sqlite",
        REAL_DATA_DIR / "b" / "ranks_rank1.sqlite",
    ]
    per_rank = _ingest(rank_reports, tmp_path / "r")
    per_rank_kernels = per_rank["kernels"]
    assert sorted(per_rank_kernels["rank"].unique().to_list()) == [0, 1]
    # NCCL all-reduce runs on both ranks.
    assert per_rank_kernels.filter(pl.col("category") == "comm").height > 0
    steps_per_rank = per_rank["steps"].group_by("rank").len()
    assert steps_per_rank["len"].to_list() == [6, 6]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi_gpu = _ingest(
            [REAL_DATA_DIR / "b" / "multigpu.sqlite"], tmp_path / "m"
        )
    multi_gpu_kernels = multi_gpu["kernels"]
    assert sorted(multi_gpu_kernels["device"].unique().to_list()) == [0, 1]
    assert multi_gpu_kernels.filter(pl.col("name") == "Memset").height > 0


@pytest.mark.skipif(
    not (REAL_DATA_DIR / "a_nsys" / "single_fp16_gpumetrics.sqlite").exists(),
    reason="local-only nsys capture in a_nsys/ (not in the public dataset)",
)
def test_real_gpu_metrics_keep_zero_samples_and_are_windowed(
    tmp_path: pathlib.Path,
) -> None:
    from cta.analysis import step_slicing

    report_path = REAL_DATA_DIR / "a_nsys" / "single_fp16_gpumetrics.sqlite"
    tables = _ingest([report_path], tmp_path / "g")
    gpu_metrics, steps = tables["gpu_metrics"], tables["steps"]
    assert gpu_metrics["metric_name"].n_unique() == 30
    # Zero-valued samples are kept.
    assert (gpu_metrics["value"] == 0).sum() > 0
    assert steps.height == 6
    assert "rank" in gpu_metrics.columns
    samples_in_steps = step_slicing.gpu_metrics_in_steps(gpu_metrics, steps)
    # Idle time outside the steps of the capture is excluded.
    assert 0 < samples_in_steps.height < gpu_metrics.height


@pytest.mark.skipif(
    not (REAL_DATA_DIR / "g" / "multigpu_gpumetrics.sqlite").exists(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py g)",
)
def test_real_gpu_metrics_of_two_gpus_keep_their_own_names(
    tmp_path: pathlib.Path,
) -> None:
    report_path = REAL_DATA_DIR / "g" / "multigpu_gpumetrics.sqlite"
    gpu_metrics = _ingest([report_path], tmp_path / "g")["gpu_metrics"]
    conn = sqlite3.connect(f"file:{report_path}?mode=ro", uri=True)
    expected = dict(
        conn.execute(
            "SELECT t.metricName, COUNT(*) FROM GPU_METRICS g "
            "JOIN TARGET_INFO_GPU_METRICS t "
            "ON g.typeId = t.typeId AND g.metricId = t.metricId "
            "GROUP BY t.metricName"
        ).fetchall()
    )
    rows = conn.execute("SELECT COUNT(*) FROM GPU_METRICS").fetchone()[0]
    conn.close()
    counts = gpu_metrics.group_by("metric_name").len()
    assert gpu_metrics.height == rows
    assert dict(zip(counts["metric_name"], counts["len"], strict=True)) == (
        expected
    )


def _write_processes(
    path: pathlib.Path,
    devices_by_pid: dict[int, list[int]],
    steps: int = 3,
    gpus: dict[tuple[int, int], int] | None = None,
) -> None:
    """Writes one export of the processes of ``nsys -- torchrun``.

    Args:
        path: Where to create the SQLite file.
        devices_by_pid: The CUDA devices that each process uses.
        steps: The number of steps of each process.
        gpus: GPU id per process id and CUDA device. Every GPU, and GPU 9,
            gets one metric sample with its id as the value. The highest id is
            the machine's first GPU.
    """
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            demangledName INTEGER, start INTEGER, end INTEGER,
            deviceId INTEGER, streamId INTEGER, correlationId INTEGER,
            globalPid INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            nameId INTEGER, start INTEGER, end INTEGER,
            globalTid INTEGER, correlationId INTEGER
        );
        CREATE TABLE NVTX_EVENTS (
            text TEXT, start INTEGER, end INTEGER, globalTid INTEGER
        );
        INSERT INTO StringIds VALUES (1, 'kernel'), (2, 'cudaLaunchKernel');
        """
    )
    for offset, (pid, devices) in enumerate(sorted(devices_by_pid.items())):
        thread = (pid << 24) | 1
        # CUDA numbers correlation ids per process, so they collide.
        correlation = 0
        for step in range(steps):
            # The processes run side by side, slightly shifted.
            start = 1_000_000 * step + 1_000 * offset
            conn.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)",
                (f"step_{step}", start, start + 900_000, thread),
            )
            for device in devices:
                correlation += 1
                conn.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME "
                    "VALUES (2, ?, ?, ?, ?)",
                    (start + 10, start + 20, thread, correlation),
                )
                conn.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
                    "VALUES (1, ?, ?, ?, 7, ?, ?)",
                    (start + 100, start + 500, device, correlation, pid << 24),
                )
    if gpus is not None:
        conn.executescript(
            """
            CREATE TABLE TARGET_INFO_CUDA_DEVICE (
                gpuId INTEGER, cudaId INTEGER, pid INTEGER
            );
            CREATE TABLE TARGET_INFO_GPU (id INTEGER, cuDevice INTEGER);
            CREATE TABLE TARGET_INFO_GPU_METRICS (
                typeId INTEGER, metricId INTEGER, metricName TEXT
            );
            CREATE TABLE GPU_METRICS (
                typeId INTEGER, metricId INTEGER, timestamp INTEGER, value REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (?, ?, ?)",
            [(gpu, device, pid) for (pid, device), gpu in gpus.items()],
        )
        for gpu in {*gpus.values(), 9}:
            conn.execute(
                "INSERT INTO TARGET_INFO_GPU VALUES (?, ?)", (gpu, -gpu)
            )
            type_id = 0x1000100000000 + gpu
            conn.execute(
                "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, 1, ?)",
                (type_id, "SMs Active"),
            )
            conn.execute(
                "INSERT INTO GPU_METRICS VALUES (?, 1, 1200, ?)", (type_id, gpu)
            )
    conn.commit()
    conn.close()


@pytest.mark.parametrize(
    ("devices_by_pid", "ranks"),
    [
        # Two processes with a GPU each: two ranks, numbered by GPU.
        ({700: [1], 800: [0]}, {0: [0], 1: [1]}),
        # One process driving two GPUs stays one rank.
        ({700: [0, 1]}, {0: [0, 1]}),
        # Two processes sharing a GPU stay one rank.
        ({700: [0], 800: [0]}, {0: [0]}),
    ],
)
def test_processes_with_their_own_gpus_are_ranks(
    tmp_path: pathlib.Path,
    devices_by_pid: dict[int, list[int]],
    ranks: dict[int, list[int]],
) -> None:
    report = tmp_path / "trace.sqlite"
    _write_processes(report, devices_by_pid)

    tables = plugins.ADAPTERS["nsys"].ingest(
        models.TraceArtifact(format="nsys", paths=(report,)), tmp_path / "out"
    )

    kernels = pl.read_parquet(tables["kernels"])
    assert {
        rank: sorted(set(group["device"]))
        for (rank,), group in kernels.group_by("rank", maintain_order=True)
    } == ranks
    steps = pl.read_parquet(tables["steps"])
    processes_per_rank = len(devices_by_pid) // len(ranks)
    assert steps.group_by("rank").len()["len"].to_list() == [
        3 * processes_per_rank
    ] * len(ranks)
    calls = pl.read_parquet(tables["runtime_calls"])
    assert calls.height == kernels.height
    assert sorted(set(calls["rank"])) == sorted(ranks)
    assert kernels["step"].is_between(0, 2).all()


@pytest.mark.parametrize(
    ("processes", "ranks"),
    [
        ({"node0": 2, "node1": 1}, {"node0": [0, 1], "node1": [2]}),
        ({"node0": 1, "node1": 2}, {"node0": [0], "node1": [1, 2]}),
        ({"a_rank1": 1, "b_rank0": 2}, {"a_rank1": [2], "b_rank0": [0, 1]}),
        ({"rank0": 2, "rank2": 2}, {"rank0": [0, 1], "rank2": [4, 5]}),
        ({"rank3": 1}, {"rank3": [3]}),
        ({"rank1": 1, "rank3": 1}, {"rank1": [1], "rank3": [3]}),
    ],
    ids=[
        "larger_first",
        "smaller_first",
        "named_out_of_order",
        "missing_report_counts_as_the_largest",
        "one_named_report",
        "named_reports_of_one_rank",
    ],
)
def test_ranks_of_several_reports_do_not_collide(
    tmp_path: pathlib.Path,
    processes: dict[str, int],
    ranks: dict[str, list[int]],
) -> None:
    paths = []
    for offset, (name, count) in enumerate(processes.items()):
        paths.append(tmp_path / f"{name}.sqlite")
        pids = range(100 * (offset + 1), 100 * (offset + 1) + count)
        _write_processes(
            paths[-1], {pid: [i] for i, pid in enumerate(pids)}, 3 + offset
        )
    tables = _ingest(paths, tmp_path / "out")
    expected = {
        rank: 3 + offset
        for offset, name in enumerate(processes)
        for rank in ranks[name]
    }
    for name in ("kernels", "steps", "runtime_calls"):
        counts = tables[name].group_by("rank").len()
        assert dict(counts.iter_rows()) == expected, name
        assert tables[name].schema["rank"] == pl.Int32


def test_ranks_that_each_see_their_gpu_as_device_zero(
    tmp_path: pathlib.Path,
) -> None:
    report = tmp_path / "trace.sqlite"
    _write_processes(
        report, {700: [0], 800: [0]}, gpus={(700, 0): 1, (800, 0): 2}
    )
    tables = _ingest([report], tmp_path / "out")
    kernels = tables["kernels"]
    assert kernels.select("rank", "device").unique().sort("rank").rows() == [
        (0, 0),
        (1, 0),
    ]
    assert tables["steps"].group_by("rank").len()["len"].to_list() == [3, 3]
    assert dict(tables["gpu_metrics"].select("rank", "value").iter_rows()) == {
        0: 2.0,
        1: 1.0,
    }


def test_processes_sharing_a_gpu_under_two_device_numbers_are_one_rank(
    tmp_path: pathlib.Path,
) -> None:
    report = tmp_path / "trace.sqlite"
    _write_processes(
        report, {700: [0], 800: [1]}, gpus={(700, 0): 1, (800, 1): 1}
    )
    assert _ingest([report], tmp_path / "out")["kernels"][
        "rank"
    ].unique().to_list() == [0]


def test_gpu_metrics_go_to_the_rank_that_drives_the_gpu(
    tmp_path: pathlib.Path,
) -> None:
    paths = [tmp_path / "node0.sqlite", tmp_path / "node1.sqlite"]
    for path in paths:
        _write_processes(
            path, {700: [0], 800: [1]}, gpus={(700, 0): 1, (800, 1): 0}
        )
    gpu_metrics = _ingest(paths, tmp_path / "out")["gpu_metrics"]
    assert sorted(gpu_metrics.select("rank", "value").rows()) == [
        (0, 1.0),
        (1, 0.0),
        (2, 1.0),
        (3, 0.0),
    ]


def test_gpu_metrics_of_a_gpu_that_no_process_used_are_left_out(
    tmp_path: pathlib.Path,
) -> None:
    report = tmp_path / "trace.sqlite"
    _write_processes(report, {700: [1]}, gpus={(700, 0): 0, (700, 1): 3})
    gpu_metrics = _ingest([report], tmp_path / "out")["gpu_metrics"]
    assert gpu_metrics.select("rank", "value").rows() == [(0, 3.0)]


def test_gpu_metrics_of_unknown_gpus_stay_with_their_report(
    tmp_path: pathlib.Path,
) -> None:
    paths = [tmp_path / "node0.sqlite", tmp_path / "node1.sqlite"]
    for path in paths:
        _write_processes(
            path, {700: [0], 800: [1]}, gpus={(700, 0): 1, (800, 1): 0}
        )
        with contextlib.closing(sqlite3.connect(path)) as connection:
            connection.execute("DROP TABLE TARGET_INFO_CUDA_DEVICE")
            connection.commit()
    gpu_metrics = _ingest(paths, tmp_path / "out")["gpu_metrics"]
    assert sorted(gpu_metrics["rank"]) == [0, 0, 0, 2, 2, 2]


@pytest.mark.parametrize("name", ["run#1", "run?1", "run%20x"])
@pytest.mark.parametrize("in_directory", [True, False])
def test_uri_characters_in_the_path_are_literal(
    tmp_path: pathlib.Path, name: str, in_directory: bool
) -> None:
    traces = tmp_path / "traces"
    db_path = traces / (f"{name}/t" if in_directory else name)
    db_path = db_path.with_name(f"{db_path.name}.sqlite")
    nsys_fixture.write_sqlite(db_path, legacy_gpu_metrics=True)
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        connection.executescript(
            """
            CREATE TABLE UCP_SUBMIT_EVENTS (
                start INTEGER, end INTEGER, textId INTEGER, packedSize INTEGER);
            INSERT INTO StringIds VALUES (99, 'ucp_tag_send_nbx');
            INSERT INTO UCP_SUBMIT_EVENTS VALUES (1000000, 1000500, 99, 4096);
            """
        )
    before = sorted(traces.rglob("*"))
    assert reader.NsysAdapter().detect(db_path)
    tables = _ingest([db_path], tmp_path / "out")
    assert tables["gpu_metrics"].height == 6
    assert tables["network_ops"].filter(pl.col("api") == "ucx").height == 1
    assert sorted(traces.rglob("*")) == before


@pytest.mark.parametrize("is_database", [True, False])
def test_detect_closes_its_connection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, is_database: bool
) -> None:
    db_path = tmp_path / "trace.sqlite"
    if is_database:
        nsys_fixture.write_sqlite(db_path)
    else:
        db_path.write_bytes(b"not a database" * 100)
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def recording_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        opened.append(real_connect(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", recording_connect)
    assert reader.NsysAdapter().detect(db_path) is is_database
    assert opened
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def _replace_gpu_metrics(
    db_path: pathlib.Path, table: str, column: str, values: list[str | None]
) -> pathlib.Path:
    """Replaces an export's GPU metrics with one text column of values."""
    nsys_fixture.write_sqlite(db_path)
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        connection.execute("DROP TABLE GPU_METRICS")
        connection.execute(f"CREATE TABLE {table} ({column} TEXT)")
        connection.executemany(
            f"INSERT INTO {table} VALUES (?)", [(value,) for value in values]
        )
        connection.commit()
    return db_path


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("GENERIC_EVENTS", "data"),
        ("GENERIC_EVENT", "value"),
        ("GPU_METRICS", "value"),
        ("GPU_METRICS", "data"),
    ],
)
def test_text_gpu_metrics_skip_values_that_are_not_numbers(
    tmp_path: pathlib.Path, table: str, column: str
) -> None:
    event = {
        "SM Active": "45.5",
        "GR Active": 80,
        "Device": "GPU 0",
        "Unit": None,
        "Range": [0, 100],
        "Idle": "nan",
        "Huge": 10**400,
    }
    values = [str(event), None, "not a dict", "{[1]: 2}"]
    db_path = _replace_gpu_metrics(tmp_path / "t.sqlite", table, column, values)
    metrics = _ingest([db_path], tmp_path / "out")["gpu_metrics"]
    assert metrics.select("metric_name", "value").rows() == [
        ("SM Active", 45.5),
        ("GR Active", 80.0),
    ]


@pytest.mark.parametrize("table", ["GENERIC_EVENTS", "GPU_METRICS"])
def test_metric_table_without_a_text_column_gives_no_samples(
    tmp_path: pathlib.Path, table: str
) -> None:
    db_path = _replace_gpu_metrics(
        tmp_path / "t.sqlite", table, "typeId", ["1"]
    )
    tables = _ingest([db_path], tmp_path / "out")
    assert tables["gpu_metrics"].is_empty()
    assert tables["kernels"].height


@pytest.mark.parametrize(
    ("text", "step"),
    [
        ("ProfilerStep#0", 0),
        ("step 3", 3),
        ("train_step_5", 5),
        ("TrainStep 3", 3),
        ("timestep_4", 4),
        ("iteration_12", 12),
        ("train_iter_3", 3),
        ("val/iter:8", 8),
        ("TrainIter 6", 6),
        ("DDPInference7", 7),
        ("writer 1 iter 9", 9),
        ("step \u0663", 3),
        ("step_2147483647", 2147483647),
        ("step_" + "0" * 30 + "7", 7),
        ("writer_0", None),
        ("limiter_1", None),
        ("WRITER_2", None),
        ("Arbiter 2", None),
        ("preinference 1", None),
        ("step_2147483648", None),
        ("step_99999999999999999999", None),
        ("step_" + "\u0663" * 5000, None),
    ],
)
def test_step_number_of_nvtx_text(text: str, step: int | None) -> None:
    is_step, number = reader._step_pattern_of_texts([text])
    assert is_step.tolist() == [step is not None]
    assert number.tolist() == [-1 if step is None else step]


def test_kernel_and_its_launch_call_share_a_nested_step(
    tmp_path: pathlib.Path,
) -> None:
    db_path = _write_nsys_export(
        tmp_path / "t.sqlite",
        kernels=[(1, 160, 170, 0, 7, 1), (1, 510, 520, 0, 7, 2)],
        nvtx=[("step_0", 0, 1000, 42), ("step_1", 100, 200, 42)],
        runtime=[(1, 42, 150, 155), (2, 42, 500, 505)],
    )
    tables = _ingest([db_path], tmp_path / "out")
    assert tables["kernels"]["step"].to_list() == [1, 0]
    assert tables["runtime_calls"]["step"].to_list() == [1, 0]


@pytest.mark.parametrize("inner", ["writer_0", "step_3000000000"])
def test_range_that_is_not_a_step_is_a_scope_of_its_step(
    tmp_path: pathlib.Path, inner: str
) -> None:
    db_path = _write_nsys_export(
        tmp_path / "t.sqlite",
        kernels=[(1, 200, 300, 0, 7, 1)],
        nvtx=[("step_5", 0, 1000, 42), (inner, 100, 900, 42)],
        runtime=[(1, 42, 150, 160)],
    )
    tables = _ingest([db_path], tmp_path / "out")
    assert tables["steps"]["step"].to_list() == [5]
    assert tables["kernels"].select("step", "scope").rows() == [(5, inner)]


@pytest.mark.parametrize("marker", [None, "writer_0"])
def test_trace_without_step_markers_is_all_step_zero(
    tmp_path: pathlib.Path, marker: str | None
) -> None:
    db_path = nsys_fixture.write_sqlite(tmp_path / "t.sqlite")
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        connection.execute("DELETE FROM NVTX_EVENTS")
        if marker is not None:
            connection.execute(
                "INSERT INTO NVTX_EVENTS VALUES (NULL, ?, 0, 100000000)",
                (marker,),
            )
        connection.commit()
    with pytest.warns(RuntimeWarning, match="no NVTX step markers"):
        tables = _ingest([db_path], tmp_path / "out")
    assert tables["steps"]["step"].to_list() == [0]
    for name in ("kernels", "network_ops", "runtime_calls"):
        assert tables[name].height
        assert tables[name]["step"].unique().to_list() == [0]


def test_plots_place_kernels_of_a_trace_without_step_markers(
    tmp_path: pathlib.Path,
) -> None:
    db_path = nsys_fixture.write_sqlite(tmp_path / "t.sqlite")
    with contextlib.closing(sqlite3.connect(db_path)) as connection:
        connection.execute("DELETE FROM NVTX_EVENTS")
        connection.commit()
    with pytest.warns(RuntimeWarning, match="no NVTX step markers"):
        report = cta.analyze(db_path, cache_dir=tmp_path / "cache")
    kernels = viz_context.DataContext(report).frame("kernels")
    assert kernels["idx"].unique().to_list() == [0]
