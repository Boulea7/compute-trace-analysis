"""Tests for the Chakra execution-trace and GOAL schedule adapters.

Covers multi-rank and host Chakra-ET comparisons, exact parity between GOAL
text and its compiled binary form, Chakra-to-GOAL equivalence checks through
the SDK and the CLI, and parsing of storage and data-op nodes.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import polars as pl
import pytest
from typer import testing

import cta
from cta import models
from cta import plugins
from cta.cli import app as cli_app
from tests._fixtures import chakra
from tests._fixtures import goal

cli_runner = testing.CliRunner()


def _summary_by_metric(
    report: models.Report, aspect_name: str
) -> dict[str, dict[str, Any]]:
    """Returns the summary rows of one aspect, keyed by metric name.

    Args:
        report: The comparison report to read.
        aspect_name: The aspect whose summary table is read.

    Returns:
        Each summary row as a dictionary, keyed by its `metric` value.
    """
    summary = report.to_polars(aspect_name)
    return {row["metric"]: row for row in summary.iter_rows(named=True)}


def test_chakra_et_multirank_comparison(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / ".cache"
    balanced_dir = tmp_path / "chakra_balanced"
    straggler_dir = tmp_path / "chakra_straggler"

    chakra.write_run(
        balanced_dir,
        world_size=4,
        compute_us=1000,
        allreduce_bytes=400_000,
        steps=2,
    )
    chakra.write_run(
        straggler_dir,
        world_size=4,
        compute_us=1000,
        allreduce_bytes=1_600_000,
        steps=2,
        straggler_rank=3,
        straggler_factor=2.0,
    )

    report = cta.compare(balanced_dir, straggler_dir, cache_dir=cache_dir)
    assert set(report.aspects) == {
        "critical_path",
        "collectives",
        "rank_skew",
        "traffic_matrix",
    }

    critical_path = _summary_by_metric(report, "critical_path")
    assert critical_path["critical_path_us"]["delta_pct"] > 50.0
    assert critical_path["dag_depth"]["baseline"] == pytest.approx(4.0)
    assert critical_path["dag_depth"]["unit"] == "nodes"

    comm = _summary_by_metric(report, "collectives")
    assert comm["total_comm_mb"]["delta_pct"] == pytest.approx(300.0)

    skew = _summary_by_metric(report, "rank_skew")
    assert skew["compute_skew_ratio"]["baseline"] == pytest.approx(1.0)
    assert skew["compute_skew_ratio"]["candidate"] > 1.5


def test_chakra_host_et_comparison(tmp_path: pathlib.Path) -> None:
    slow_host_et_path = chakra.write_host_trace(
        tmp_path / "chakra_host_a.json", compute_us=600.0, comm_bytes=100_000
    )
    fast_host_et_path = chakra.write_host_trace(
        tmp_path / "chakra_host_b.json", compute_us=300.0, comm_bytes=100_000
    )
    report = cta.compare(
        slow_host_et_path, fast_host_et_path, cache_dir=tmp_path / ".cache"
    )
    critical_path = _summary_by_metric(report, "critical_path")
    assert critical_path["cp_compute_us"]["delta_pct"] == pytest.approx(-50.0)


def test_goal_text_and_mmap_bin_exact_parity_and_algo_diff(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"
    ring_goal = goal.write_allreduce(
        tmp_path / "ring.goal",
        world_size=4,
        compute_ns=500_000,
        allreduce_bytes=400_000,
        algorithm="ring",
    )
    ring_bin = goal.compile_to_bin(ring_goal, tmp_path / "ring.bin")
    direct_goal = goal.write_allreduce(
        tmp_path / "direct.goal",
        world_size=4,
        compute_ns=500_000,
        allreduce_bytes=400_000,
        algorithm="direct",
    )

    # 1. Exact parity between the .goal text and the SPCL .bin binary schedule.
    parity = cta.compare(ring_goal, ring_bin, cache_dir=cache_dir)
    for aspect_name in (
        "critical_path",
        "collectives",
        "rank_skew",
        "traffic_matrix",
    ):
        summary = parity.to_polars(aspect_name)
        for delta_pct in summary["delta_pct"].to_list():
            assert abs(float(delta_pct)) < 1e-9

    # 2. Ring vs direct all-reduce.
    diff = cta.compare(ring_bin, direct_goal, cache_dir=cache_dir)
    traffic = _summary_by_metric(diff, "traffic_matrix")
    # Ring on 4 ranks has 4 directed links; a direct all-to-all has
    # 4 * 3 = 12.
    assert traffic["active_rank_links"]["baseline"] == pytest.approx(4.0)
    assert traffic["active_rank_links"]["candidate"] == pytest.approx(12.0)


def test_chakra_to_goal_equivalence_and_cli(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / ".cache"
    et_dir = tmp_path / "et_run"
    chakra.write_run(
        et_dir, world_size=4, compute_us=1000, allreduce_bytes=400_000, steps=2
    )

    good_goal = goal.write_allreduce(
        tmp_path / "good.goal",
        world_size=4,
        compute_ns=1_000_000,
        allreduce_bytes=400_000,
        steps=2,
        algorithm="ring",
    )
    good_bin = goal.compile_to_bin(good_goal, tmp_path / "good.bin")
    bad_goal = goal.write_allreduce(
        tmp_path / "bad.goal",
        world_size=4,
        compute_ns=1_000_000,
        allreduce_bytes=200_000,
        steps=2,
        algorithm="ring",
    )

    matching = cta.verify_chakra_goal_equivalence(
        et_dir, good_bin, collective_algorithm="ring", cache_dir=cache_dir
    )
    assert matching.equivalent is True
    assert matching.comm_volume_rel_error == pytest.approx(0.0)

    mismatching = cta.verify_chakra_goal_equivalence(
        et_dir, bad_goal, collective_algorithm="ring", cache_dir=cache_dir
    )
    assert mismatching.equivalent is False
    assert mismatching.comm_volume_rel_error == pytest.approx(0.5)

    ok_result = cli_runner.invoke(
        cli_app.app,
        [
            "verify-equivalence",
            str(et_dir),
            str(good_goal),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert ok_result.exit_code == 0

    fail_result = cli_runner.invoke(
        cli_app.app,
        [
            "verify-equivalence",
            str(et_dir),
            str(bad_goal),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert fail_result.exit_code == 2


def test_chakra_storage_and_data_op_nodes(tmp_path: pathlib.Path) -> None:
    from cta.adapters.chakra import reader

    file_read = chakra.NodeSpec(
        id=1,
        name="pread",
        type=chakra.STORAGE_NODE,
        duration_micros=5,
        storage=chakra.StorageSpec(fs_size_bytes=4096),
    )
    block_io = chakra.NodeSpec(
        id=2,
        name="bio",
        type=chakra.STORAGE_NODE,
        duration_micros=1,
        storage=chakra.StorageSpec(block_nr_sectors=8),
    )
    checkpoint = chakra.NodeSpec(
        id=3,
        name="ckpt",
        type=chakra.DATA_OP_NODE,
        duration_micros=7,
        data_deps=(1,),
    )
    et_path = chakra.write_et(
        tmp_path / "t.0.et", [file_read, block_io, checkpoint]
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    artifact = models.TraceArtifact(
        format="chakra", paths=(et_path,), world_size=1
    )
    tables = reader.ChakraAdapter().ingest(artifact, out_dir)
    nodes = pl.read_parquet(tables["nodes"])
    edges = pl.read_parquet(tables["edges"])
    nodes_by_name = {row["name"]: row for row in nodes.iter_rows(named=True)}
    pread = nodes_by_name["pread"]
    assert (pread["op_class"], pread["size_bytes"]) == ("storage", 4096)
    assert nodes_by_name["bio"]["size_bytes"] == 8 * 512
    assert nodes_by_name["ckpt"]["op_class"] == "data_op"
    assert edges.height == 1


def test_self_dependency_does_not_leave_the_graph_unordered(
    tmp_path: pathlib.Path,
) -> None:
    # PyTorch's observer records its process root as its own parent.
    nodes = [
        {"id": 1, "name": "root", "ctrl_deps": 1},
        {"id": 2, "name": "aten::add", "ctrl_deps": 1},
        {"id": 3, "name": "aten::mul", "ctrl_deps": 2},
    ]
    trace = tmp_path / "host_execution_trace.json"
    trace.write_text(
        json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes})
    )
    tables = plugins.ADAPTERS["chakra_host"].ingest(
        models.TraceArtifact(format="chakra_host", paths=(trace,)),
        tmp_path / "out",
    )
    edges = pl.read_parquet(tables["edges"])
    assert edges.select("src_id", "dst_id").rows() == [(1, 2), (2, 3)]


def _tensor(numel: int, itemsize: int = 4) -> list[Any]:
    return [1, 2, 0, numel, itemsize, "cuda:0"]


def _host_node(
    node_id: int, name: str, args: list[Any], outputs: list[Any] | None = None
) -> dict[str, Any]:
    return {
        "id": node_id,
        "name": name,
        "ctrl_deps": 1,
        "inputs": {"values": args},
        "outputs": {"values": outputs or []},
    }


def test_real_pytorch_collectives_are_sized_and_counted_once(
    tmp_path: pathlib.Path,
) -> None:
    # The record shapes PyTorch's observer writes for NCCL and Gloo.
    nodes = [
        _host_node(2, "c10d::allreduce_", [[_tensor(1000)], "<Object>", 0]),
        _host_node(3, "nccl:all_reduce", [_tensor(1000)]),
        _host_node(4, "c10d::broadcast_", [[_tensor(64, 8)], "<Object>", 0]),
        _host_node(5, "nccl:broadcast", [_tensor(64, 8)]),
        _host_node(
            6,
            "c10d::allgather_",
            [[[_tensor(10), _tensor(10)]], [_tensor(10)], "<Object>"],
        ),
        _host_node(7, "nccl:all_gather", [_tensor(10)]),
        # A second backend record with no dispatcher twin stays counted.
        _host_node(8, "nccl:all_reduce", [_tensor(500)]),
        # Tensor ops that merely share a name with a collective.
        _host_node(9, "aten::broadcast_to", [_tensor(1000)]),
        _host_node(10, "aten::index_reduce", [_tensor(1000)]),
    ]
    trace = tmp_path / "host_execution_trace_rank0.json"
    trace.write_text(
        json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes})
    )
    tables = plugins.ADAPTERS["chakra_host"].ingest(
        models.TraceArtifact(
            format="chakra_host", paths=(trace,), world_size=2
        ),
        tmp_path / "out",
    )
    table = pl.read_parquet(tables["nodes"])
    comm = table.filter(pl.col("op_class") == "comm_coll")
    assert comm.select("name", "comm_type", "size_bytes").rows() == [
        ("c10d::allreduce_", "ALL_REDUCE", 4000),
        ("c10d::broadcast_", "BROADCAST", 512),
        ("c10d::allgather_", "ALL_GATHER", 80),
        ("nccl:all_reduce", "ALL_REDUCE", 2000),
    ]
    assert table.filter(pl.col("name").str.starts_with("aten::"))[
        "op_class"
    ].to_list() == ["compute", "compute"]
    traffic = pl.read_parquet(tables["traffic"])
    # Ring with 2 ranks: all-reduce sends B, the others B / 2.
    assert traffic["total_bytes"].to_list() == [4000 + 2000 + 256 + 40]


def test_real_pytorch_point_to_point_is_sized_and_has_a_peer(
    tmp_path: pathlib.Path,
) -> None:
    def _with_schema(node: dict[str, Any], peer: str) -> dict[str, Any]:
        schema = (
            f"c10d::op(Tensor[] tensors, pg.ProcessGroup process_group, "
            f"int {peer}, int tag) -> Work"
        )
        return {**node, "attrs": [{"name": "op_schema", "value": schema}]}

    nodes = [
        _with_schema(
            _host_node(2, "c10d::send", [[_tensor(1000)], "<Object>", 1, 7]),
            "dst",
        ),
        _host_node(3, "gloo:send", [_tensor(1000)]),
        _with_schema(
            _host_node(4, "c10d::recv_", [[_tensor(10)], "<Object>", 1, 9]),
            "src",
        ),
        _host_node(5, "gloo:recv", [_tensor(10)]),
    ]
    trace = tmp_path / "host_execution_trace_rank0.json"
    trace.write_text(
        json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes})
    )
    tables = plugins.ADAPTERS["chakra_host"].ingest(
        models.TraceArtifact(
            format="chakra_host", paths=(trace,), world_size=2
        ),
        tmp_path / "out",
    )
    comm = pl.read_parquet(tables["nodes"]).filter(
        pl.col("op_class").str.starts_with("comm_")
    )
    assert comm.select(
        "name", "size_bytes", "src_rank", "dst_rank", "message_tag"
    ).rows() == [
        ("c10d::send", 4000, 0, 1, 7),
        ("c10d::recv_", 40, 1, 0, 9),
    ]
    traffic = pl.read_parquet(tables["traffic"])
    assert traffic.rows() == [(0, 1, 1, 4000)]
