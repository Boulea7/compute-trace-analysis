"""Tests of the host execution trace adapter (``ChakraHostAdapter``)."""

from __future__ import annotations

import pathlib

import polars as pl

from cta import models
from cta.adapters.chakra import reader
from tests._fixtures import chakra


def _ingest(
    path: pathlib.Path, tmp_path: pathlib.Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    artifact = models.TraceArtifact(
        format="chakra_host", paths=(path,), world_size=1
    )
    tables = reader.ChakraHostAdapter().ingest(artifact, tmp_path / "tables")
    return pl.read_parquet(tables["nodes"]), pl.read_parquet(tables["edges"])


def test_observer_ops_get_their_own_kineto_time(
    tmp_path: pathlib.Path,
) -> None:
    trace = chakra.write_observer_trace(tmp_path / "host_execution_trace.json")
    nodes, _ = _ingest(trace, tmp_path)
    assert dict(zip(nodes["name"], nodes["duration_ns"], strict=True)) == {
        "aten::linear": 50_000,
        "aten::t": 30_000,
        "aten::addmm": 20_000,
        "aten::relu": 50_000,
        "autograd_scope": 0,
        "aten::mm": 40_000,
    }


def test_observer_ops_are_chained_in_start_order(
    tmp_path: pathlib.Path,
) -> None:
    trace = chakra.write_observer_trace(tmp_path / "host_execution_trace.json")
    _, edges = _ingest(trace, tmp_path)
    pairs = list(zip(edges["src_id"], edges["dst_id"], strict=True))
    assert pairs == [(3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]
    assert set(edges["dep_kind"]) == {"ctrl"}


def test_observer_trace_without_op_times_has_no_durations(
    tmp_path: pathlib.Path,
) -> None:
    trace = chakra.write_observer_trace(
        tmp_path / "host_execution_trace.json", op_times=False
    )
    nodes, edges = _ingest(trace, tmp_path)
    assert nodes.height == nodes["duration_ns"].null_count() == 6
    assert edges.height == 5


def test_a_host_trace_with_durations_keeps_its_dependencies(
    tmp_path: pathlib.Path,
) -> None:
    trace = chakra.write_host_trace(tmp_path / "chakra_host.json", steps=2)
    nodes, edges = _ingest(trace, tmp_path)
    pairs = list(zip(edges["src_id"], edges["dst_id"], strict=True))
    assert pairs == [(1, 2), (2, 3), (3, 4)]
    assert nodes["duration_ns"].to_list() == [500_000, 200_000] * 2
