"""Tests of the ``critical_path`` aspect on host execution traces."""

from __future__ import annotations

import pathlib
import warnings

import cta
from tests._fixtures import chakra


def _metrics(
    trace_dir: pathlib.Path, aspect: str, tmp_path: pathlib.Path
) -> dict[str, float]:
    report = cta.analyze(
        trace_dir, aspects=[aspect], cache_dir=tmp_path / "cache"
    )
    return {
        row["metric"]: row["median"]
        for row in report.to_polars(aspect).iter_rows(named=True)
    }


def test_the_critical_path_of_a_host_trace_is_its_busy_time(
    tmp_path: pathlib.Path,
) -> None:
    chakra.write_observer_trace(tmp_path / "run" / "host_execution_trace.json")
    metrics = _metrics(tmp_path / "run", "critical_path", tmp_path)
    assert metrics["critical_path_us"] == 190
    assert (metrics["dag_depth"], metrics["num_nodes"]) == (6, 6)


def test_a_slower_host_trace_has_a_longer_critical_path(
    tmp_path: pathlib.Path,
) -> None:
    for name, scale in (("fast", 1.0), ("slow", 2.0)):
        chakra.write_observer_trace(
            tmp_path / name / "host_execution_trace.json", scale=scale
        )
    report = cta.compare(
        tmp_path / "fast",
        tmp_path / "slow",
        aspects=["critical_path"],
        cache_dir=tmp_path / "cache",
    )
    rows = {
        row["metric"]: row
        for row in report.to_polars("critical_path").iter_rows(named=True)
    }
    assert rows["critical_path_us"]["delta_pct"] == 100
    assert rows["dag_depth"]["delta_pct"] == 0


def test_a_host_trace_without_durations_gives_only_size_and_depth(
    tmp_path: pathlib.Path,
) -> None:
    chakra.write_observer_trace(
        tmp_path / "run" / "host_execution_trace.json", op_times=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = _metrics(tmp_path / "run", "critical_path", tmp_path)
    assert metrics == {"dag_depth": 6, "num_nodes": 6, "num_edges": 5}
