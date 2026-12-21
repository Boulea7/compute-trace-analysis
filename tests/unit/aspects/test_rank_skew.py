"""Tests of the ``rank_skew`` aspect on host execution traces."""

from __future__ import annotations

import pathlib

import cta
from tests._fixtures import chakra


def test_rank_skew_leaves_out_compute_time_without_durations(
    tmp_path: pathlib.Path,
) -> None:
    chakra.write_observer_trace(
        tmp_path / "run" / "host_execution_trace.json", op_times=False
    )
    report = cta.analyze(
        tmp_path / "run", aspects=["rank_skew"], cache_dir=tmp_path / "cache"
    )
    assert set(report.to_polars("rank_skew")["metric"]) == {
        "world_size",
        "max_rank_comm_mb",
        "comm_jains_fairness",
    }
