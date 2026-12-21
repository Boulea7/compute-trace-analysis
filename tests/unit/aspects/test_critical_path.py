"""Tests of the ``critical_path`` aspect on host execution traces."""

from __future__ import annotations

import pathlib
import shutil
import warnings

import pytest

import cta
from tests._fixtures import chakra

REAL_P2P_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "data_real" / "j" / "p2p"
)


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


def test_a_send_and_its_receive_count_their_bytes_once(
    tmp_path: pathlib.Path,
) -> None:
    trace = tmp_path / "p2p.goal"
    trace.write_text(
        "num_ranks 2\n"
        "rank 0 {\nl1: send 10000000b to 1 tag 1 cpu 0 nic 0\n}\n"
        "rank 1 {\nl1: recv 10000000b from 0 tag 1 cpu 0 nic 0\n}\n",
        encoding="utf-8",
    )
    metrics = _metrics(trace, "critical_path", tmp_path)
    assert metrics["cp_comm_mb"] == 10


def test_shares_are_of_the_whole_critical_path(tmp_path: pathlib.Path) -> None:
    chakra.write_memory_bound_et(tmp_path / "run" / "trace.rank0.et")
    report = cta.analyze(
        tmp_path / "run", aspects=["critical_path"], cache_dir=tmp_path / "c"
    )
    shares = report.aspects["critical_path"].scalars[report.groups[0].label]
    assert shares == pytest.approx(
        {"share_Compute": 0.1, "share_Exposed-Comm": 0.3, "share_Other": 0.6}
    )
    assert report.diagnoses[0].candidate_regime == "Other-Dominated"
    metrics = {
        row["metric"]: row["median"]
        for row in report.to_polars("critical_path").iter_rows(named=True)
    }
    assert metrics["critical_path_us"] == 1000
    assert metrics["cp_other_us"] == 600


def test_a_critical_path_of_zero_has_no_shares(tmp_path: pathlib.Path) -> None:
    trace = tmp_path / "empty.goal"
    trace.write_text("num_ranks 1\nrank 0 {\n}\n", encoding="utf-8")
    report = cta.analyze(
        trace, aspects=["critical_path"], cache_dir=tmp_path / "c"
    )
    assert report.aspects["critical_path"].scalars == {}


def test_real_nccl_sends_count_their_bytes_once(
    tmp_path: pathlib.Path,
) -> None:
    raws = sorted(REAL_P2P_DIR.glob("rank*/raw/host_execution_trace_rank*"))
    if len(raws) != 2:
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py j)"
        )
    trial = tmp_path / "trial"
    trial.mkdir()
    for raw in raws:
        shutil.copy(raw, trial / raw.name)
    metrics = _metrics(trial, "critical_path", tmp_path)
    assert metrics["cp_comm_mb"] == pytest.approx(
        (4 * 16 * 1024 * 1024 + 4) / 1e6
    )
