"""Kineto traces without GPU work keep their steps and runtime calls."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import polars as pl
import pytest

import cta
from cta import models
from cta import table_schemas
from cta.adapters.kineto import reader


def _event(
    cat: str, name: str, ts: float, dur: float, **args: int
) -> dict[str, Any]:
    return {
        "ph": "X",
        "cat": cat,
        "name": name,
        "pid": 1,
        "tid": 1,
        "ts": ts,
        "dur": dur,
        "args": args,
    }


@pytest.mark.parametrize(
    ("has_steps", "call_steps"), [(True, [0, 1, -1]), (False, [-1, -1, -1])]
)
def test_trace_without_gpu_work_keeps_its_runtime_calls(
    tmp_path: pathlib.Path, has_steps: bool, call_steps: list[int]
) -> None:
    events = [
        _event("cuda_runtime", "cudaMalloc", ts, 5.0, correlation=i)
        for i, ts in enumerate((100.0, 1100.0, 5000.0))
    ]
    if has_steps:
        events += [
            _event("user_annotation", f"ProfilerStep#{i}", i * 1000.0, 500.0)
            for i in range(2)
        ]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events}))
    artifact = models.TraceArtifact(
        format="kineto", paths=(trace,), world_size=1
    )
    written = reader.KinetoAdapter().ingest(artifact, tmp_path / "out")
    tables = {name: pl.read_parquet(path) for name, path in written.items()}
    calls = tables["runtime_calls"]
    assert calls.schema == table_schemas.RUNTIME_CALLS
    assert calls["step"].to_list() == call_steps
    assert calls["correlation"].to_list() == [0, 1, 2]
    assert tables["runtime"].rows() == [("cudaMalloc", 15_000, 3)]
    assert tables["kernels"].is_empty()


def test_runtime_calls_of_an_unmarked_trace_are_all_in_step_zero(
    tmp_path: pathlib.Path,
) -> None:
    events = [
        _event("cuda_runtime", "cudaLaunchKernel", 10.0, 5.0, correlation=1),
        _event("kernel", "gemm", 100.0, 50.0, correlation=1, device=0),
        _event("cuda_runtime", "cudaFree", 900.0, 5.0, correlation=2),
    ]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events}))
    artifact = models.TraceArtifact(format="kineto", paths=(trace,))
    written = reader.KinetoAdapter().ingest(artifact, tmp_path / "out")
    assert pl.read_parquet(written["steps"])["step"].to_list() == [0]
    calls = pl.read_parquet(written["runtime_calls"])
    assert calls["step"].to_list() == [0, 0]


def test_cpu_only_trace_has_steps_and_no_kernels(
    tmp_path: pathlib.Path,
) -> None:
    events = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": f"ProfilerStep#{step}",
            "pid": 1,
            "tid": 1,
            "ts": 1000.0 * step,
            "dur": 500.0 + 100.0 * step,
        }
        for step in range(3)
    ]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events}))

    report = cta.analyze(trace, cache_dir=tmp_path / "cache")

    steps = report.to_polars("latency")
    mean = steps.filter(steps["metric"] == "mean_step_ms")
    assert mean.row(0)[2] == 0.6
    kernels = report.to_polars("kernels")
    total = kernels.filter(kernels["metric"] == "total_kernel_time_ms")
    assert total.height == 0 or total.row(0)[2] == 0.0
