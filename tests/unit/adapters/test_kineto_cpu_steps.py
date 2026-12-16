"""CPU-only Kineto traces keep their ``ProfilerStep#N`` ranges."""

from __future__ import annotations

import json
import pathlib

import cta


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
