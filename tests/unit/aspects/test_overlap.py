"""Tests for per-device overlap windows."""

import pathlib

import polars as pl
import pytest

import cta
from cta import models
from cta.analysis import step_slicing
from cta.aspects.device import overlap

REAL_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"


def test_only_launched_kernels_extend_the_shared_rank_window() -> None:
    steps = pl.DataFrame(
        {"rank": [0], "step": [1], "start_ns": [100], "end_ns": [200]}
    )
    kernels = pl.DataFrame(
        {
            "rank": [0, 0, 0, 0],
            "device": [0, 0, 1, 1],
            "step": [1, 1, 1, -1],
            "category": ["compute", "comm", "memcpy", "compute"],
            "start_ns": [180, 210, 130, 900],
            "end_ns": [230, 240, 150, 950],
        }
    )
    assert overlap._overlap_per_device(steps, kernels, kernels) == (
        30,
        30,
        20,
        200,
        280,
    )


def test_repeated_step_number_does_not_stretch_the_window() -> None:
    steps = pl.DataFrame(
        {
            "rank": [0, 0, 0, 0],
            "step": [0, 1, 0, 1],
            "start_ns": [100, 200, 1000, 1100],
            "end_ns": [200, 300, 1100, 1200],
        }
    )
    kernels = pl.DataFrame(
        {
            "rank": [0, 0],
            "device": [0, 1],
            "step": [0, 0],
            "category": ["compute", "compute"],
            "start_ns": [150, 1050],
            "end_ns": [250, 1150],
        }
    )
    kept_steps, kept_kernels = step_slicing.slice_steps_and_kernels(
        steps, kernels, models.AnalysisConfig(max_steps=1)
    )
    assert overlap._overlap_per_device(kept_steps, kept_kernels, kernels) == (
        100,
        0,
        0,
        200,
        300,
    )


def test_middle_occurrence_keeps_its_tail_but_not_adjacent_steps() -> None:
    steps = pl.DataFrame(
        {
            "rank": [0, 0, 0],
            "step": [0, 0, 0],
            "start_ns": [500, 100, 300],
            "end_ns": [600, 200, 400],
        }
    )
    kernels = pl.DataFrame(
        {
            "rank": [0, 0, 0],
            "device": [0, 0, 0],
            "step": [0, 0, 0],
            "category": ["compute"] * 3,
            "start_ns": [150, 450, 500],
            "end_ns": [220, 480, 550],
        }
    )
    kept = step_slicing.slice_steps_and_kernels(
        steps, kernels, models.AnalysisConfig(warmup_steps=1, max_steps=1)
    )
    assert overlap._overlap_per_device(*kept, kernels) == (
        30,
        0,
        0,
        150,
        180,
    )


def test_time_spent_on_dropped_kernels_is_not_idle() -> None:
    steps = pl.DataFrame(
        {
            "rank": [0, 0],
            "step": [0, 1],
            "start_ns": [0, 100],
            "end_ns": [100, 200],
        }
    )
    kernels = pl.DataFrame(
        {
            "rank": [0, 0, 0],
            "device": [0, 0, 1],
            "step": [0, 1, 0],
            "category": ["compute", "comm", "compute"],
            "start_ns": [50, 150, 50],
            "end_ns": [170, 220, 130],
        }
    )
    kept = step_slicing.slice_steps_and_kernels(
        steps, kernels, models.AnalysisConfig(warmup_steps=1)
    )
    assert overlap._overlap_per_device(*kept, kernels) == (0, 70, 0, 90, 160)


@pytest.mark.skipif(
    not (REAL_DIR / "l" / "async_ddp" / "trace_rank1.json.gz").is_file(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py l)",
)
def test_real_warmup_backlog_is_neither_counted_nor_idle(
    tmp_path: pathlib.Path,
) -> None:
    report = cta.analyze(
        REAL_DIR / "l" / "async_ddp",
        label="r",
        cache_dir=tmp_path,
        aspects=["overlap"],
        warmup_steps=2,
    )
    metrics = {
        row["metric"]: row["r"]
        for row in report.to_polars("overlap").iter_rows(named=True)
    }
    assert metrics["compute_only_ms"] == pytest.approx(1098.359348)
    assert metrics["gpu_idle_ms"] == pytest.approx(7.109993)
    assert metrics["gpu_busy_pct"] == pytest.approx(99.453393)


@pytest.mark.skipif(
    not (REAL_DIR / "g" / "multigpu_gpumetrics.sqlite").is_file(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py g)",
)
@pytest.mark.parametrize(
    ("warmup", "compute_ms", "idle_ms"),
    [(0, 0.03344, 633.11885), (1, 0.03376, 407.12608)],
)
def test_real_overlap_stops_before_the_second_gpu_repeats_the_step(
    tmp_path: pathlib.Path, warmup: int, compute_ms: float, idle_ms: float
) -> None:
    report = cta.analyze(
        REAL_DIR / "g" / "multigpu_gpumetrics.sqlite",
        label="r",
        cache_dir=tmp_path,
        aspects=["overlap"],
        warmup_steps=warmup,
        max_steps=1,
    )
    metrics = {
        row["metric"]: row["r"]
        for row in report.to_polars("overlap").iter_rows(named=True)
    }
    assert metrics["compute_only_ms"] == pytest.approx(compute_ms)
    assert metrics["gpu_idle_ms"] == pytest.approx(idle_ms)


@pytest.mark.skipif(
    not any((REAL_DIR / "f" / "plain").rglob("*.trace.json.gz")),
    reason="real captures not fetched (python scripts/fetch_real_traces.py f)",
)
@pytest.mark.filterwarnings("ignore:.*no jax.profiler.StepTraceAnnotation")
def test_real_overlap_counts_late_jax_kernels(tmp_path: pathlib.Path) -> None:
    report = cta.analyze(
        REAL_DIR / "f" / "plain",
        label="r",
        cache_dir=tmp_path,
        aspects=["overlap"],
    )
    metrics = {
        row["metric"]: row["r"]
        for row in report.to_polars("overlap").iter_rows(named=True)
    }
    assert metrics["compute_only_ms"] == pytest.approx(1.059553)
    assert metrics["gpu_busy_pct"] == pytest.approx(0.407203)
