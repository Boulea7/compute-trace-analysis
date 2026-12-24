"""Tests for step windows and for mapping times to steps."""

from __future__ import annotations

import gc
import pathlib
import weakref

import numpy as np
import polars as pl
import pytest

import cta
from cta import models
from cta import table_schemas
from cta.analysis import step_slicing
from cta.ingest import cache

REAL_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"
REAL_TWO_GPU_CAPTURE = REAL_DIR / "g" / "multigpu_gpumetrics.sqlite"
REAL_ASYNC_DDP_DIR = REAL_DIR / "l" / "async_ddp"


def _steps(*spans: tuple[int, int, int]) -> pl.DataFrame:
    return pl.DataFrame(
        spans,
        schema={"step": pl.Int32, "start_ns": pl.Int64, "end_ns": pl.Int64},
        orient="row",
    )


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        pytest.param(
            [(0, 0, 100), (1, 100, 200)],
            {-1: -1, 0: 0, 99: 0, 100: 1, 200: 1, 201: -1},
            id="back_to_back",
        ),
        pytest.param(
            [(0, 0, 1000), (1, 100, 200), (2, 300, 400)],
            {50: 0, 150: 1, 250: 0, 350: 2, 500: 0, 1001: -1},
            id="siblings_in_an_outer_step",
        ),
        pytest.param(
            [(0, 0, 1000), (1, 100, 500), (2, 200, 300)],
            {250: 2, 400: 1, 600: 0},
            id="three_levels",
        ),
        pytest.param(
            [(0, 0, 300), (1, 100, 1000), (2, 200, 250)],
            {150: 1, 220: 2, 280: 1, 900: 1, 1001: -1},
            id="partial_overlap",
        ),
        pytest.param(
            [(0, 0, 100), (1, 0, 1000)],
            {50: 0, 500: 1},
            id="same_start",
        ),
        pytest.param(
            [(7, 0, 1000), (7, 100, 200), (7, 2000, 2100)],
            {500: 7, 1500: -1, 2050: 7},
            id="repeated_number",
        ),
    ],
)
def test_step_of_returns_the_innermost_open_step(
    spans: list[tuple[int, int, int]], expected: dict[int, int]
) -> None:
    times = np.array(list(expected), dtype=np.int64)
    for ordered in (spans, spans[::-1]):
        found = step_slicing.step_of(times, _steps(*ordered))
        assert found.dtype == np.int32
        assert found.tolist() == list(expected.values())


def test_step_of_matches_a_linear_scan() -> None:
    rng = np.random.default_rng(24)
    for _ in range(50):
        starts = rng.choice(500, 20, replace=False)
        ends = starts + rng.integers(0, 200, 20)
        steps = _steps(*zip(range(20), starts, ends, strict=True))
        times = np.arange(-5, 705, dtype=np.int64)
        expected = [
            max(
                (
                    (start, step)
                    for step, start, end in steps.iter_rows()
                    if start <= time <= end
                ),
                default=(0, -1),
            )[1]
            for time in times.tolist()
        ]
        assert step_slicing.step_of(times, steps).tolist() == expected


def test_step_of_without_steps_or_times() -> None:
    times = np.array([1, 2], dtype=np.int64)
    assert step_slicing.step_of(times, _steps()).tolist() == [-1, -1]
    assert step_slicing.step_of(times[:0], _steps((0, 0, 5))).tolist() == []
    assert step_slicing.step_of(times, None).tolist() == [0, 0]


def _three_steps() -> pl.DataFrame:
    return _steps((0, 0, 100), (1, 100, 200), (2, 200, 300)).with_columns(
        pl.lit(0, dtype=pl.Int32).alias("rank")
    )


def _events(*rows: tuple[int | None, int, int]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"step": pl.Int32, "start_ns": pl.Int64, "end_ns": pl.Int64},
        orient="row",
    ).with_columns(
        pl.lit(0, dtype=pl.Int32).alias("rank"),
        pl.lit(0, dtype=pl.Int32).alias("device"),
    )


@pytest.mark.parametrize(
    ("warmup_steps", "max_steps", "expected"),
    [
        pytest.param(1, None, [120, 220, 310], id="warmup"),
        pytest.param(0, 1, [110], id="limit"),
        pytest.param(1, 1, [120], id="warmup_and_limit"),
        pytest.param(0, 0, [], id="limit_of_zero"),
        pytest.param(0, None, [110, 120, 220, 310], id="all"),
    ],
)
def test_late_kernels_of_dropped_steps_stay_dropped(
    warmup_steps: int, max_steps: int | None, expected: list[int]
) -> None:
    kernels = _events(
        (0, 110, 150), (1, 120, 160), (2, 220, 260), (2, 310, 350)
    )
    _, kept = step_slicing.slice_steps_and_kernels(
        _three_steps(),
        kernels,
        models.AnalysisConfig(warmup_steps=warmup_steps, max_steps=max_steps),
    )
    assert kept["start_ns"].to_list() == expected


@pytest.mark.skipif(
    not (REAL_ASYNC_DDP_DIR / "trace_rank1.json.gz").is_file(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py l)",
)
def test_real_late_work_of_warmup_steps_stays_dropped(
    tmp_path: pathlib.Path,
) -> None:
    report = cta.analyze(
        REAL_ASYNC_DDP_DIR, cache_dir=tmp_path, aspects=["kernels"]
    )
    ((table_paths,),) = report.sources.values()
    config = models.AnalysisConfig(warmup_steps=2)
    steps = cache.read_table(table_paths["steps"])
    kept_steps, _ = step_slicing.slice_steps_and_kernels(
        steps, pl.DataFrame(), config
    )
    window = kept_steps.group_by("rank").agg(
        pl.col("start_ns").min().alias("from_ns")
    )
    for table, late, expected in [
        ("kernels", 1796, 3896),
        ("network_ops", 26, 52),
    ]:
        events = cache.read_table(table_paths[table])
        ran_late = events.filter(pl.col("step") < 2).join(window, on="rank")
        ran_late = ran_late.filter(pl.col("start_ns") >= pl.col("from_ns"))
        assert ran_late.height == late
        _, kept = step_slicing.slice_steps_and_kernels(steps, events, config)
        assert kept.height == expected
        assert sorted(kept["step"].unique()) == [2, 3]


@pytest.mark.parametrize("step", [-1, None, 9])
def test_kernels_without_a_step_are_kept_inside_the_window_only(
    step: int | None,
) -> None:
    kernels = _events((step, 50, 90), (step, 110, 150), (step, 290, 310))
    _, kept = step_slicing.slice_steps_and_kernels(
        _three_steps(), kernels, models.AnalysisConfig(warmup_steps=1)
    )
    assert kept["start_ns"].to_list() == [110]


def test_late_network_calls_of_dropped_steps_stay_dropped() -> None:
    calls = _events((0, 110, 150), (1, 120, 160), (-1, 130, 140))
    ops = pl.concat(
        [pl.DataFrame(schema=table_schemas.NETWORK_OPS), calls],
        how="diagonal",
    )
    kept = step_slicing.slice_network_ops(
        _three_steps(), ops, models.AnalysisConfig(warmup_steps=1)
    )
    assert kept["start_ns"].to_list() == [120, 130]


def test_session_keeps_sliced_frames_alive_so_ids_stay_unique() -> None:
    steps, kernels = _three_steps(), _events((1, 120, 160))
    kernels_ref = weakref.ref(kernels)
    config = models.AnalysisConfig(warmup_steps=1)
    with cache.table_session():
        step_slicing.slice_steps_and_kernels(steps, kernels, config)
        del kernels
        gc.collect()
        assert kernels_ref() is not None


def test_session_computes_a_slice_once_per_config() -> None:
    steps, kernels = _three_steps(), _events((0, 10, 20), (1, 120, 160))
    warmup = models.AnalysisConfig(warmup_steps=1)
    with cache.table_session():
        first = step_slicing.slice_steps_and_kernels(steps, kernels, warmup)
        again = step_slicing.slice_steps_and_kernels(steps, kernels, warmup)
        limited = step_slicing.slice_steps_and_kernels(
            steps, kernels, models.AnalysisConfig(max_steps=1)
        )
    assert again is first
    assert limited[1]["start_ns"].to_list() == [10]


def _two_loops() -> pl.DataFrame:
    return _steps(
        (0, 0, 100), (1, 100, 200), (0, 1000, 1100), (1, 1100, 1200)
    ).with_columns(
        pl.lit(0, dtype=pl.Int32).alias("rank"),
        pl.Series("idx", [0, 1, 2, 3], dtype=pl.Int32),
    )


def test_events_get_the_latest_started_row_of_their_step_number() -> None:
    events = _events(
        (1, 1150, 1160),
        (0, 1000, 1010),
        (0, 999, 1005),
        (0, -5, 5),
        (7, 50, 60),
        (-1, 50, 60),
        (None, 50, 60),
    )
    matched = step_slicing.with_step_column(events, _two_loops(), "idx")
    assert matched["idx"].to_list() == [3, 2, 0, 0, None, None, None]
    assert matched.drop("idx").equals(events)


def test_a_known_launch_decides_the_row_of_a_late_event() -> None:
    events = _events((0, 1050, 1060), (0, 1050, 1060)).with_columns(
        pl.Series("launch_ns", [90, -1])
    )
    matched = step_slicing.with_step_column(events, _two_loops(), "idx")
    assert matched["idx"].to_list() == [0, 2]


@pytest.mark.parametrize(
    ("warmup_steps", "max_steps", "expected"),
    [
        pytest.param(1, None, [110, 1010, 1110], id="warmup"),
        pytest.param(0, 1, [10], id="limit"),
        pytest.param(2, 1, [1010], id="second_loop"),
    ],
)
def test_slicing_separates_loops_that_repeat_step_numbers(
    warmup_steps: int, max_steps: int | None, expected: list[int]
) -> None:
    kernels = _events(
        (0, 10, 20), (1, 110, 120), (0, 1010, 1020), (1, 1110, 1120)
    )
    _, kept = step_slicing.slice_steps_and_kernels(
        _two_loops(),
        kernels,
        models.AnalysisConfig(warmup_steps=warmup_steps, max_steps=max_steps),
    )
    assert kept["start_ns"].to_list() == expected


@pytest.mark.parametrize(
    ("warmup_steps", "max_steps", "kept_steps", "kept_kernels"),
    [
        pytest.param(0, 1, [0, 90], [100, 700], id="limit"),
        pytest.param(1, None, [800, 850], [820, 870], id="warmup"),
        pytest.param(1, 1, [800, 850], [820, 870], id="warmup_and_limit"),
    ],
)
def test_rows_of_one_number_that_overlap_are_one_step(
    warmup_steps: int,
    max_steps: int | None,
    kept_steps: list[int],
    kept_kernels: list[int],
) -> None:
    steps = _steps(
        (0, 0, 800), (0, 90, 590), (1, 800, 900), (1, 850, 950)
    ).with_columns(pl.lit(0, dtype=pl.Int32).alias("rank"))
    kernels = _events(
        (0, 100, 110), (0, 700, 710), (1, 820, 830), (1, 870, 880)
    )
    steps, kernels = step_slicing.slice_steps_and_kernels(
        steps,
        kernels,
        models.AnalysisConfig(warmup_steps=warmup_steps, max_steps=max_steps),
    )
    assert steps["start_ns"].to_list() == kept_steps
    assert kernels["start_ns"].to_list() == kept_kernels


@pytest.mark.skipif(
    not REAL_TWO_GPU_CAPTURE.is_file(),
    reason="real captures not fetched (python scripts/fetch_real_traces.py g)",
)
def test_real_slices_keep_only_the_kernels_of_the_kept_loop(
    tmp_path: pathlib.Path,
) -> None:
    report = cta.analyze(
        REAL_TWO_GPU_CAPTURE, cache_dir=tmp_path, aspects=["kernels"]
    )
    ((table_paths,),) = report.sources.values()
    steps, kernels, _ = step_slicing.pick_timeline_tables(table_paths)
    launches = {}
    for warmup_steps, max_steps in [(0, 1), (0, 2), (1, 1), (1, None)]:
        config = models.AnalysisConfig(
            warmup_steps=warmup_steps, max_steps=max_steps
        )
        _, kept = step_slicing.slice_steps_and_kernels(steps, kernels, config)
        launches[warmup_steps, max_steps] = (
            kept.filter(pl.col("step") >= 0)
            .group_by("device")
            .len()
            .sort("device")
            .rows()
        )
    assert launches == {
        (0, 1): [(0, 16)],
        (0, 2): [(0, 30)],
        (1, 1): [(0, 14)],
        (1, None): [(0, 266), (1, 282)],
    }
