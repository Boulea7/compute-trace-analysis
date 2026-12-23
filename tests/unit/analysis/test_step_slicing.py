"""Tests for mapping times to steps."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cta.analysis import step_slicing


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
