"""Tests for per-device overlap windows."""

import polars as pl

from cta.aspects.device import overlap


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
    assert overlap._overlap_per_device(steps, kernels) == (30, 30, 20, 200, 280)
