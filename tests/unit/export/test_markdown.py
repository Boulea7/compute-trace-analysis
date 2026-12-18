"""Tests for Markdown summary tables."""

from __future__ import annotations

import pathlib

import polars as pl

from cta import models


def test_metric_names_and_headings_stay_in_one_cell(
    tmp_path: pathlib.Path,
) -> None:
    summary = pl.DataFrame(
        {
            "metric": [
                "busbw_GBps|nccl|allreduce|1-16MB",
                "conv||relu\r\nend",
                "path\\|name\rnext",
            ],
            "base|run\n1": [123.456, None, 0.0],
        }
    )
    report = models.Report(
        mode="single",
        groups=(models.TrialGroup("g0", "base", ()),),
        aspects={"network": models.AspectResult("network", "Network", summary)},
    )

    paths = report.export(tmp_path, formats=("markdown",))
    lines = paths["markdown"].read_text(encoding="utf-8").splitlines()
    assert lines[-5:] == [
        r"| metric | base\|run 1 |",
        "| --- | --- |",
        r"| busbw_GBps\|nccl\|allreduce\|1-16MB | 123.5 |",
        r"| conv\|\|relu end | - |",
        r"| path\\\|name next | 0 |",
    ]
