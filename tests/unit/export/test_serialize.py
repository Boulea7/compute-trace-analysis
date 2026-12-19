"""Tests for strict JSON report output."""

from __future__ import annotations

import math
import pathlib

import orjson
import polars as pl

from cta import models
from cta.analysis import stats
from cta.export import serialize


def test_constant_trials_export_null_effect_size(
    tmp_path: pathlib.Path,
) -> None:
    labels = ["baseline", "candidate"]
    summary = stats.compare_scalar_metrics(
        [("steps", "count", True)],
        labels,
        [{"steps": [1.0, 1.0]}, {"steps": [2.0, 2.0]}],
    )
    report = models.Report(
        mode="pair",
        groups=(
            models.TrialGroup("a", labels[0], ()),
            models.TrialGroup("b", labels[1], ()),
        ),
        aspects={"steps": models.AspectResult("steps", "Steps", summary)},
    )
    paths = serialize.write_json(report, tmp_path)
    exported = orjson.loads(paths["json"].read_bytes())
    row = exported["aspects"]["steps"][0]
    assert row["cohens_d"] is None
    assert row["delta_pct"] == 100.0
    assert row["significant"] is True
    assert math.isinf(summary["cohens_d"][0])


def test_nonfinite_details_and_scalars_leave_the_report_intact() -> None:
    detail = pl.DataFrame(
        {"samples": [[math.inf, -math.inf, math.nan, 0.0]], "label": ["NaN"]}
    )
    scalars = {"base": {"missing": math.nan, "valid": -2.5}}
    aspect = models.AspectResult(
        "timing", "Timing", pl.DataFrame(), {"events": detail}, scalars
    )
    report = models.Report(
        mode="single",
        groups=(models.TrialGroup("g0", "base", ()),),
        aspects={"timing": aspect},
    )
    exported = orjson.loads(serialize.report_to_json(report))
    assert exported["details"]["timing"]["events"] == [
        {"samples": [None, None, None, 0.0], "label": "NaN"}
    ]
    assert exported["scalars"]["timing"]["base"] == {
        "missing": None,
        "valid": -2.5,
    }
    assert math.isnan(scalars["base"]["missing"])
