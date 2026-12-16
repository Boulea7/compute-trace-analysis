"""Plots of host/device and device/device memory copy bandwidth."""

from __future__ import annotations

from typing import Any

import polars as pl

from cta.analysis import copies as copies_by_name
from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz.kinds import chart_helpers

_ORDER = copies_by_name.DIRECTION_NAMES


def direction_of(name: str) -> str:
    """Names the direction of a copy from its kernel name."""
    return copies_by_name.direction_of(name)


def _copies(ctx: context.DataContext, options: dict[str, Any]) -> pl.DataFrame:
    """Reads the copy rows of ``kernels`` with a ``direction`` column."""
    kernels = ctx.frame("kernels", options)
    copies = kernels.filter(pl.col("category") == "memcpy")
    if copies.is_empty():
        raise registry.NotApplicableError("the trace has no memory copies")
    names = copies["name"].unique().to_list()
    directions = {name: direction_of(name) for name in names}
    copies = copies.with_columns(
        pl.col("name")
        .replace_strict(directions, return_dtype=pl.String)
        .alias("direction")
    )
    if options["direction"]:
        copies = copies.filter(pl.col("direction") == options["direction"])
        if copies.is_empty():
            raise registry.NotApplicableError(
                f"no copies in direction {options['direction']}"
            )
    return copies


def _series(copies: pl.DataFrame, by: str) -> list[tuple[str, pl.DataFrame]]:
    """Splits the copies into one series per label, or label and rank."""
    keys = ["label", "rank"] if by == "rank" and "rank" in copies else ["label"]
    return [
        (" / ".join(str(part) for part in key), rows)
        for key, rows in copies.group_by(keys, maintain_order=True)
    ]


@registry.register_plot(
    "memcpy_bandwidth",
    group="overview",
    title="Copy bandwidth, time or volume by direction",
    needs="kernels table with memory copies",
    aliases=("copy_bandwidth", "memcpy"),
    options={
        "direction": registry.Opt(
            "str",
            "",
            "Only this direction: H2D, D2H, D2D, P2P, H2H or memset.",
        ),
        "by": registry.Opt(
            "str",
            "label",
            "One series per group label, or per label and rank.",
            ("label", "rank"),
        ),
        "metric": registry.Opt(
            "str",
            "bandwidth",
            "GB/s over the copies, total time, total volume, or call count.",
            ("bandwidth", "time_ms", "megabytes", "calls"),
        ),
    },
)
def memcpy_bandwidth(
    ctx: context.DataContext, options: dict[str, Any]
) -> ir.Chart:
    """Plots what copies achieve in each direction."""
    copies = _copies(ctx, options)
    metric = options["metric"]
    if metric == "bandwidth":
        copies = copies.filter(pl.col("bytes") > 0)
        if copies.is_empty():
            raise registry.NotApplicableError("no copy records its size")
    directions = [
        d for d in _ORDER if d in copies["direction"].unique().to_list()
    ]
    traces = []
    for index, (name, rows) in enumerate(_series(copies, options["by"])):
        totals = rows.group_by("direction").agg(
            pl.col("bytes").sum(),
            pl.col("duration_ns").sum(),
            pl.len().alias("calls"),
        )
        value = {
            "bandwidth": pl.col("bytes") / pl.col("duration_ns"),
            "time_ms": pl.col("duration_ns") / 1e6,
            "megabytes": pl.col("bytes") / 1e6,
            "calls": pl.col("calls"),
        }[metric]
        by_direction = dict(
            totals.select("direction", value.alias("value")).iter_rows()
        )
        traces.append(
            ir.Trace(
                "bar",
                x=directions,
                y=[by_direction.get(d, float("nan")) for d in directions],
                name=name,
                style={"ci": index},
                meta={"label": name.split(" / ")[0]},
            )
        )
    unit = {
        "bandwidth": "GB/s",
        "time_ms": "ms",
        "megabytes": "MB",
        "calls": "calls",
    }[metric]
    return chart_helpers.single(
        "Copies by direction",
        ir.Panel(traces=traces, xlabel="direction", ylabel=unit),
    )
