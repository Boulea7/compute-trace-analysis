"""Timeline plot kinds: GPU Gantt chart and compute/comm busy fraction."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import polars as pl

from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz.kinds import chart_helpers


def _lane_expr(kernels: pl.DataFrame) -> pl.Expr:
    """Returns the expression naming each kernel's rank/device/stream lane."""
    base = pl.format(
        "r{}/gpu{}/s{}", pl.col("rank"), pl.col("device"), pl.col("stream")
    )
    if kernels["trial"].n_unique() > 1:
        return (pl.format("t{}/", pl.col("trial")) + base).alias("lane")
    return base.alias("lane")


@registry.register_plot(
    "timeline",
    group="timeline",
    title="GPU timeline (Gantt)",
    needs="kernels table (nsys, kineto or jax)",
    options={
        "by": registry.Opt(
            "str",
            "category",
            "What colours the bars.",
            ("category", "op_family", "name", "scope", "step"),
        ),
        "max_events": registry.Opt(
            "int",
            20000,
            "Cap on drawn kernels; the earliest steps are kept and the chart"
            " says so.",
        ),
        "max_lanes": registry.Opt(
            "int", 40, "Cap on rank/device/stream rows (the busiest are kept)."
        ),
    },
)
def timeline(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots kernels as bars on rank/device/stream lanes."""
    kernels = ctx.frame("kernels", options)
    notes = []
    if not options.get("steps"):
        last_step = cast(int | None, kernels["idx"].drop_nulls().max())
        n_steps = int(last_step or 0) + 1
        if n_steps >= 5:
            kernels = ctx.frame("kernels", {**options, "steps": (1, 4)})
            notes.append(
                f"showing steps 1-3 of {n_steps} (pass steps=a:b for another"
                " window)"
            )
    color_column = options["by"]
    color_values = sorted(
        str(value) for value in kernels[color_column].unique().to_list()
    )
    color_index_by_value = {value: i for i, value in enumerate(color_values)}
    lane = _lane_expr(kernels)
    panels = []
    labels = chart_helpers.unique_in_order(kernels, "label")
    for panel_index, label in enumerate(labels):
        group_kernels = kernels.filter(pl.col("label") == label).with_columns(
            lane
        )
        if group_kernels.height > options["max_events"]:
            group_kernels = group_kernels.sort("t_ms").head(
                options["max_events"]
            )
            notes.append(
                f"{label}: showing the first {group_kernels.height} kernels"
                f" (max_events={options['max_events']})"
            )
        busiest_lanes = (
            group_kernels.group_by("lane")
            .agg(pl.col("duration_ms").sum().alias("busy_ms"))
            .sort("busy_ms", descending=True)
            .head(int(options["max_lanes"]))["lane"]
            .to_list()
        )
        lanes = sorted(busiest_lanes)
        group_kernels = group_kernels.filter(pl.col("lane").is_in(lanes))
        traces = []
        for value in color_values:
            value_kernels = group_kernels.filter(
                pl.col(color_column).cast(pl.String) == value
            )
            if value_kernels.is_empty():
                continue
            hover_texts = [
                f"{name} ({duration_ms:.3f} ms)"
                for name, duration_ms in zip(
                    value_kernels["name"].to_list(),
                    value_kernels["duration_ms"].to_list(),
                    strict=True,
                )
            ]
            traces.append(
                ir.Trace(
                    "segment",
                    x=value_kernels["t_ms"].to_list(),
                    x1=value_kernels["end_ms"].to_list(),
                    y=value_kernels["lane"].to_list(),
                    name=value,
                    text=hover_texts,
                    style={
                        "ci": color_index_by_value[value],
                        "lanes": lanes,
                        "nolegend": panel_index > 0,
                        "width": 5,
                    },
                    meta={"label": label},
                )
            )
        panels.append(
            ir.Panel(
                traces=traces,
                title=label,
                xlabel="time since rank's first step (ms)",
                ylabel="",
                xkind="time",
                legend=panel_index == 0,
            )
        )
    return chart_helpers.grid(
        "GPU timeline", panels, max_cols=1, notes="; ".join(notes)
    )


@registry.register_plot(
    "overlap_timeline",
    group="timeline",
    title="Compute vs communication busy fraction over time",
    needs="kernels table",
    options={"bins": registry.Opt("int", 120, "Time bins.")},
)
def overlap_timeline(
    ctx: context.DataContext, options: dict[str, Any]
) -> ir.Chart:
    """Plots compute and comm/memcpy GPU busy fraction over time."""
    kernels = ctx.frame("kernels", options)
    panels = []
    for label in chart_helpers.unique_in_order(kernels, "label"):
        group_kernels = kernels.filter(pl.col("label") == label)
        end_ms = float(cast(float, group_kernels["end_ms"].max()))
        n_bins = int(options["bins"])
        bin_edges = np.linspace(0.0, max(end_ms, 1e-9), n_bins + 1)
        bin_width_ms = bin_edges[1] - bin_edges[0]
        n_devices = max(
            1,
            group_kernels.select(pl.struct("rank", "device").n_unique()).item(),
        )
        kernels_per_kind = (
            (
                "compute",
                group_kernels.filter(pl.col("category") == "compute"),
            ),
            (
                "comm / memcpy",
                group_kernels.filter(pl.col("category") != "compute"),
            ),
        )
        traces = []
        for kind_index, (name, kind_kernels) in enumerate(kernels_per_kind):
            busy_ms = _busy_ms_per_bin(
                kind_kernels["t_ms"].to_numpy(),
                kind_kernels["end_ms"].to_numpy(),
                bin_edges,
            )
            busy_fraction = busy_ms / (bin_width_ms * n_devices)
            traces.append(
                ir.Trace(
                    "step",
                    x=bin_edges[:-1].tolist(),
                    y=np.minimum(busy_fraction, 1.0).tolist(),
                    name=name,
                    style={"ci": kind_index * 2},
                    meta={"label": label},
                )
            )
        panels.append(
            ir.Panel(
                traces=traces,
                title=label,
                xlabel="time since first step (ms)",
                ylabel="busy fraction",
            )
        )
    return chart_helpers.grid(
        "Compute / communication busy fraction", panels, max_cols=1
    )


def _busy_ms_per_bin(
    start_ms: np.ndarray, end_ms: np.ndarray, bin_edges: np.ndarray
) -> np.ndarray:
    """Sums the kernel time (ms) that falls into each time bin."""
    n_bins = len(bin_edges) - 1
    busy_ms = np.zeros(n_bins)
    if len(start_ms) == 0:
        return busy_ms
    first_bin = np.clip(
        np.searchsorted(bin_edges, start_ms, side="right") - 1, 0, n_bins - 1
    )
    last_bin = np.clip(
        np.searchsorted(bin_edges, end_ms, side="left") - 1, 0, n_bins - 1
    )
    in_one_bin = first_bin == last_bin
    np.add.at(busy_ms, first_bin[in_one_bin], (end_ms - start_ms)[in_one_bin])
    for i in np.flatnonzero(~in_one_bin):
        for bin_index in range(first_bin[i], last_bin[i] + 1):
            overlap_start = max(start_ms[i], bin_edges[bin_index])
            overlap_end = min(end_ms[i], bin_edges[bin_index + 1])
            busy_ms[bin_index] += max(0.0, overlap_end - overlap_start)
    return busy_ms
