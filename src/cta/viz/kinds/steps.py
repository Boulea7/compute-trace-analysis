"""Per-step plot kinds: step-time trace with drift/outliers and comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz import theme
from cta.viz.kinds import chart_helpers


@registry.register_plot(
    "step_trace",
    group="steps",
    title="Step time over steps (trend and outliers)",
    needs="steps table",
    options={
        "rolling": registry.Opt(
            "int", 5, "Rolling-median window in steps (0 = off)."
        ),
        "outliers": registry.Opt(
            "float", 3.5, "Mark steps above median + k robust sigmas (0 = off)."
        ),
        "trend": registry.Opt(
            "bool",
            True,
            "Fit and draw a Theil-Sen trend with its Kendall p-value.",
        ),
        "yscale": registry.Opt(
            "str",
            "auto",
            "linear, log, or auto (log when the slowest step is >30x the"
            " median).",
            ("auto", "linear", "log"),
        ),
    },
)
def step_trace(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots step duration against step index, one line per trial and rank."""
    steps = ctx.frame("steps", options)
    labels = chart_helpers.unique_in_order(steps, "label")
    traces: list[ir.Trace] = []
    notes = []
    for color_index, label in enumerate(labels):
        group_steps = steps.filter(pl.col("label") == label)
        has_trials = group_steps["trial"].n_unique() > 1
        has_ranks = group_steps["rank"].n_unique() > 1
        is_crowded = len(labels) > 1 or has_ranks or has_trials
        trial_ranks = sorted(
            set(
                zip(
                    group_steps["trial"].to_list(),
                    group_steps["rank"].to_list(),
                    strict=True,
                )
            )
        )
        for trial, rank in trial_ranks:
            series_steps = group_steps.filter(
                (pl.col("rank") == rank) & (pl.col("trial") == trial)
            ).sort("start_ns")
            name = (
                label
                + (f" #{trial}" if has_trials else "")
                + (f" r{rank}" if has_ranks else "")
            )
            series_traces, note = _step_series_traces(
                series_steps,
                name,
                color_index,
                {"label": label, "rank": int(rank), "trial": int(trial)},
                options,
                has_rolling_legend=is_crowded,
            )
            traces.extend(series_traces)
            if note:
                notes.append(note)
    durations_ms = steps["duration_ms"].to_numpy()
    slowest_to_median = float(durations_ms.max()) / max(
        float(np.median(durations_ms)), 1e-12
    )
    is_log = options["yscale"] == "log" or (
        options["yscale"] == "auto" and slowest_to_median > 30
    )
    return chart_helpers.single(
        "Step time over steps",
        ir.Panel(
            traces=traces,
            xlabel="step (after warm-up slicing)",
            ylabel="step time (ms)",
            xkind="step",
            yscale="log" if is_log else "linear",
        ),
        notes="; ".join(notes),
    )


def _step_series_traces(
    series_steps: pl.DataFrame,
    name: str,
    color_index: int,
    meta: dict[str, Any],
    options: dict[str, Any],
    *,
    has_rolling_legend: bool,
) -> tuple[list[ir.Trace], str | None]:
    """Builds the traces of one trial and rank of the step-time trace."""
    x = series_steps["idx"].to_numpy().astype(float)
    y = series_steps["duration_ms"].to_numpy()
    traces = [
        ir.Trace(
            "line",
            x=x.tolist(),
            y=y.tolist(),
            name=name,
            style={
                "ci": color_index,
                "alpha": 0.45 if options["rolling"] else 1.0,
                "width": 1.0,
                "marker": "o",
            },
            meta=meta,
        )
    ]
    if options["rolling"] > 1 and len(y) > 2:
        smoothed = chart_helpers.rolling_median(y, int(options["rolling"]))
        traces.append(
            ir.Trace(
                "line",
                x=x.tolist(),
                y=smoothed.tolist(),
                name=f"{name} rolling median",
                style={
                    "ci": color_index,
                    "width": 2.0,
                    "nolegend": not has_rolling_legend,
                },
                meta=meta,
            )
        )
    if options["outliers"]:
        sigma = chart_helpers.mad_sigma(y)
        is_outlier = (
            y > np.median(y) + options["outliers"] * sigma
            if sigma > 0
            else np.zeros(len(y), bool)
        )
        if is_outlier.any():
            traces.append(
                ir.Trace(
                    "scatter",
                    x=x[is_outlier].tolist(),
                    y=y[is_outlier].tolist(),
                    name=f"{name} outliers",
                    color=theme.BAD,
                    style={"s": 36, "nolegend": True},
                    meta=meta,
                )
            )
    note = None
    fit = chart_helpers.trend(x, y) if options["trend"] else None
    if fit:
        slope, intercept, p_value = fit
        traces.append(
            ir.Trace(
                "line",
                x=[float(x.min()), float(x.max())],
                y=[intercept + slope * x.min(), intercept + slope * x.max()],
                color=theme.NEUTRAL,
                name=f"{name} trend {slope:+.3g} ms/step (p={p_value:.2g})",
                style={"dash": "--", "width": 1.2},
                meta=meta,
            )
        )
        fitted_change_ms = abs(slope) * max(1.0, x.max() - x.min())
        if p_value < 0.05 and fitted_change_ms > 0.02 * np.median(y):
            note = (
                f"{name}: step time drifts {slope:+.3g} ms/step"
                f" (Kendall p={p_value:.2g})"
            )
    return traces, note


@registry.register_plot(
    "step_compare",
    group="compare",
    title="Paired step-time distributions",
    needs="steps table; best with 2+ groups",
)
def step_compare(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots a box of step times per group."""
    steps = ctx.frame("steps", options)
    labels = chart_helpers.unique_in_order(steps, "label")
    baseline_ms = steps.filter(pl.col("label") == labels[0])["duration_ms"]
    baseline_median_ms = float(np.median(baseline_ms.to_numpy()))
    traces = []
    for i, label in enumerate(labels):
        durations_ms = steps.filter(pl.col("label") == label)[
            "duration_ms"
        ].to_numpy()
        change = ""
        if i and baseline_median_ms:
            change_pct = (
                100
                * (np.median(durations_ms) - baseline_median_ms)
                / baseline_median_ms
            )
            change = f" ({change_pct:+.1f}%)"
        traces.append(
            ir.Trace(
                "box",
                y=durations_ms.tolist(),
                name=f"{label}{change}",
                style={"ci": i},
                meta={"label": label},
            )
        )
    return chart_helpers.single(
        "Step-time distributions",
        ir.Panel(traces=traces, ylabel="step time (ms)", legend=False),
    )
