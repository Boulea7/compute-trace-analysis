"""Overview plot kinds: execution breakdown and metric scaling."""

from __future__ import annotations

from typing import Any

import polars as pl

from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz.kinds import chart_helpers

# Legend name and summary metric of each stacked series of `breakdown`.
_TIMELINE_OVERLAP_SERIES = (
    ("Compute only", "compute_only_ms"),
    ("Overlapped comm", "overlapped_comm_ms"),
    ("Exposed comm", "exposed_comm_ms"),
    ("GPU idle", "gpu_idle_ms"),
)

_CRITICAL_PATH_SERIES = (
    ("CP compute", "cp_compute_us"),
    ("CP exposed comm", "cp_exposed_comm_us"),
    ("CP other", "cp_other_us"),
)

# Summary metrics tried, in order, when no metric is requested for `scaling`.
_PREFERRED_METRICS = (
    "mean_step_ms",
    "critical_path_us",
    "throughput_per_s",
    "energy_per_query_mj",
    "total_energy_j",
)


@registry.register_plot(
    "breakdown",
    group="overview",
    title="Timeline execution breakdown",
    exported=True,
    needs="aspect overlap or critical_path",
)
def breakdown(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots stacked compute, overlapped comm, exposed comm and idle time.

    Uses the overlap aspect, or else the critical-path composition
    from critical_path.

    Args:
        ctx: Data access for the report being plotted.
        options: Resolved options of this kind.

    Returns:
        A one-panel chart with one stacked bar per group.

    Raises:
        NotApplicableError: Neither aspect is in the report.
    """
    del options
    series: tuple[tuple[str, str], ...]
    if ctx.has_aspect("overlap"):
        aspect, series = "overlap", _TIMELINE_OVERLAP_SERIES
        ylabel, title = "Time (ms)", "Timeline execution breakdown"
    elif ctx.has_aspect("critical_path"):
        aspect, series = "critical_path", _CRITICAL_PATH_SERIES
        ylabel, title = "Critical-path time (us)", "Critical-path composition"
    else:
        raise registry.NotApplicableError(
            "Breakdown plot requires 'overlap' or 'critical_path' aspect"
        )
    labels = ctx.labels
    traces = []
    for i, (series_name, metric) in enumerate(series):
        value_by_label = ctx.metric(aspect, metric)
        traces.append(
            ir.Trace(
                "bar",
                x=labels,
                y=[value_by_label.get(label, 0.0) for label in labels],
                name=series_name,
                style={"ci": i},
            )
        )
    return chart_helpers.single(
        title, ir.Panel(traces=traces, ylabel=ylabel, stacked=True)
    )


def _find_metric(
    ctx: context.DataContext, metric: str | None
) -> tuple[str, str, str]:
    """Finds the aspect and unit of a summary metric."""
    report = ctx.require_report()
    candidates = [metric] if metric else list(_PREFERRED_METRICS)
    for candidate in candidates:
        for aspect_name, aspect in report.aspects.items():
            if (
                not aspect.summary.is_empty()
                and candidate in aspect.summary["metric"].to_list()
            ):
                unit = aspect.summary.filter(pl.col("metric") == candidate)[
                    "unit"
                ][0]
                return aspect_name, candidate, str(unit)
    if metric:
        raise registry.NotApplicableError(
            f"metric '{metric}' not found in any aspect summary"
        )
    first_with_summary = next(
        (
            aspect
            for aspect in report.aspects.values()
            if not aspect.summary.is_empty()
        ),
        None,
    )
    if first_with_summary is None:
        raise registry.NotApplicableError("No summary metrics available")
    return (
        first_with_summary.name,
        str(first_with_summary.summary["metric"][0]),
        str(first_with_summary.summary["unit"][0]),
    )


@registry.register_plot(
    "scaling",
    group="sweep",
    title="Metric across groups",
    exported=True,
    options={"metric": registry.Opt("str", None, "Summary metric name.")},
)
def scaling(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots one summary metric across the groups.

    A bar for one group, a line for several.

    Args:
        ctx: Data access for the report being plotted.
        options: Resolved options of this kind.

    Returns:
        A one-panel chart.

    Raises:
        NotApplicableError: The metric cannot be found.
    """
    aspect, metric, unit = _find_metric(ctx, options.get("metric"))
    value_by_label = ctx.metric(aspect, metric)
    values = [value_by_label.get(label, 0.0) for label in ctx.labels]
    is_single_group = len(values) == 1
    trace = ir.Trace(
        "bar" if is_single_group else "line",
        x=ctx.labels,
        y=values,
        name=metric,
        style={"ci": 0, "marker": "o", "nolegend": True},
    )
    if is_single_group:
        title = f"Metric summary: {metric}"
    else:
        title = f"Scaling comparison: {metric}"
    return chart_helpers.single(
        title,
        ir.Panel(
            traces=[trace],
            ylabel=f"{metric} ({unit})" if unit else metric,
            legend=False,
        ),
    )
