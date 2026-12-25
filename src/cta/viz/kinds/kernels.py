"""Kernel-level hotspot plot kind: top-K contributors and deltas."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import polars as pl

from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz import theme
from cta.viz.kinds import chart_helpers

if TYPE_CHECKING:
    from cta import models

# Per-entity tables `topk` tries in order: (aspect, table, key column, unit).
_TOPK_SOURCES = (
    ("kernels", "by_family", "op_family", "ms"),
    ("layer_fusion", "by_layer", "name", "ms"),
    ("collectives", "by_comm_type", "comm_type", "MB"),
    ("os_runtime", "by_syscall", "name", "ms"),
    ("roofline", "by_kernel", "canonical_name", "us"),
)

# Key column of the kernels tables other than by_kernel.
_KERNEL_DIFF_KEY_BY_TABLE = {"by_family": "op_family", "by_scope": "scope"}


@registry.register_plot(
    "topk",
    group="compare",
    title="Top contributors / hotspots",
    aliases=("tornado", "top_k", "hotspots"),
    exported=True,
    options={
        "top_k": registry.Opt("int", 10, "How many entities."),
        "table": registry.Opt(
            "str", None, "Table of kernels, e.g. by_kernel or by_scope."
        ),
    },
    needs="a per-entity report table (kernels, layer_fusion, ...)",
)
def topk(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots the top-K entities by time (one group) or by delta (two groups).

    The entities come from the first per-entity report table that has the
    needed column; the `table` option puts a kernels table first.

    Args:
        ctx: Data access for the report being plotted.
        options: Resolved options of this kind.

    Returns:
        A one-panel chart of horizontal bars: hotspots for one group, slower
        and faster entities for a pair.

    Raises:
        NotApplicableError: The report has more than two groups, or no
            per-entity table has the needed column.
    """
    report = ctx.require_report()
    if len(report.groups) not in (1, 2):
        raise registry.NotApplicableError(
            "Tornado / Top-K plot requires 1 trace (hotspots) or 2 traces"
            " (Baseline vs Candidate)"
        )
    is_single_group = len(report.groups) == 1
    first_label = report.groups[0].label
    value_column = first_label if is_single_group else "delta"
    table, key_column, unit = _topk_table(report, options, value_column)
    names = _bar_labels(table[key_column].to_list())
    values = table[value_column].to_list()
    if is_single_group:
        hotspot_bars = ir.Trace(
            "barh",
            x=values,
            y=names,
            name=first_label,
            style={"ci": 0, "nolegend": True},
        )
        return chart_helpers.single(
            f"Top hotspots ({first_label})",
            ir.Panel(
                traces=[hotspot_bars],
                xlabel=f"{first_label} [{unit}]",
                invert_y=True,
                legend=False,
            ),
        )
    named_values = list(zip(names, values, strict=True))
    slower = [(name, value) for name, value in named_values if value > 0]
    faster = [(name, value) for name, value in named_values if value <= 0]
    traces = [
        ir.Trace(
            "barh",
            x=[value for _, value in bars],
            y=[name for name, _ in bars],
            name=series_name,
            color=color,
        )
        for series_name, color, bars in (
            ("slower", theme.BAD, slower),
            ("faster", theme.GOOD, faster),
        )
        if bars
    ]
    candidate_label = report.groups[1].label
    return chart_helpers.single(
        "Top contributors to net change",
        ir.Panel(
            traces=traces,
            xlabel=f"Delta ({candidate_label} - {first_label}) [{unit}]",
            invert_y=True,
        ),
    )


def _bar_labels(names: list[Any]) -> list[str]:
    """Shortens names and numbers the ones that would share a label."""
    labels = [
        str(name).replace("(anonymous namespace)::", "")[:32] for name in names
    ]
    return [
        f"{label} #{rank}" if labels.count(label) > 1 else label
        for rank, label in enumerate(labels)
    ]


def _topk_table(
    report: models.Report,
    options: dict[str, Any],
    value_column: str,
) -> tuple[pl.DataFrame, str, str]:
    """Finds the first per-entity table with rows and the value column."""
    candidates = list(_TOPK_SOURCES)
    if options.get("table"):
        table_name = options["table"]
        key_column = _KERNEL_DIFF_KEY_BY_TABLE.get(table_name, "canonical_name")
        candidates = [
            ("kernels", table_name, key_column, "ms"),
            *candidates,
        ]
    for aspect_name, table_name, key_column, unit in candidates:
        if (
            aspect_name not in report.aspects
            or table_name not in report.aspects[aspect_name].details
        ):
            continue
        table = report.aspects[aspect_name].details[table_name]
        if table.height and value_column in table.columns:
            table = table.head(int(options["top_k"]))
            if key_column not in table.columns:
                key_column = table.columns[0]
            return table, key_column, unit
    raise registry.NotApplicableError(
        f"No entity breakdown table with '{value_column}' available for"
        " Top-K / tornado plot"
    )
