"""Small chart-building and statistics helpers shared by the plot kinds."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from cta.analysis import _stats_math
from cta.viz import ir

# Scales the median absolute deviation to the standard deviation of a normal
# distribution.
_MAD_TO_SIGMA = 1.4826


def single(title: str, panel: ir.Panel, **chart_fields: Any) -> ir.Chart:
    """Wraps one panel in a chart, inheriting ``title`` if empty."""
    panel.title = panel.title or title
    return ir.Chart(title=title, panels=[panel], **chart_fields)


def grid(
    title: str,
    panels: list[ir.Panel],
    max_cols: int = 3,
    **chart_fields: Any,
) -> ir.Chart:
    """Lays panels out in a grid of at most `max_cols` columns."""
    return ir.Chart(
        title=title,
        panels=panels,
        cols=min(max_cols, max(1, len(panels))),
        **chart_fields,
    )


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """Computes a centred rolling median, shrinking the window at both ends."""
    if window <= 1 or len(values) < 2:
        return values
    half_window = window // 2
    return np.array(
        [
            np.median(values[max(0, i - half_window) : i + half_window + 1])
            for i in range(len(values))
        ]
    )


def mad_sigma(values: np.ndarray) -> float:
    """Computes a robust sigma: 1.4826 x the median absolute deviation."""
    if not len(values):
        return 0.0
    deviations = np.abs(values - np.median(values))
    return float(_MAD_TO_SIGMA * np.median(deviations))


def trend(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
    """Fits a Theil-Sen line to y against x and tests it with Kendall's tau."""
    if len(x) < 4 or np.ptp(y) == 0:
        return None
    slope, intercept = _stats_math.theil_sen(x, y)
    p_value = _stats_math.kendall_tau_pvalue(x, y)
    return float(slope), float(intercept), float(p_value)


def unique_in_order(df: pl.DataFrame, column: str) -> list[Any]:
    """Returns the distinct values of a column in first-seen order."""
    return df[column].unique(maintain_order=True).to_list()


def summary_values(
    table: pl.DataFrame, labels: list[str]
) -> dict[str, dict[str, float]]:
    """Reads an aspect summary as ``{metric: {group label: mean}}``."""
    if {"baseline", "candidate"} <= set(table.columns):
        columns = dict(zip(labels, ("baseline", "candidate"), strict=False))
    else:
        columns = {label: label for label in labels if label in table.columns}
    return {
        row["metric"]: {
            label: float(row[column]) for label, column in columns.items()
        }
        for row in table.iter_rows(named=True)
        if "metric" in row
    }
