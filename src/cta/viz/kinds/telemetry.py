"""Edge telemetry plot kind: Jetson power, utilisation and thermals (jtop)."""

from __future__ import annotations

from typing import Any

import polars as pl

from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz.kinds import chart_helpers

_TITLE_BY_JTOP_METRIC = {
    "power_total_w": "total power (W)",
    "power_gpu_w": "GPU power (W)",
    "gpu_util_pct": "GPU utilisation (%)",
    "cpu_util_pct": "CPU utilisation (%)",
    "gpu_temp_c": "GPU temperature (C)",
    "gpu_mem_mb": "GPU memory (MB)",
    "ram_mb": "RAM (MB)",
    "cumulative_energy_j": "cumulative energy (J)",
}


@registry.register_plot(
    "power_trace",
    group="edge",
    title="Power, utilisation and thermals over time",
    needs="jtop samples (edge bundle)",
    options={
        "metrics": registry.Opt(
            "list",
            ["power_total_w", "gpu_util_pct", "gpu_temp_c", "gpu_mem_mb"],
            f"jtop columns: {', '.join(_TITLE_BY_JTOP_METRIC)}.",
        )
    },
)
def power_trace(ctx: context.DataContext, options: dict[str, Any]) -> ir.Chart:
    """Plots each sampled jtop signal against time, one line per group."""
    samples = ctx.frame("jtop", options)
    unknown = [
        metric
        for metric in options["metrics"]
        if metric not in _TITLE_BY_JTOP_METRIC
    ]
    if unknown:
        raise ValueError(
            f"unknown jtop metric(s) {unknown}; choose from"
            f" {', '.join(_TITLE_BY_JTOP_METRIC)}"
        )
    labels = chart_helpers.unique_in_order(samples, "label")
    panels = []
    for metric in options["metrics"]:
        traces = []
        for color_index, label in enumerate(labels):
            traces.extend(_per_trial_lines(samples, label, metric, color_index))
        panels.append(
            ir.Panel(
                traces=traces,
                title=_TITLE_BY_JTOP_METRIC[metric],
                xlabel="time (s)",
                ylabel="",
            )
        )
    return chart_helpers.grid("Sampled signals", panels, max_cols=2)


def _per_trial_lines(
    samples: pl.DataFrame, label: str, metric: str, color_index: int
) -> list[ir.Trace]:
    """Builds one line per trial of a group; only trial 0 enters the legend."""
    group_samples = samples.filter(pl.col("label") == label)
    traces = []
    for trial in sorted(group_samples["trial"].unique().to_list()):
        trial_samples = group_samples.filter(pl.col("trial") == trial).sort(
            "elapsed_s"
        )
        traces.append(
            ir.Trace(
                "line",
                x=trial_samples["elapsed_s"].to_list(),
                y=trial_samples[metric].to_list(),
                name=label,
                style={"ci": color_index, "width": 1.1, "nolegend": trial > 0},
                meta={"label": label},
            )
        )
    return traces
