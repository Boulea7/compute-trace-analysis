"""The ``overlap`` aspect: compute, comm, copy and idle GPU time."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import polars as pl

from cta import models
from cta import plugins
from cta.analysis import intervals
from cta.analysis import stats
from cta.analysis import step_slicing
from cta.ingest import cache

# Summary metric and the regex its lower-cased GPU-metric names match.
_GPU_METRIC_PATTERNS = (
    ("sm_active_median_pct", r"sms? active"),
    ("tensor_active_median_pct", "tensor active"),
    ("sm_issue_median_pct", "sm issue"),
)


def _timeline_overlap(
    kernels: pl.DataFrame, window: tuple[int | None, int | None]
) -> intervals.OverlapBreakdown:
    """Splits the window of one device into compute, comm and idle time."""
    compute = kernels.filter(pl.col("category") == "compute")
    comm = kernels.filter(pl.col("category").is_in(["comm", "memcpy"]))
    return intervals.compute_timeline_overlap(
        compute["start_ns"].to_numpy(),
        compute["end_ns"].to_numpy(),
        comm["start_ns"].to_numpy(),
        comm["end_ns"].to_numpy(),
        window_start=window[0],
        window_end=window[1],
    )


def _overlap_per_device(
    steps: pl.DataFrame, kernels: pl.DataFrame, all_kernels: pl.DataFrame
) -> tuple[int, int, int, int, int]:
    """Sums compute/comm overlap over every (rank, device) timeline.

    Each device is its own timeline and each rank has its own clock, so
    each rank's window spans its steps and the kernels they launched, even
    when a kernel runs after its CPU step ends. Devices share that window.
    Time a device spent only on kernels that were not kept, such as late
    warm-up work, is not idle and is left out of its window.

    Args:
        steps: Kept steps, used for each rank's window.
        kernels: Kept kernels with ``rank``, ``step``, ``device``, ``category``,
            ``start_ns`` and ``end_ns`` columns.
        all_kernels: The kernels of every step, kept or not. Each of their
            devices is a timeline, also one without kept kernels.

    Returns:
        ``(compute_only, comm_only, overlap, idle, window)`` in ns.
    """
    bounds = steps.select("rank", "start_ns", "end_ns")
    if "step" in kernels.columns and "step" in steps.columns and steps.height:
        launched = kernels.select("rank", "step", "start_ns", "end_ns").filter(
            pl.col("end_ns") > pl.col("start_ns")
        )
        if "_next_start_ns" in steps.columns:
            # A rank's slice keeps consecutive occurrences of each step.
            spans = steps.group_by("rank", "step").agg(
                pl.col("start_ns").first().alias("_first_ns"),
                pl.col("_next_start_ns").last(),
            )
            launched = launched.join(spans, on=["rank", "step"]).filter(
                pl.col("start_ns") >= pl.col("_first_ns"),
                pl.col("_next_start_ns").is_null()
                | (pl.col("start_ns") < pl.col("_next_start_ns")),
            )
        else:
            launched = launched.join(steps, on=["rank", "step"], how="semi")
        bounds = pl.concat(
            [bounds, launched.select(bounds.columns)], how="vertical_relaxed"
        )
    window_by_rank = {
        int(row["rank"]): (int(row["w0"]), int(row["w1"]))
        for row in bounds.group_by("rank")
        .agg(
            pl.col("start_ns").min().alias("w0"),
            pl.col("end_ns").max().alias("w1"),
        )
        .iter_rows(named=True)
    }
    totals_ns = [0, 0, 0, 0, 0]
    kept_by_device = kernels.partition_by("rank", "device", as_dict=True)
    all_by_device = all_kernels.partition_by("rank", "device", as_dict=True)
    for (rank, device), device_kernels in all_by_device.items():
        window = window_by_rank.get(rank, (None, None))
        kept = kept_by_device.get((rank, device), kernels.clear())
        overlap = _timeline_overlap(kept, window)
        idle_ns = overlap.idle_ns
        if rank in window_by_rank:
            idle_ns = _timeline_overlap(device_kernels, window).idle_ns
        busy_ns = (
            overlap.compute_only_ns,
            overlap.comm_only_ns,
            overlap.overlap_ns,
        )
        parts_ns = (*busy_ns, idle_ns, sum(busy_ns) + idle_ns)
        for i, part_ns in enumerate(parts_ns):
            totals_ns[i] += part_ns
    return totals_ns[0], totals_ns[1], totals_ns[2], totals_ns[3], totals_ns[4]


@plugins.register_aspect(
    "overlap",
    title="Timeline Utilization, Overlap & GPU Metrics",
    required_formats=step_slicing.TIMELINE_FORMATS,
    any_of_formats=True,
    required_tables=("steps", "kernels"),
)
class OverlapAspect(plugins.Aspect):
    """Compares GPU busy/idle time, comm overlap and sampled GPU metrics.

    Attributes:
        name: Aspect key used by ``--aspects`` and in reports.
        title: Report heading.
        required_formats: Formats that provide a step table.
        any_of_formats: Whether one of ``required_formats`` is enough.
    """

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Compares timeline utilisation across the trial groups.

        Args:
            groups: Trial groups to compare, baseline first.
            tables: Per group id, one mapping of table key to Parquet path
                per trial.
            config: Comparison settings: step slicing and the significance
                level.

        Returns:
            Summary metrics plus per-group time shares (``share_Compute``,
            ``share_Exposed-Comm``, ``share_Idle-Bubble``) as scalars.
        """
        labels = [group.label for group in groups]
        unlimited = dataclasses.replace(config, warmup_steps=0, max_steps=None)
        trials: list[dict[str, list[float]]] = []
        scalars: dict[str, dict[str, float]] = {}

        for group in groups:
            metric_values: dict[str, list[float]] = {
                "compute_only_ms": [],
                "exposed_comm_ms": [],
                "overlapped_comm_ms": [],
                "gpu_idle_ms": [],
                "comm_overlap_pct": [],
                "gpu_busy_pct": [],
                "sm_active_median_pct": [],
                "tensor_active_median_pct": [],
                "sm_issue_median_pct": [],
            }
            sums_ns = {"compute": 0.0, "comm": 0.0, "idle": 0.0, "window": 0.0}
            for table_paths in tables[group.group_id]:
                steps_raw, kernels_raw, _ = step_slicing.pick_timeline_tables(
                    table_paths
                )
                steps, kernels = step_slicing.slice_steps_and_kernels(
                    steps_raw, kernels_raw, config
                )
                if kernels.height:
                    _, all_kernels = step_slicing.slice_steps_and_kernels(
                        steps_raw, kernels_raw, unlimited
                    )
                    compute_only, comm_only, overlap, idle, window = (
                        _overlap_per_device(steps, kernels, all_kernels)
                    )
                    comm_total = comm_only + overlap
                    metric_values["compute_only_ms"].append(compute_only / 1e6)
                    metric_values["exposed_comm_ms"].append(comm_only / 1e6)
                    metric_values["overlapped_comm_ms"].append(overlap / 1e6)
                    metric_values["gpu_idle_ms"].append(idle / 1e6)
                    metric_values["comm_overlap_pct"].append(
                        overlap / comm_total * 100.0 if comm_total else 0.0
                    )
                    metric_values["gpu_busy_pct"].append(
                        (window - idle) / window * 100.0 if window else 0.0
                    )
                    sums_ns["compute"] += compute_only + overlap
                    sums_ns["comm"] += comm_only
                    sums_ns["idle"] += idle
                    sums_ns["window"] += window

                gpu_metrics_path = (
                    table_paths.get("nsys.gpu_metrics")
                    or table_paths.get("cta.gpu_metrics")
                    or table_paths.get("gpu_metrics")
                )
                if gpu_metrics_path is not None:
                    gpu_metrics = step_slicing.gpu_metrics_in_steps(
                        cache.read_table(gpu_metrics_path), steps
                    )
                    if gpu_metrics.height:
                        lower_name = pl.col("metric_name").str.to_lowercase()
                        for metric, pattern in _GPU_METRIC_PATTERNS:
                            matching = gpu_metrics.filter(
                                lower_name.str.contains(pattern)
                            )
                            if matching.height:
                                metric_values[metric].append(
                                    float(
                                        np.median(matching["value"].to_numpy())
                                    )
                                )

            trials.append(metric_values)
            window_ns = sums_ns["window"] or 1.0
            scalars[group.label] = {
                "share_Compute": sums_ns["compute"] / window_ns,
                "share_Exposed-Comm": sums_ns["comm"] / window_ns,
                "share_Idle-Bubble": sums_ns["idle"] / window_ns,
            }

        summary = stats.compare_scalar_metrics(
            [
                ("compute_only_ms", "ms", True),
                ("exposed_comm_ms", "ms", True),
                ("overlapped_comm_ms", "ms", False),
                ("gpu_idle_ms", "ms", True),
                ("comm_overlap_pct", "%", False),
                ("gpu_busy_pct", "%", False),
                ("sm_active_median_pct", "%", False),
                ("tensor_active_median_pct", "%", False),
                ("sm_issue_median_pct", "%", False),
            ],
            labels,
            trials,
            alpha=config.alpha,
        )
        return models.AspectResult(
            name=self.name, title=self.title, summary=summary, scalars=scalars
        )
