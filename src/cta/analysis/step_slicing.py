"""Step windows: which steps to keep, and which step each event falls in.

Shared by the adapters, the device aspects and the plot data layer, so every
view of a trace slices warm-up and step limits the same way.
"""

from __future__ import annotations

import dataclasses
import pathlib
import warnings

import numpy as np
import polars as pl

from cta import models
from cta.analysis import intervals
from cta.ingest import cache

# Formats whose adapters write a ``<format>.steps`` table, in the order
# ``pick_timeline_tables`` tries them.
TIMELINE_FORMATS = ("nsys", "kineto", "jax", "trtexec_timing", "cta")


def _step_windows(steps: pl.DataFrame) -> pl.DataFrame:
    """Returns per-rank step windows: ``_w0`` first start, ``_w1`` last end."""
    return steps.group_by("rank").agg(
        pl.col("start_ns").min().alias("_w0"),
        pl.col("end_ns").max().alias("_w1"),
    )


def _starts_a_step() -> pl.Expr:
    """Returns whether each row, in start order, starts a new step.

    Rows of one rank and step number that overlap in time are one step that
    several threads ran at once. The step table does not name the thread, so
    their kernels cannot be told apart.
    """
    latest_end_ns = pl.col("end_ns").cum_max().shift(1).over("rank", "step")
    return (pl.col("start_ns") >= latest_end_ns).fill_null(True)


def with_step_column(
    events: pl.DataFrame, steps: pl.DataFrame, column: str
) -> pl.DataFrame:
    """Adds a column of the step that each event belongs to.

    A rank can repeat a step number, for example when it runs one loop per
    GPU. An event belongs to the latest step with its rank and number that
    had started when the event was launched, or when it started if the launch
    is unknown. An event earlier than every such step gets the first. A step
    with several overlapping rows takes the column from its first row.

    Args:
        events: Kernels or calls with ``rank``, ``step`` and ``start_ns``,
            and optionally ``launch_ns``.
        steps: Step table with ``rank``, ``step``, ``start_ns``, ``end_ns``
            and ``column``.
        column: The column to add.

    Returns:
        The events in their order, with ``column``; null where no step has
        the event's rank and number.
    """
    keys = ["rank", "step"]
    time_ns = pl.col("start_ns")
    if "launch_ns" in events.columns:
        time_ns = pl.when(pl.col("launch_ns") >= 0).then("launch_ns")
        time_ns = time_ns.otherwise("start_ns")
    # A null time sorts first, so the first step also takes earlier events.
    is_repeat = pl.col("start_ns").cum_count().over(keys) > 1
    step_rows = (
        steps.sort("start_ns")
        .filter(_starts_a_step())
        .select(
            *keys, pl.when(is_repeat).then("start_ns").alias("_time_ns"), column
        )
    )
    event_rows = events.select(*keys, time_ns.alias("_time_ns"))
    matched = (
        pl.concat(
            [step_rows, event_rows.with_row_index("_event")],
            how="diagonal_relaxed",
        )
        .sort("_time_ns", "_event")
        .with_columns(pl.col(column).forward_fill().over(keys))
        .filter(pl.col("_event").is_not_null())
        .sort("_event")
    )
    return events.with_columns(matched[column])


def _kernels_in_steps(
    kernels: pl.DataFrame, steps: pl.DataFrame
) -> pl.DataFrame:
    """Keeps kernels of kept steps, and untagged ones in the kept window.

    A kernel of a dropped step stays out even when it runs inside the window,
    because GPU work can lag behind the step that launched it.

    Args:
        kernels: The kernels or calls to filter.
        steps: Every step, with a boolean ``_kept`` column.

    Returns:
        The kept kernels.
    """
    in_window = (pl.col("start_ns") >= pl.col("_w0")) & (
        pl.col("end_ns") <= pl.col("_w1")
    )
    return (
        with_step_column(kernels, steps, "_kept")
        .join(_step_windows(steps.filter("_kept")), on="rank", how="left")
        .filter(pl.col("_kept").fill_null(in_window))
        .drop("_kept", "_w0", "_w1")
    )


def _slice_steps_and_kernels_impl(
    steps: pl.DataFrame,
    kernels: pl.DataFrame,
    config: models.AnalysisConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if config.ranks is not None:
        steps = steps.filter(pl.col("rank").is_in(list(config.ranks)))
        if kernels.height:
            kernels = kernels.filter(pl.col("rank").is_in(list(config.ranks)))
    if (
        config.devices is not None
        and kernels.height
        and "device" in kernels.columns
    ):
        kernels = kernels.filter(pl.col("device").is_in(list(config.devices)))
    if steps.is_empty():
        return steps, kernels
    steps = (
        steps.sort("rank", "start_ns")
        .with_columns(_starts_a_step().alias("_is_new"))
        .with_columns(
            pl.when("_is_new")
            .then(pl.col("_is_new").cum_sum().over("rank"))
            .alias("_i")
        )
        .with_columns(pl.col("_i").forward_fill().over("rank", "step"))
    )
    steps_on_longest_rank = int(steps["_i"].to_numpy().max())
    warmup_steps = max(config.warmup_steps, 0)
    if steps_on_longest_rank <= warmup_steps:
        warnings.warn(
            f"--warmup-steps={config.warmup_steps} but a rank has at most "
            f"{steps_on_longest_rank} step(s) "
            "(no NVTX step markers?); nothing was skipped.",
            RuntimeWarning,
            stacklevel=3,
        )
        warmup_steps = 0
    is_kept = pl.col("_i") > warmup_steps
    if config.max_steps is not None:
        is_kept &= pl.col("_i") <= warmup_steps + config.max_steps
    steps = steps.with_columns(is_kept.alias("_kept")).drop("_i", "_is_new")
    kept_steps = steps.filter("_kept").drop("_kept")

    if kernels.is_empty() or kept_steps.height == steps.height:
        return kept_steps, kernels
    return kept_steps, _kernels_in_steps(kernels, steps)


def slice_steps_and_kernels(
    steps: pl.DataFrame,
    kernels: pl.DataFrame,
    config: models.AnalysisConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Restricts steps and kernels to the requested ranks, devices and steps.

    Each row of the step table counts as one step, also when a rank repeats a
    step number, unless rows of the same number overlap in time: those are
    kept or dropped together (see :func:`with_step_column`).
    """
    session = cache.active_session()
    if session is None:
        return _slice_steps_and_kernels_impl(steps, kernels, config)
    return session.get_or_compute_slice(
        (steps, kernels),
        (
            config.ranks,
            config.devices,
            config.warmup_steps,
            config.max_steps,
        ),
        lambda: _slice_steps_and_kernels_impl(steps, kernels, config),
    )


def slice_network_ops(
    steps: pl.DataFrame | None,
    ops: pl.DataFrame,
    config: models.AnalysisConfig,
) -> pl.DataFrame:
    """Restricts network calls to the requested ranks, devices and steps.

    Like :func:`slice_steps_and_kernels`, except that the device filter
    keeps host calls (device -1), such as MPI and UCX, of the kept ranks.

    Args:
        steps: The trial's step table, or None to skip step slicing.
        ops: A ``network_ops`` table.
        config: Rank, device and step options.

    Returns:
        The kept calls.
    """
    if steps is not None:
        _, ops = slice_steps_and_kernels(
            steps, ops, dataclasses.replace(config, devices=None)
        )
    if config.ranks is not None:
        ops = ops.filter(pl.col("rank").is_in(list(config.ranks)))
    if config.devices is not None:
        ops = ops.filter(
            pl.col("device").is_in(list(config.devices))
            | (pl.col("device") == -1)
        )
    return ops


def gpu_metrics_in_steps(
    gpu_metrics: pl.DataFrame, steps: pl.DataFrame
) -> pl.DataFrame:
    """Keeps only the GPU-metric samples inside each rank's step window.

    The sampler runs for the whole capture, so medians over every sample
    mostly measure idle time before and after the profiled steps.

    Args:
        gpu_metrics: GPU-metric samples with ``rank`` and ``timestamp_ns``
            columns.
        steps: Step table with ``rank``, ``start_ns`` and ``end_ns``.

    Returns:
        The samples inside the step windows. Returns all samples when there
        are no steps, the samples have no ``rank`` column or nothing falls
        inside the windows (e.g. sources whose sample timestamps are not on
        the kernel clock).
    """
    if (
        gpu_metrics.is_empty()
        or steps.is_empty()
        or "rank" not in gpu_metrics.columns
    ):
        return gpu_metrics
    inside = (
        gpu_metrics.join(_step_windows(steps), on="rank", how="inner")
        .filter(pl.col("timestamp_ns").is_between(pl.col("_w0"), pl.col("_w1")))
        .drop("_w0", "_w1")
    )
    return inside if inside.height else gpu_metrics


def _read_if_present(
    table_paths: dict[str, pathlib.Path], key: str
) -> pl.DataFrame:
    """Reads the ``key`` table, or returns an empty frame when it is absent."""
    if key in table_paths:
        return cache.read_table(table_paths[key])
    return pl.DataFrame()


def pick_timeline_tables(
    table_paths: dict[str, pathlib.Path],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Reads the step, kernel and runtime tables of one trial."""
    for trace_format in TIMELINE_FORMATS:
        if f"{trace_format}.steps" in table_paths:
            steps = cache.read_table(table_paths[f"{trace_format}.steps"])
            kernels = _read_if_present(table_paths, f"{trace_format}.kernels")
            runtime = _read_if_present(table_paths, f"{trace_format}.runtime")
            return steps, kernels, runtime
    raise KeyError("No timeline steps table found in bundle")


def step_of(times_ns: np.ndarray, steps: pl.DataFrame | None) -> np.ndarray:
    """Returns the innermost step that contains each time, or -1.

    Steps can nest or overlap. The innermost one is the latest to start among
    those still open at the time.

    Args:
        times_ns: The times to look up.
        steps: Step ranges with ``step``, ``start_ns`` and ``end_ns``, or None
            for a trace without step markers, which is all step 0.

    Returns:
        One step number per time; -1 outside every step.
    """
    if steps is None:
        return np.zeros(len(times_ns), dtype=np.int32)
    if steps.is_empty():
        return np.full(len(times_ns), -1, dtype=np.int32)
    ranges = intervals.build_thread_ranges_arrays(
        steps["start_ns"].to_numpy(),
        steps["end_ns"].to_numpy(),
        np.arange(steps.height),
    )
    rows = intervals.innermost_range(ranges, times_ns)
    # Row -1 (no step) indexes the trailing -1.
    return np.append(steps["step"].to_numpy(), -1)[rows].astype(np.int32)
