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


def _kernels_in_steps(
    kernels: pl.DataFrame, steps: pl.DataFrame, kept_steps: pl.DataFrame
) -> pl.DataFrame:
    """Keeps kernels of kept steps, and untagged ones in the kept window.

    A kernel of a dropped step stays out even when it runs inside the window,
    because GPU work can lag behind the step that launched it.
    """
    keys = ["rank", "step"]
    kept_keys = kept_steps.select(*keys, pl.lit(True).alias("_kept")).unique()
    step_keys = (
        steps.select(keys)
        .unique()
        .join(kept_keys, on=keys, how="left")
        .with_columns(pl.col("_kept").fill_null(False))
    )
    in_window = (pl.col("start_ns") >= pl.col("_w0")) & (
        pl.col("end_ns") <= pl.col("_w1")
    )
    return (
        kernels.join(step_keys, on=keys, how="left")
        .join(_step_windows(kept_steps), on="rank", how="left")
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
    kept_steps = steps.sort("rank", "start_ns").with_columns(
        pl.col("start_ns").cum_count().over("rank").alias("_i")
    )
    has_step_limits = config.warmup_steps > 0 or config.max_steps is not None
    if (
        has_step_limits
        and kept_steps.select("rank", "step").is_duplicated().any()
    ):
        # Bound each occurrence before slicing drops its successor.
        kept_steps = kept_steps.with_columns(
            pl.col("start_ns")
            .shift(-1)
            .over("rank", "step")
            .alias("_next_start_ns")
        )
    steps_on_longest_rank = int(kept_steps["_i"].to_numpy().max())
    if config.warmup_steps > 0 and steps_on_longest_rank <= config.warmup_steps:
        warnings.warn(
            f"--warmup-steps={config.warmup_steps} but a rank has at most "
            f"{steps_on_longest_rank} step(s) "
            "(no NVTX step markers?); nothing was skipped.",
            RuntimeWarning,
            stacklevel=3,
        )
    elif config.warmup_steps > 0:
        kept_steps = kept_steps.filter(pl.col("_i") > config.warmup_steps)
    if config.max_steps is not None:
        kept_steps = (
            kept_steps.with_columns(
                pl.col("start_ns").cum_count().over("rank").alias("_j")
            )
            .filter(pl.col("_j") <= config.max_steps)
            .drop("_j")
        )
    kept_steps = kept_steps.drop("_i")

    if kernels.is_empty() or kept_steps.height == steps.height:
        return kept_steps, kernels
    return kept_steps, _kernels_in_steps(kernels, steps, kept_steps)


def slice_steps_and_kernels(
    steps: pl.DataFrame,
    kernels: pl.DataFrame,
    config: models.AnalysisConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Restricts steps and kernels to the requested ranks, devices and steps.

    When warm-up or a step limit is set and a rank repeats a step number,
    the returned steps include ``_next_start_ns``. It records the next start
    of the same step number on that rank before slicing, or null for the
    last occurrence. Overlap uses it to bound asynchronous kernel launches.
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


def step_of(times_ns: np.ndarray, steps: pl.DataFrame) -> np.ndarray:
    """Returns the innermost step that contains each time, or -1.

    Steps can nest or overlap. The innermost one is the latest to start among
    those still open at the time.

    Args:
        times_ns: The times to look up.
        steps: Step ranges with ``step``, ``start_ns`` and ``end_ns``.

    Returns:
        One step number per time; -1 outside every step.
    """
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
