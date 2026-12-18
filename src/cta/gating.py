"""Regression gates: thresholds on how much a metric may regress.

A gate maps a summary metric to the regression it may show, in percent of
the baseline. ``cta compare --gate`` fails (exit code 2) when one is crossed
by any candidate.

The magnitude of a gate is the allowed regression and its sign is ignored:
``throughput_per_s:-10%`` and ``throughput_per_s:+10%`` both fail when
throughput drops by more than 10%. Whether a rise or a drop is the
regression comes from the summary's ``lower_is_better`` column, which
``stats.compare_scalar_metrics`` writes; summaries without it fall back to
the metric's name.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import math

import polars as pl

from cta import models


def parse_gate_spec(spec: str | None) -> dict[str, float]:
    """Parses a regression gate spec such as ``"p99_latency_ms:+5%"``.

    Args:
        spec: Comma-separated ``<metric>:<pct>`` items; the ``%`` is
            optional and empty items are skipped.

    Returns:
        Metric name -> threshold in percent; empty for an empty spec.

    Raises:
        ValueError: An item has no ``:`` or its threshold is not a finite
            number.
    """
    if not spec:
        return {}
    gates: dict[str, float] = {}
    for raw_gate in spec.split(","):
        gate = raw_gate.strip()
        if not gate:
            continue
        if ":" not in gate:
            raise ValueError(
                f"Invalid gate '{gate}'. Expected '<metric>:<pct>%', "
                "e.g. 'p99_latency_ms:+5%'"
            )
        metric, threshold_text = gate.split(":", 1)
        try:
            threshold = float(threshold_text.strip().rstrip("%"))
        except ValueError:
            raise ValueError(
                f"Invalid gate '{gate}': '{threshold_text.strip()}' "
                "is not a number"
            ) from None
        # Neither a NaN nor an infinite gate could ever fail.
        if not math.isfinite(threshold):
            raise ValueError(
                f"Invalid gate '{gate}': the threshold must be finite"
            )
        gates[metric.strip()] = threshold
    return gates


def missing_gate_metrics(
    aspects: dict[str, models.AspectResult], gates: dict[str, float]
) -> list[str]:
    """Returns the gate metrics that no aspect reports.

    Such a metric is usually a typo, or its aspect did not run.

    Args:
        aspects: Aspect results keyed by aspect name.
        gates: Regression gates keyed by metric name.

    Returns:
        The unreported gate metrics, sorted.
    """
    known = {
        str(metric)
        for result in aspects.values()
        if "metric" in result.summary.columns
        for metric in result.summary["metric"]
    }
    return sorted(set(gates) - known)


# Fallback direction, for summaries without a ``lower_is_better`` value
# (custom aspects that build their own frames). Built-in aspects declare
# the direction of every metric, and a test keeps this list in step with
# them. Changing either changes gate behaviour.
#
# Substrings that mark a metric where a higher value is better.
_HIGHER_IS_BETTER_TERMS = (
    "throughput",
    "tflops",
    "per_s",
    "per_joule",
    "qps",
    "flops",
    "bandwidth",
    "util",
)

# Built-in higher-is-better metrics that the substrings miss, matched on the
# part of the name before the first ``|``. Names alone cannot tell
# ``gpu_busy_pct`` from ``stall_mem_pct``, so they are listed one by one.
_HIGHER_IS_BETTER_METRICS = frozenset(
    {
        "algbw_GBps",
        "busbw_GBps",
        "comm_jains_fairness",
        "comm_overlap_pct",
        "fused_layer_count",
        "fusion_ratio_pct",
        "gpu_busy_pct",
        "low_precision_layer_pct",
        "max_msg_kb",
        "mean_slack_us",
        "median_msg_kb",
        "overall_arithmetic_intensity",
        "overlapped_comm_ms",
        "p95_msg_kb",
        "sm_active_median_pct",
        "sm_issue_median_pct",
        "tensor_active_median_pct",
        "total_steps",
        "unique_functions",
        "unique_kernels",
        "weighted_dram_pct",
        "weighted_occupancy_pct",
        "weighted_sm_pct",
        "weighted_tensor_pct",
        "world_size",
    }
)


def _higher_is_better(metric: str) -> bool:
    """Guesses from its name whether higher values of a metric are better.

    Only used for summary rows without a ``lower_is_better`` value.
    """
    if metric.partition("|")[0] in _HIGHER_IS_BETTER_METRICS:
        return True
    lowered = metric.lower()
    return any(term in lowered for term in _HIGHER_IS_BETTER_TERMS)


def _row_lower_is_better(row: dict[str, object]) -> bool:
    """Returns a row's direction: declared if it has one, else guessed."""
    declared = row.get("lower_is_better")
    if isinstance(declared, bool):
        return declared
    return not _higher_is_better(str(row["metric"]))


def _delta_columns(
    summary: pl.DataFrame, group_labels: Sequence[str] | None
) -> list[tuple[str | None, str]]:
    """Lists the ``(candidate label, column)`` pairs to gate in a summary.

    Pair summaries have one ``delta_pct`` column; summaries of three or more
    groups have a ``<label>_delta_pct`` column per group, versus the first.
    With labels, the candidates' columns are found by name, so the
    baseline's own column (always 0) is never read. Without labels, every
    ``*_delta_pct`` column is used; the baseline's cannot fail a gate.

    Returns:
        The pairs, in group order; the label is None when unknown. Empty
        when the summary has no change to gate.
    """
    columns = summary.columns
    if group_labels is not None and len(group_labels) > 2:
        labelled: list[tuple[str | None, str]] = [
            (label, f"{label}_delta_pct")
            for label in group_labels[1:]
            if f"{label}_delta_pct" in columns
        ]
        if labelled:
            return labelled
    if "delta_pct" in columns:
        candidate = (
            group_labels[1]
            if group_labels is not None and len(group_labels) == 2
            else None
        )
        return [(candidate, "delta_pct")]
    if group_labels is None:
        return [
            (column.removesuffix("_delta_pct"), column)
            for column in columns
            if column.endswith("_delta_pct")
        ]
    return []


def _gate_cells(
    aspects: dict[str, models.AspectResult],
    gates: dict[str, float],
    group_labels: Sequence[str] | None,
) -> Iterator[tuple[str, str, str | None, float | None, bool]]:
    """Yields every gated value of every summary row.

    Each item is ``(aspect, metric, candidate, regression, has_change)``.
    The regression is the change in percent, with its sign flipped for
    higher-is-better metrics so that a positive value is always worse; it
    is None for a null or NaN change. A summary without any change column
    yields one item per gated row with ``has_change`` False.
    """
    for aspect_name, result in aspects.items():
        summary = result.summary
        if "metric" not in summary.columns:
            continue
        delta_columns = _delta_columns(summary, group_labels)
        for row in summary.iter_rows(named=True):
            metric = str(row["metric"])
            if metric not in gates:
                continue
            if not delta_columns:
                yield aspect_name, metric, None, None, False
                continue
            sign = 1.0 if _row_lower_is_better(row) else -1.0
            for candidate, column in delta_columns:
                value = row[column]
                if value is None or math.isnan(float(value)):
                    yield aspect_name, metric, candidate, None, True
                else:
                    regression_pct = sign * float(value)
                    yield aspect_name, metric, candidate, regression_pct, True


def unevaluated_gate_metrics(
    aspects: dict[str, models.AspectResult],
    gates: dict[str, float],
    group_labels: Sequence[str] | None = None,
) -> list[str]:
    """Returns the gate metrics that are reported but could not be checked.

    A gate is unchecked when a candidate's change is null or NaN, or when
    the only summaries that report the metric have no change column. Such
    a gate would otherwise pass without ever being tested.

    Args:
        aspects: Aspect results keyed by aspect name.
        gates: Regression gates keyed by metric name.
        group_labels: Labels of the compared groups, baseline first; None
            when unknown.

    Returns:
        The unchecked gate metrics, sorted.
    """
    null_change: set[str] = set()
    without_change: set[str] = set()
    checked: set[str] = set()
    for _, metric, _, regression_pct, has_change in _gate_cells(
        aspects, gates, group_labels
    ):
        if regression_pct is not None:
            checked.add(metric)
        elif has_change:
            null_change.add(metric)
        else:
            without_change.add(metric)
    # A summary without a change column (say, a per-group table that also
    # lists the metric) only matters when no other aspect checked it.
    return sorted(null_change | (without_change - checked))


def evaluate_gates(
    aspects: dict[str, models.AspectResult],
    gates: dict[str, float],
    group_labels: Sequence[str] | None = None,
) -> list[models.GateViolation]:
    """Checks every candidate's change of every gated metric.

    The change is ``delta_pct`` in a pair summary and each candidate's
    ``<label>_delta_pct`` in a summary of three or more groups. It counts
    as a regression in the metric's worse direction, taken from the row's
    ``lower_is_better`` value or, without one, guessed from the metric's
    name. A gate fails when the regression exceeds the magnitude of its
    threshold; the threshold's sign is ignored. Null or NaN changes are
    skipped here; ``unevaluated_gate_metrics`` reports them.

    Args:
        aspects: Aspect results keyed by aspect name.
        gates: Thresholds in percent keyed by metric name.
        group_labels: Labels of the compared groups, baseline first. With
            three or more, only the candidates' columns are read. None
            when unknown.

    Returns:
        One violation per failing (aspect, metric, candidate), in aspect,
        row and group order.

    Raises:
        ValueError: A threshold is NaN or infinite.
    """
    if not gates:
        return []
    for metric, threshold_pct in gates.items():
        if not math.isfinite(threshold_pct):
            raise ValueError(
                f"Gate threshold of '{metric}' must be a finite number, "
                f"got {threshold_pct}"
            )
    violations: list[models.GateViolation] = []
    for aspect_name, metric, candidate, regression_pct, _ in _gate_cells(
        aspects, gates, group_labels
    ):
        if regression_pct is None:
            continue
        threshold_pct = gates[metric]
        allowed_pct = abs(threshold_pct)
        if regression_pct <= allowed_pct:
            continue
        where = (
            aspect_name if candidate is None else f"{aspect_name}, {candidate}"
        )
        violations.append(
            models.GateViolation(
                metric=metric,
                aspect=aspect_name,
                observed_pct=regression_pct,
                threshold_pct=threshold_pct,
                message=(
                    f"Gate failed on '{metric}' ({where}): regressed by "
                    f"{regression_pct:.2f}%, more than the allowed "
                    f"{allowed_pct:.2f}%"
                ),
                candidate=candidate,
            )
        )
    return violations
