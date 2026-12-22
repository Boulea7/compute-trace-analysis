"""Trial statistics and comparison tables for scalar and per-entity metrics."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from cta.analysis import _stats_math

# Means closer to zero than this count as zero when dividing by them.
_NEAR_ZERO = 1e-12


def _trial_summary(
    values: list[float],
) -> tuple[float, float, float, float, float]:
    """Summarises one group's trial values.

    Returns:
        ``(mean, sample std, 95% CI half-width, median, IQR)``. All zero
        without values; std and CI are zero for a single value.
    """
    if not values:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    samples = np.asarray(values, dtype=np.float64)
    n = len(samples)
    mean = float(np.mean(samples))
    std = float(np.std(samples, ddof=1)) if n > 1 else 0.0
    ci95 = 0.0
    if n > 1:
        ci95 = float(
            _stats_math.student_t_ppf(0.975, df=n - 1) * std / math.sqrt(n)
        )
    q25, q50, q75 = np.percentile(samples, [25.0, 50.0, 75.0])
    return (mean, std, ci95, float(q50), float(q75 - q25))


def _hypothesis_stats(
    baseline_values: list[float], candidate_values: list[float], alpha: float
) -> tuple[float | None, float | None, float | None, bool]:
    """Tests whether candidate trials differ from baseline trials.

    Returns:
        ``(Welch t-test p, Mann-Whitney U p, Cohen's d, significant)``,
        where significant means the Welch p is below ``alpha``. All None
        and False with fewer than two trials per side. When neither side
        varies, both p-values are 1 (equal means, d = 0) or 0 (d = inf).
    """
    if len(baseline_values) < 2 or len(candidate_values) < 2:
        return (None, None, None, False)

    baseline = np.asarray(baseline_values, dtype=np.float64)
    candidate = np.asarray(candidate_values, dtype=np.float64)
    baseline_var = np.var(baseline, ddof=1)
    candidate_var = np.var(candidate, ddof=1)
    if baseline_var == 0.0 and candidate_var == 0.0:
        is_same = float(np.mean(baseline)) == float(np.mean(candidate))
        p_value = 1.0 if is_same else 0.0
        cohens_d = 0.0 if is_same else float("inf")
        return (p_value, p_value, cohens_d, not is_same)
    welch_p = _stats_math.welch_ttest_pvalue(candidate, baseline)
    mannwhitney_p = _stats_math.mannwhitneyu_pvalue(candidate, baseline)
    pooled_sd = math.sqrt(
        (
            (len(baseline) - 1) * baseline_var
            + (len(candidate) - 1) * candidate_var
        )
        / (len(baseline) + len(candidate) - 2)
    )
    cohens_d = (
        float((np.mean(candidate) - np.mean(baseline)) / pooled_sd)
        if pooled_sd > 0
        else 0.0
    )
    p_welch = float(welch_p) if not math.isnan(welch_p) else 1.0
    p_mannwhitney = (
        float(mannwhitney_p) if not math.isnan(mannwhitney_p) else 1.0
    )
    return (p_welch, p_mannwhitney, cohens_d, p_welch < alpha)


def _change_pct(
    baseline_values: list[float],
    candidate_values: list[float],
    baseline_mean: float,
    candidate_mean: float,
) -> float | None:
    """Returns the candidate's change versus the baseline, in percent.

    None when it is not a measured change: a side has no values, a mean
    is not finite, the baseline is zero and the candidate is not (any
    percentage would be infinite), or the result overflows. Two zero means
    are no change.
    """
    if not baseline_values or not candidate_values:
        return None
    if not (math.isfinite(baseline_mean) and math.isfinite(candidate_mean)):
        return None
    if abs(baseline_mean) <= _NEAR_ZERO:
        return 0.0 if abs(candidate_mean) <= _NEAR_ZERO else None
    change_pct = (candidate_mean - baseline_mean) / baseline_mean * 100.0
    return change_pct if math.isfinite(change_pct) else None


def _ratio(
    numerator: float, denominator: float, *, has_values: bool
) -> float | None:
    """Returns ``numerator / denominator`` for a speedup.

    None without values on both sides, for non-finite input or output, or
    for a zero denominator under a non-zero numerator; 1 when both are 0.
    """
    if not has_values:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return None
    if abs(denominator) <= _NEAR_ZERO:
        return 1.0 if abs(numerator) <= _NEAR_ZERO else None
    ratio = numerator / denominator
    return ratio if math.isfinite(ratio) else None


def _single_group_row(
    metric: str,
    unit: str,
    lower_is_better: bool,
    label: str,
    values: list[float],
) -> dict[str, object]:
    """Builds the summary row of one metric for a single group."""
    mean, std, ci95, median, _ = _trial_summary(values)
    return {
        "metric": metric,
        "unit": unit,
        label: mean,
        "std": std,
        "median": median,
        "ci95_single": ci95,
        "lower_is_better": lower_is_better,
    }


def _pair_row(
    metric: str,
    unit: str,
    lower_is_better: bool,
    baseline_values: list[float],
    candidate_values: list[float],
    alpha: float,
) -> dict[str, object]:
    """Builds the baseline-vs-candidate row of one metric."""
    baseline_mean, baseline_std, baseline_ci95, baseline_median, _ = (
        _trial_summary(baseline_values)
    )
    candidate_mean, candidate_std, candidate_ci95, candidate_median, _ = (
        _trial_summary(candidate_values)
    )
    has_values = bool(baseline_values) and bool(candidate_values)
    # A group without values has a mean of 0, which is not a measurement.
    delta = candidate_mean - baseline_mean if has_values else None
    delta_pct = _change_pct(
        baseline_values, candidate_values, baseline_mean, candidate_mean
    )
    # Direction-aware: a speedup above 1 means the candidate is better.
    if lower_is_better:
        speedup = _ratio(baseline_mean, candidate_mean, has_values=has_values)
    else:
        speedup = _ratio(candidate_mean, baseline_mean, has_values=has_values)
    p_welch, p_mannwhitney, cohens_d, is_significant = _hypothesis_stats(
        baseline_values, candidate_values, alpha
    )
    return {
        "metric": metric,
        "unit": unit,
        "baseline": baseline_mean,
        "baseline_std": baseline_std,
        "baseline_median": baseline_median,
        "candidate": candidate_mean,
        "candidate_std": candidate_std,
        "candidate_median": candidate_median,
        "delta": delta,
        "delta_pct": delta_pct,
        "speedup": speedup,
        "ci95_baseline": baseline_ci95,
        "ci95_candidate": candidate_ci95,
        "p_welch": p_welch,
        "p_mannwhitney": p_mannwhitney,
        "cohens_d": cohens_d,
        "significant": is_significant,
        "lower_is_better": lower_is_better,
    }


def _multi_group_row(
    metric: str,
    unit: str,
    lower_is_better: bool,
    group_labels: list[str],
    group_trials: list[dict[str, list[float]]],
) -> dict[str, object]:
    """Builds the row of one metric across three or more groups."""
    baseline_values = group_trials[0].get(metric, [])
    baseline_mean = _trial_summary(baseline_values)[0]
    row: dict[str, object] = {"metric": metric, "unit": unit}
    for label, trials in zip(group_labels, group_trials, strict=True):
        values = trials.get(metric, [])
        mean, std, _, _, _ = _trial_summary(values)
        row[label] = mean
        row[f"{label}_std"] = std
        row[f"{label}_delta_pct"] = _change_pct(
            baseline_values, values, baseline_mean, mean
        )
    row["lower_is_better"] = lower_is_better
    return row


def _check_label_columns(group_labels: list[str]) -> None:
    """Rejects group labels that would name the same summary column twice.

    Single-group and multi-group rows are keyed by group label, so a label
    such as ``"metric"``, a repeated label, or ``"a"`` next to ``"a_std"``
    would silently overwrite a column. Pair rows use fixed column names.

    Raises:
        ValueError: Two summary columns would get the same name.
    """
    if len(group_labels) == 2:
        return
    columns = ["metric", "unit", "lower_is_better"]
    if len(group_labels) == 1:
        columns += [group_labels[0], "std", "median", "ci95_single"]
    else:
        columns += [
            name
            for label in group_labels
            for name in (label, f"{label}_std", f"{label}_delta_pct")
        ]
    clashes = sorted({name for name in columns if columns.count(name) > 1})
    if clashes:
        raise ValueError(
            f"Group labels {group_labels} give ambiguous summary columns "
            f"{clashes}; give the groups other labels."
        )


def compare_scalar_metrics(
    metrics: list[tuple[str, str, bool]],
    group_labels: list[str],
    group_trials: list[dict[str, list[float]]],
    *,
    alpha: float = 0.05,
) -> pl.DataFrame:
    """Builds a comparison table of scalar metrics across 1, 2 or N groups.

    Metrics without values in any group are skipped.

    Args:
        metrics: ``(metric name, unit, lower_is_better)`` per metric, in
            output order.
        group_labels: Group labels; the first group is the baseline.
        group_trials: Per group, metric name -> one value per trial.
        alpha: Significance level of the Welch t-test.

    Returns:
        One row per metric with ``metric`` and ``unit``, plus:

        - one group: ``<label>`` (the mean), ``std``, ``median`` and
          ``ci95_single``;
        - two groups: mean, std and median of ``baseline`` and
          ``candidate``, ``delta``, ``delta_pct``, a direction-aware
          ``speedup`` (above 1 means the candidate is better), 95% CIs,
          Welch and Mann-Whitney p-values, ``cohens_d`` and
          ``significant``;
        - more groups: ``<label>``, ``<label>_std`` and
          ``<label>_delta_pct`` (versus the first group) per group.

        A group without values for a metric gets a mean of 0. The changes
        (``delta``, ``delta_pct``, ``<label>_delta_pct``, ``speedup``) are
        then null, and so are percentages and ratios over a zero baseline
        unless both sides are 0, which is no change.

        The last column, ``lower_is_better``, is each metric's declared
        direction; regression gates read it. Without rows, an empty frame
        with ``metric`` and ``unit`` columns.

    Raises:
        ValueError: Group labels that would name two columns the same, such
            as a repeated label or a label equal to ``metric``.
    """
    _check_label_columns(group_labels)
    rows: list[dict[str, object]] = []
    is_pair = len(group_labels) == 2

    for metric, unit, lower_is_better in metrics:
        baseline_values = group_trials[0].get(metric, [])
        if not any(trials.get(metric) for trials in group_trials):
            continue
        if is_pair:
            candidate_values = group_trials[1].get(metric, [])
            rows.append(
                _pair_row(
                    metric,
                    unit,
                    lower_is_better,
                    baseline_values,
                    candidate_values,
                    alpha,
                )
            )
        elif len(group_labels) == 1:
            rows.append(
                _single_group_row(
                    metric,
                    unit,
                    lower_is_better,
                    group_labels[0],
                    baseline_values,
                )
            )
        else:
            rows.append(
                _multi_group_row(
                    metric, unit, lower_is_better, group_labels, group_trials
                )
            )

    if not rows:
        return pl.DataFrame({"metric": [], "unit": []})
    # Columns that may be null in every row would otherwise get the Null
    # type, and Polars infers types from the first 100 rows only, so 100
    # nulls followed by a number would fail.
    nullable = {"delta", "delta_pct", "speedup", "p_welch"}
    nullable |= {"p_mannwhitney", "cohens_d"}
    if len(group_labels) > 2:
        nullable |= {f"{label}_delta_pct" for label in group_labels}
    return pl.DataFrame(
        rows,
        schema_overrides={
            column: pl.Float64 for column in rows[0] if column in nullable
        },
        infer_schema_length=None,
    )


def compare_entity_tables(
    group_labels: list[str],
    group_tables: list[pl.DataFrame],
    *,
    key_column: str,
    value_column: str,
    count_column: str | None = None,
    lower_is_better: bool = True,
) -> pl.DataFrame:
    """Outer-joins per-entity totals across groups.

    Entities are kernels, op families, layers, collectives and the like.
    Values missing in a group become 0. With two groups the result gets
    ``delta``, ``delta_pct`` (100 for an entity new in the candidate) and a
    direction-aware ``speedup`` (above 1 means the candidate is better:
    baseline / candidate, or candidate / baseline for a value where higher
    is better), sorted by absolute delta; with one group a ``share_pct`` of
    the total, sorted by value; with more groups it is sorted by the first
    group's value. All sorts are descending.

    Args:
        group_labels: Group labels; each names a value column.
        group_tables: One table per group, in label order.
        key_column: Column that identifies the entity.
        value_column: Column with the value to compare.
        count_column: Optional count column, copied as ``<label>_count`` from
            the groups that have it.
        lower_is_better: Whether a smaller value is better, as for time; False
            for a value such as bandwidth.

    Returns:
        One row per entity: ``key_column``, one value column per group label
        and the columns above. Only a ``key_column`` column when there is
        nothing to compare.
    """
    merged: pl.DataFrame | None = None
    for label, entities in zip(group_labels, group_tables, strict=True):
        columns = [pl.col(key_column), pl.col(value_column).alias(label)]
        if count_column and count_column in entities.columns:
            columns.append(pl.col(count_column).alias(f"{label}_count"))
        group_table = entities.select(columns)
        # An empty group built as pl.DataFrame({key: []}) has no dtype to
        # join on.
        if group_table.schema[key_column] == pl.Null:
            group_table = group_table.with_columns(
                pl.col(key_column).cast(pl.String)
            )
        merged = (
            group_table
            if merged is None
            else merged.join(
                group_table, on=key_column, how="full", coalesce=True
            )
        )

    if merged is None or merged.is_empty():
        return pl.DataFrame({key_column: []})

    fill_nulls = [pl.col(label).fill_null(0.0) for label in group_labels]
    if count_column:
        fill_nulls.extend(
            pl.col(f"{label}_count").fill_null(0)
            for label in group_labels
            if f"{label}_count" in merged.columns
        )
    merged = merged.with_columns(fill_nulls)

    if len(group_labels) == 2:
        baseline = pl.col(group_labels[0])
        candidate = pl.col(group_labels[1])
        numerator, denominator = (
            (baseline, candidate) if lower_is_better else (candidate, baseline)
        )
        merged = merged.with_columns(
            (candidate - baseline).alias("delta"),
            pl.when(baseline.abs() > _NEAR_ZERO)
            .then((candidate - baseline) / baseline * 100.0)
            .otherwise(pl.when(candidate > 0).then(100.0).otherwise(0.0))
            .alias("delta_pct"),
            pl.when(denominator.abs() > _NEAR_ZERO)
            .then(numerator / denominator)
            .otherwise(1.0)
            .alias("speedup"),
        ).sort(pl.col("delta").abs(), descending=True)
    elif len(group_labels) == 1:
        values = pl.col(group_labels[0])
        total = float(merged[group_labels[0]].sum())
        share_pct = (
            (values / total * 100.0) if abs(total) > _NEAR_ZERO else pl.lit(0.0)
        )
        merged = merged.with_columns(share_pct.alias("share_pct")).sort(
            group_labels[0], descending=True
        )
    else:
        merged = merged.sort(group_labels[0], descending=True)

    return merged
