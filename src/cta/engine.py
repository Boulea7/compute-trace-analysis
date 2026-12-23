"""The engine: ingests trial groups, runs the aspects, gates and diagnoses.

``run_comparison`` turns pre-built groups and a config into a report; the
entry points in ``cta.api`` build those from paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent import futures
import contextvars
import os
import pathlib
from typing import Literal

from cta import diagnosis
from cta import gating
from cta import models
from cta import plugins
from cta.ingest import cache


def ingest_group_tables(
    groups: Sequence[models.TrialGroup],
    store: cache.CacheStore,
) -> dict[str, list[dict[str, pathlib.Path]]]:
    """Ingests (or fetches from the cache) every artifact of every group.

    Each trial's tables from all of its formats are merged into one map.
    Every table appears under ``<format>.<table>`` and under its bare name;
    when several formats have a table with the same bare name, the first
    format's table keeps it.
    """
    jobs: list[tuple[str, int, str, models.TraceArtifact]] = []
    for group in groups:
        for trial_idx, trial in enumerate(group.trials):
            for trace_format, artifact in trial.artifacts.items():
                jobs.append((group.group_id, trial_idx, trace_format, artifact))

    # Pre-resolve adapters on main thread so registry loading is serialized.
    resolved_jobs = [
        (gid, tidx, fmt, artifact, plugins.ADAPTERS[fmt])
        for gid, tidx, fmt, artifact in jobs
    ]

    results_by_job: list[dict[str, pathlib.Path]]
    workers = min(len(resolved_jobs), max(1, os.cpu_count() or 1))
    if workers > 1:
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    contextvars.copy_context().run,
                    store.get_or_ingest,
                    artifact,
                    adapter,
                )
                for _, _, _, artifact, adapter in resolved_jobs
            ]
            results_by_job = [fut.result() for fut in futs]
    else:
        results_by_job = [
            store.get_or_ingest(artifact, adapter)
            for _, _, _, artifact, adapter in resolved_jobs
        ]

    tables_by_group: dict[str, list[dict[str, pathlib.Path]]] = {
        group.group_id: [{} for _ in group.trials] for group in groups
    }
    for (gid, tidx, fmt, _, _), format_tables in zip(
        resolved_jobs, results_by_job, strict=True
    ):
        merged = tables_by_group[gid][tidx]
        for table_name, table_path in format_tables.items():
            merged[f"{fmt}.{table_name}"] = table_path
            merged.setdefault(table_name, table_path)
    return tables_by_group


def common_tables(
    tables: dict[str, list[dict[str, pathlib.Path]]],
) -> set[str]:
    """Returns bare table names present in every trial of every group."""
    trial_table_sets = [
        {key for key in trial_tables if "." not in key}
        for group_trials in tables.values()
        for trial_tables in group_trials
    ]
    if not trial_table_sets:
        return set()
    return set.intersection(*trial_table_sets)


def _format_matches(
    formats: set[str],
    required_formats: tuple[str, ...],
    any_of_formats: bool,
) -> bool:
    """Returns whether ``formats`` satisfies an aspect's format requirement."""
    required = set(required_formats)
    if any_of_formats:
        return bool(formats & required)
    return required.issubset(formats)


def _tables_match(
    available_tables: set[str],
    required_tables: tuple[str, ...],
    any_of_tables: bool,
) -> bool:
    """Returns whether ``available_tables`` satisfies an aspect's tables."""
    required = set(required_tables)
    if any_of_tables:
        return bool(available_tables & required)
    return required.issubset(available_tables)


def select_aspects(
    common_formats: set[str],
    requested: tuple[str, ...] | None,
    *,
    group_formats: Sequence[set[str]] | None = None,
    shared_tables: set[str] | None = None,
) -> list[str]:
    """Returns the registered aspects to run, in registration order."""
    selected: list[str] = []
    for name, aspect in plugins.ASPECTS.items():
        if requested is not None and name not in requested:
            continue
        if requested is None and not aspect.default_enabled:
            continue
        req_tables = getattr(aspect, "required_tables", ())
        any_tables = getattr(aspect, "any_of_tables", False)
        if shared_tables is not None and req_tables:
            per_group = group_formats or (common_formats,)
            formats_ok = all(
                _format_matches(
                    g_formats,
                    aspect.required_formats,
                    aspect.any_of_formats,
                )
                for g_formats in per_group
            )
            is_applicable = formats_ok and _tables_match(
                shared_tables, req_tables, any_tables
            )
        else:
            is_applicable = _format_matches(
                common_formats,
                aspect.required_formats,
                aspect.any_of_formats,
            )
        if is_applicable:
            selected.append(name)
    if requested is not None:
        missing = [name for name in requested if name not in selected]
        if missing:
            raise ValueError(
                f"Requested aspects {missing} not applicable to "
                f"common formats {sorted(common_formats)}"
                + (
                    f" and common tables {sorted(shared_tables)}"
                    if shared_tables is not None
                    else ""
                )
            )
    return selected


def _check_distinct_ids(groups: Sequence[models.TrialGroup]) -> None:
    """Raises ValueError if two groups share an id.

    Tables are looked up by group id, so a shared id would give both groups
    the tables of the last one.
    """
    labels_by_id: dict[str, list[str]] = {}
    for group in groups:
        labels_by_id.setdefault(group.group_id, []).append(group.label)
    shared = [
        f"'{group_id}' is used by {', '.join(labels)}"
        for group_id, labels in labels_by_id.items()
        if len(labels) > 1
    ]
    if shared:
        raise ValueError(f"Group ids must be unique: {'; '.join(shared)}")


def _check_step_limits(config: models.AnalysisConfig) -> None:
    """Raises ValueError if a step option is out of range."""
    if config.warmup_steps < 0:
        raise ValueError(
            f"warmup_steps must be >= 0, got {config.warmup_steps}"
        )
    if config.max_steps is not None and config.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {config.max_steps}")


def run_comparison(
    groups: Sequence[models.TrialGroup],
    config: models.AnalysisConfig | None = None,
) -> models.Report:
    """Analyses one group or compares several groups.

    Args:
        groups: The groups, baseline first. Their ids must be unique.
        config: The analysis options; None uses the defaults.

    Returns:
        The report.

    Raises:
        ValueError: There are no groups, two groups share an id, the groups
            have no trace format or tables in common, a step option is out
            of range, a requested aspect does not apply, or a gate metric is
            not reported and ``allow_missing_gates`` is False.
    """
    if not groups:
        raise ValueError("Analysis requires at least 1 trace group")
    _check_distinct_ids(groups)
    config = config or models.AnalysisConfig()
    _check_step_limits(config)
    group_tuple = tuple(groups)
    common_formats = set.intersection(*(g.formats for g in group_tuple))
    per_group_formats = [g.formats for g in group_tuple]

    store = cache.CacheStore(config.cache_dir)
    results: dict[str, models.AspectResult] = {}
    with cache.table_session():
        tables = ingest_group_tables(group_tuple, store)
        shared_tables = common_tables(tables)
        aspect_names = select_aspects(
            common_formats,
            config.aspects,
            group_formats=per_group_formats,
            shared_tables=shared_tables,
        )
        if not common_formats and not aspect_names:
            formats_by_group = {
                group.label: sorted(group.formats) for group in group_tuple
            }
            raise ValueError(
                "Traces share no supported/common trace format. "
                f"Found: {formats_by_group}"
            )
        if not aspect_names and config.aspects is None:
            formats_by_group = {
                group.label: sorted(group.formats) for group in group_tuple
            }
            raise ValueError(
                "Traces share no compatible tables for analysis. "
                f"Found formats: {formats_by_group}, "
                f"common tables: {sorted(shared_tables)}"
            )
        aspects_to_run = [
            (name, plugins.ASPECTS[name]) for name in aspect_names
        ]

        workers = min(len(aspects_to_run), max(1, os.cpu_count() or 1))
        if workers > 1:
            with futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    (
                        name,
                        pool.submit(
                            contextvars.copy_context().run,
                            aspect.run,
                            group_tuple,
                            tables,
                            config,
                        ),
                    )
                    for name, aspect in aspects_to_run
                ]
                for name, fut in futs:
                    result = fut.result()
                    if not result.summary.is_empty() or result.details:
                        results[name] = result
        else:
            for name, aspect in aspects_to_run:
                result = aspect.run(group_tuple, tables, config)
                if not result.summary.is_empty() or result.details:
                    results[name] = result

    mode: Literal["single", "pair", "multi"]
    if len(group_tuple) == 1:
        mode = "single"
    elif len(group_tuple) == 2:
        mode = "pair"
    else:
        mode = "multi"
    diagnoses = diagnosis.diagnose_bottleneck_shifts(group_tuple, results)
    violations: list[models.GateViolation] = []
    if len(group_tuple) >= 2:
        labels = [group.label for group in group_tuple]
        missing = gating.missing_gate_metrics(results, config.gates)
        if missing and not config.allow_missing_gates:
            raise ValueError(
                f"Gate metrics not found in report: {missing} "
                "(typo, or the aspect that reports them did not run). "
                "Use --allow-missing-gates / allow_missing_gates=True "
                "to ignore."
            )
        unchecked = gating.unevaluated_gate_details(
            results, config.gates, labels
        )
        if unchecked and not config.allow_missing_gates:
            raise ValueError(
                "Gate metrics without a change to check: "
                + "; ".join(unchecked)
                + ". Use --allow-missing-gates / allow_missing_gates=True "
                "to ignore."
            )
        violations = gating.evaluate_gates(results, config.gates, labels)
    return models.Report(
        mode=mode,
        groups=group_tuple,
        aspects=results,
        diagnoses=diagnoses,
        violations=violations,
        sources=tables,
        config=config,
    )
