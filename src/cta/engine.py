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


def select_aspects(
    common_formats: set[str], requested: tuple[str, ...] | None
) -> list[str]:
    """Returns the registered aspects to run, in registration order."""
    selected: list[str] = []
    for name, aspect in plugins.ASPECTS.items():
        if requested is not None and name not in requested:
            continue
        if requested is None and not aspect.default_enabled:
            continue
        required = set(aspect.required_formats)
        is_applicable = (
            bool(common_formats & required)
            if aspect.any_of_formats
            else required.issubset(common_formats)
        )
        if is_applicable:
            selected.append(name)
    if requested is not None:
        missing = [name for name in requested if name not in selected]
        if missing:
            raise ValueError(
                f"Requested aspects {missing} not applicable to "
                f"common formats {sorted(common_formats)}"
            )
    return selected


def run_comparison(
    groups: Sequence[models.TrialGroup],
    config: models.AnalysisConfig | None = None,
) -> models.Report:
    """Analyses one group or compares several groups."""
    if not groups:
        raise ValueError("Analysis requires at least 1 trace group")
    config = config or models.AnalysisConfig()
    group_tuple = tuple(groups)
    common_formats = set.intersection(*(g.formats for g in group_tuple))
    if not common_formats:
        formats_by_group = {
            group.label: sorted(group.formats) for group in group_tuple
        }
        raise ValueError(
            "Traces share no supported/common trace format. "
            f"Found: {formats_by_group}"
        )

    store = cache.CacheStore(config.cache_dir)
    results: dict[str, models.AspectResult] = {}
    with cache.table_session():
        tables = ingest_group_tables(group_tuple, store)
        aspect_names = select_aspects(common_formats, config.aspects)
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
        missing = gating.missing_gate_metrics(results, config.gates)
        if missing and not config.allow_missing_gates:
            raise ValueError(
                f"Gate metrics not found in report: {missing} "
                "(typo, or the aspect that reports them did not run). "
                "Use --allow-missing-gates / allow_missing_gates=True "
                "to ignore."
            )
        violations = gating.evaluate_gates(results, config.gates)
    return models.Report(
        mode=mode,
        groups=group_tuple,
        aspects=results,
        diagnoses=diagnoses,
        violations=violations,
        sources=tables,
        config=config,
    )
