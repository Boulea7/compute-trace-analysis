"""The ``cpu`` aspect: CPU function hotspots, call counts and sampling stats."""

from __future__ import annotations

import pathlib

import numpy as np
import polars as pl

from cta import models
from cta import plugins
from cta.analysis import stats
from cta.ingest import cache


def _read_cpu_table(
    table_paths: dict[str, pathlib.Path], config: models.AnalysisConfig
) -> pl.DataFrame:
    """Reads one trial's ``cpu_functions`` table and filters by rank."""
    path = table_paths.get("cta.cpu_functions") or table_paths.get(
        "cpu_functions"
    )
    if path is None:
        return pl.DataFrame()
    df = cache.read_table(path)
    if config.ranks is not None and df.height and "rank" in df.columns:
        df = df.filter(pl.col("rank").is_in(list(config.ranks)))
    return df


def _mean_over_trials(
    frames: list[pl.DataFrame],
    key: str,
    value_column: str,
    count_column: str | None = None,
) -> pl.DataFrame:
    """Averages per-trial entity frames by ``key``."""
    if not frames:
        cols: dict[str, list[object]] = {key: [], value_column: []}
        if count_column is not None:
            cols[count_column] = []
        return pl.DataFrame(cols)
    aggs = [pl.col(value_column).mean()]
    if count_column is not None:
        aggs.append(pl.col(count_column).mean().round(0).cast(pl.Int64))
    return pl.concat(frames).group_by(key).agg(aggs)


@plugins.register_aspect(
    "cpu",
    title="CPU Function Hotspots & Call Profile",
    required_formats=("cta",),
    any_of_formats=True,
    required_tables=("cpu_functions",),
)
class CpuAspect(plugins.Aspect):
    """Compares CPU self/cumulative time, call counts and sample hotspots.

    Attributes:
        name: Aspect key used by ``--aspects`` and in reports.
        title: Report heading.
        required_formats: Formats that can provide ``cpu_functions``.
        any_of_formats: Whether one of ``required_formats`` is enough.
        required_tables: Canonical tables needed to run this aspect.
        any_of_tables: Whether one of ``required_tables`` is enough.
    """

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Compares CPU function tables across the trial groups.

        Args:
            groups: Trial groups to compare, baseline first.
            tables: Per group id, one mapping of table key to Parquet path
                per trial.
            config: Comparison settings: rank filter and significance level.

        Returns:
            Summary metrics plus ``by_function``, ``by_cum_time`` and
            ``by_module`` detail tables.
        """
        labels = [group.label for group in groups]
        trials: list[dict[str, list[float]]] = []
        func_totals: list[pl.DataFrame] = []
        cum_totals: list[pl.DataFrame] = []
        module_totals: list[pl.DataFrame] = []
        any_calls = False
        any_samples = False

        for group in groups:
            metric_values: dict[str, list[float]] = {
                "total_cpu_ms": [],
                "total_calls": [],
                "total_samples": [],
                "unique_functions": [],
                "top1_share_pct": [],
                "top5_share_pct": [],
            }
            trial_funcs: list[pl.DataFrame] = []
            trial_cums: list[pl.DataFrame] = []
            trial_modules: list[pl.DataFrame] = []

            for table_paths in tables[group.group_id]:
                df = _read_cpu_table(table_paths, config)
                if df.is_empty():
                    continue
                per_rank_ns = (
                    df.group_by("rank")
                    .agg(pl.col("self_ns").sum().alias("ns"))["ns"]
                    .to_numpy()
                )
                total_self_ns = float(df["self_ns"].to_numpy().sum())
                total_cpu_ms = float(np.mean(per_rank_ns) / 1e6)
                total_calls = int(df["calls"].to_numpy().sum())
                total_samples = int(df["samples"].to_numpy().sum())

                metric_values["total_cpu_ms"].append(total_cpu_ms)
                if total_calls > 0:
                    any_calls = True
                    metric_values["total_calls"].append(float(total_calls))
                if total_samples > 0:
                    any_samples = True
                    metric_values["total_samples"].append(float(total_samples))

                by_name = df.group_by("name").agg(
                    (pl.col("self_ns").sum().cast(pl.Float64) / 1e6).alias(
                        "self_ms"
                    ),
                    (pl.col("cum_ns").max().cast(pl.Float64) / 1e6).alias(
                        "cum_ms"
                    ),
                    pl.col("calls").sum().alias("calls"),
                    pl.col("samples").sum().alias("samples"),
                )
                metric_values["unique_functions"].append(float(by_name.height))

                if total_self_ns > 0:
                    sorted_self = (
                        by_name["self_ms"]
                        .sort(descending=True)
                        .to_numpy()
                        .astype(np.float64)
                    )
                    denom_ms = total_self_ns / 1e6
                    metric_values["top1_share_pct"].append(
                        float(sorted_self[:1].sum() / denom_ms * 100.0)
                    )
                    metric_values["top5_share_pct"].append(
                        float(sorted_self[:5].sum() / denom_ms * 100.0)
                    )

                trial_funcs.append(
                    by_name.select("name", "self_ms", "calls", "samples")
                )
                trial_cums.append(by_name.select("name", "cum_ms"))
                by_mod = (
                    df.with_columns(
                        pl.when(pl.col("module") == "")
                        .then(pl.lit("(unknown)"))
                        .otherwise(pl.col("module"))
                        .alias("module")
                    )
                    .group_by("module")
                    .agg(
                        (pl.col("self_ns").sum().cast(pl.Float64) / 1e6).alias(
                            "self_ms"
                        )
                    )
                )
                trial_modules.append(by_mod)

            trials.append(metric_values)
            if trial_funcs:
                func_totals.append(
                    pl.concat(trial_funcs)
                    .group_by("name")
                    .agg(
                        pl.col("self_ms").mean(),
                        pl.col("calls").mean().round(0).cast(pl.Int64),
                        pl.col("samples").mean().round(0).cast(pl.Int64),
                    )
                )
            else:
                func_totals.append(
                    pl.DataFrame(
                        {"name": [], "self_ms": [], "calls": [], "samples": []}
                    )
                )
            cum_totals.append(_mean_over_trials(trial_cums, "name", "cum_ms"))
            module_totals.append(
                _mean_over_trials(trial_modules, "module", "self_ms")
            )

        specs: list[tuple[str, str, bool]] = [("total_cpu_ms", "ms", True)]
        if any_calls:
            specs.append(("total_calls", "calls", True))
        if any_samples:
            specs.append(("total_samples", "samples", True))
        specs.extend(
            [
                ("unique_functions", "count", False),
                ("top1_share_pct", "%", True),
                ("top5_share_pct", "%", True),
            ]
        )
        summary = stats.compare_scalar_metrics(
            specs, labels, trials, alpha=config.alpha
        )
        count_col = (
            "calls" if any_calls else ("samples" if any_samples else None)
        )
        details: dict[str, pl.DataFrame] = {}
        if any(frame.height for frame in func_totals):
            details["by_function"] = stats.compare_entity_tables(
                labels,
                func_totals,
                key_column="name",
                value_column="self_ms",
                count_column=count_col,
            )
        if any(frame.height for frame in cum_totals):
            details["by_cum_time"] = stats.compare_entity_tables(
                labels,
                cum_totals,
                key_column="name",
                value_column="cum_ms",
            )
        if any(frame.height for frame in module_totals):
            details["by_module"] = stats.compare_entity_tables(
                labels,
                module_totals,
                key_column="module",
                value_column="self_ms",
            )
        return models.AspectResult(
            name=self.name, title=self.title, summary=summary, details=details
        )
