"""Aspect ``critical_path``: graph size, depth, critical path and slack."""

from __future__ import annotations

import pathlib

import polars as pl

from cta import models
from cta import plugins
from cta.analysis import dag
from cta.analysis import stats
from cta.aspects.distributed import graph_tables


@plugins.register_aspect(
    "critical_path",
    title="DAG Structure & Critical Path",
    required_formats=graph_tables.FORMATS,
    any_of_formats=True,
    required_tables=("nodes", "edges", "traffic"),
)
class CriticalPathAspect(plugins.Aspect):
    """Compares the execution DAG's size, depth, critical path and slack.

    Attributes:
        name: Aspect key used by ``--aspects`` and in reports.
        title: Report heading.
        required_formats: Formats that provide an execution graph.
        any_of_formats: Whether one of ``required_formats`` is enough.
    """

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Compares the critical path of each trial's DAG across the groups.

        Args:
            groups: Trial groups to compare, baseline first.
            tables: Per group id, one mapping of table key to Parquet path
                per trial.
            config: Comparison settings; only the significance level is
                used.

        A trace without durations, such as a PyTorch host trace captured
        without Kineto, gives only the graph's size and depth.

        Returns:
            Summary metrics, with ``cp_other_us`` for the path's time in
            ops that are neither compute nor communication (``memory``,
            ``storage`` and the rest), plus the shares of the critical path
            spent in compute, communication and other ops as scalars. A
            group whose critical path is 0 has no shares.
        """
        labels = [group.label for group in groups]
        trials: list[dict[str, list[float]]] = []
        scalars: dict[str, dict[str, float]] = {}

        for group in groups:
            metric_values: dict[str, list[float]] = {
                "critical_path_us": [],
                "cp_compute_us": [],
                "cp_exposed_comm_us": [],
                "cp_other_us": [],
                "cp_comm_mb": [],
                "dag_depth": [],
                "num_nodes": [],
                "num_edges": [],
                "mean_slack_us": [],
                "zero_slack_pct": [],
            }
            for table_paths in tables[group.group_id]:
                nodes, edges, _ = graph_tables.read_graph_tables(table_paths)
                missing = nodes["duration_ns"].null_count()
                timed = nodes.height == 0 or missing < nodes.height
                if not timed:
                    nodes = nodes.with_columns(
                        pl.col("duration_ns").fill_null(0)
                    )
                dag_stats = dag.solve_distributed_dag(nodes, edges)
                metric_values["dag_depth"].append(float(dag_stats.dag_depth))
                metric_values["num_nodes"].append(float(dag_stats.num_nodes))
                metric_values["num_edges"].append(float(dag_stats.num_edges))
                if not timed:
                    continue
                metric_values["critical_path_us"].append(
                    dag_stats.critical_path_ns / 1e3
                )
                metric_values["cp_compute_us"].append(
                    dag_stats.cp_compute_ns / 1e3
                )
                metric_values["cp_exposed_comm_us"].append(
                    dag_stats.cp_exposed_comm_ns / 1e3
                )
                metric_values["cp_other_us"].append(
                    max(
                        0.0,
                        dag_stats.critical_path_ns
                        - dag_stats.cp_compute_ns
                        - dag_stats.cp_exposed_comm_ns,
                    )
                    / 1e3
                )
                metric_values["cp_comm_mb"].append(
                    dag_stats.cp_comm_bytes / 1e6
                )
                metric_values["mean_slack_us"].append(
                    dag_stats.mean_slack_ns / 1e3
                )
                metric_values["zero_slack_pct"].append(
                    dag_stats.zero_slack_ratio * 100.0
                )
            trials.append(metric_values)
            path_us = sum(metric_values["critical_path_us"])
            if path_us <= 0.0:
                continue
            scalars[group.label] = {
                "share_Compute": sum(metric_values["cp_compute_us"]) / path_us,
                "share_Exposed-Comm": sum(metric_values["cp_exposed_comm_us"])
                / path_us,
                "share_Other": sum(metric_values["cp_other_us"]) / path_us,
            }

        summary = stats.compare_scalar_metrics(
            [
                ("critical_path_us", "us", True),
                ("cp_compute_us", "us", True),
                ("cp_exposed_comm_us", "us", True),
                ("cp_other_us", "us", True),
                ("cp_comm_mb", "MB", True),
                ("dag_depth", "nodes", True),
                ("num_nodes", "count", True),
                ("num_edges", "count", True),
                ("mean_slack_us", "us", False),
                ("zero_slack_pct", "%", True),
            ],
            labels,
            trials,
            alpha=config.alpha,
        )
        return models.AspectResult(
            name=self.name,
            title=self.title,
            summary=summary,
            scalars=scalars,
        )
