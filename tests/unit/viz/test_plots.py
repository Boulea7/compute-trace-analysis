"""Tests for ``cta.viz``: plot kinds, Matplotlib rendering and CLI plotting.

Covers the plot-kind registry and spec files, the raw tables that feed plots,
Matplotlib rendering, ``cta plot`` on the command line, and the manifest
``plots:`` block.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any
import warnings

import polars as pl
import pytest
from typer import testing

import cta
from cta import models
from cta import viz
from cta.cli import app as cli_app
from cta.viz import context
from cta.viz import registry as viz_registry

REAL_DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"


def _kineto_trace(
    path: pathlib.Path, *, steps: int = 6, slowdown_us: float = 0.0
) -> pathlib.Path:
    """Writes a one-rank Kineto trace with a GEMM and an NCCL kernel per step.

    Args:
        path: File to write.
        steps: Number of `ProfilerStep#i` ranges.
        slowdown_us: Step i and its GEMM kernel last `slowdown_us * i`
            microseconds longer.

    Returns:
        `path`.
    """
    events: list[dict[str, Any]] = []
    for i in range(steps):
        step_start_us = i * 1000.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"ProfilerStep#{i}",
                "ts": step_start_us,
                "dur": 500.0 + slowdown_us * i,
                "pid": 1,
                "tid": 1,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "ts": step_start_us + 10,
                "dur": 3.0,
                "pid": 1,
                "tid": 1,
                "args": {"correlation": 2 * i},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "gemm",
                "ts": step_start_us + 20,
                "dur": 100.0 + slowdown_us * i,
                "pid": 0,
                "tid": 7,
                "args": {"correlation": 2 * i, "device": 0, "stream": 7},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ncclDevKernel_AllReduce",
                "ts": step_start_us + 200,
                "dur": 50.0,
                "pid": 0,
                "tid": 8,
                "args": {"correlation": 2 * i + 1, "device": 0, "stream": 8},
            }
        )
    path.write_text(
        json.dumps({"traceEvents": events, "distributedInfo": {"rank": 0}})
    )
    return path


@pytest.fixture()
def pair(tmp_path: pathlib.Path) -> models.Report:
    """Returns a report comparing a baseline trace with a slower candidate.

    The groups are labelled "base" and "cand"; candidate step i is 40*i us
    slower.
    """
    base_path = _kineto_trace(tmp_path / "a.json")
    cand_path = _kineto_trace(tmp_path / "b.json", slowdown_us=40.0)
    return cta.compare(
        base_path, cand_path, labels=["base", "cand"], cache_dir=tmp_path / "c"
    )


def test_registry_documents_every_kind_and_rejects_unknown_options() -> None:
    kinds_by_name = {kind.name: kind for kind in viz.kind_catalog()}
    assert {
        "breakdown",
        "step_trace",
        "timeline",
        "waterfall",
        "history",
        "kernel_drift",
        "straggler",
        "power_trace",
    } <= set(kinds_by_name)
    assert all(
        kind.title and kind.group and kind.needs is not None
        for kind in kinds_by_name.values()
    )
    with pytest.raises(ValueError, match=r"did you mean 'rolling'"):
        viz_registry.resolve_options(kinds_by_name["step_trace"], {"rollin": 3})
    with pytest.raises(
        ValueError,
        match="Unknown plot kind 'step_tracee'.*Did you mean 'step_trace'",
    ):
        viz.PlotSpec.from_dict({"kind": "step_tracee"})


def test_spec_file_roundtrip_and_coercion(tmp_path: pathlib.Path) -> None:
    spec_path = tmp_path / "p.yaml"
    spec_path.write_text(
        "plots:\n"
        "  - kind: step_trace\n"
        "    rolling: '7'\n"
        "    steps: '1:4'\n"
        "  - {kind: pareto, top_k: 5}\n"
    )
    plot_specs = viz.load_specs(spec_path)
    first_kind = viz.kind_catalog()[0]
    assert [plot_spec.kind for plot_spec in plot_specs] == [
        "step_trace",
        "pareto",
    ]
    assert first_kind
    step_trace_options = viz_registry.resolve_options(
        viz_registry.get_kind("step_trace"), plot_specs[0].options
    )
    assert step_trace_options["steps"] == (1, 4)


def test_raw_tables_are_per_rank_relative_and_honour_slicing(
    tmp_path: pathlib.Path,
) -> None:
    report = cta.analyze(
        _kineto_trace(tmp_path / "a.json"),
        label="a",
        warmup_steps=2,
        cache_dir=tmp_path / "c",
    )
    ctx = context.DataContext(report)
    steps = ctx.frame("steps")
    kernels = ctx.frame("kernels")
    # The warm-up steps are gone and time restarts at 0.
    assert steps["idx"].to_list() == [0, 1, 2, 3]
    assert steps["t_ms"].min() == 0.0
    expected_columns = {
        "label",
        "trial",
        "duration_ms",
        "t_ms",
        "end_ms",
        "idx",
    }
    assert expected_columns <= set(kernels.columns)
    sliced_kernels = ctx.frame("kernels", {"steps": (1, 3)})
    assert sliced_kernels["idx"].unique().sort().to_list() == [1, 2]
    with pytest.raises(
        viz_registry.NotApplicableError, match="not in this report"
    ):
        ctx.frame("jtop")


@pytest.mark.parametrize(
    "kind",
    [
        "step_trace",
        "step_dist",
        "step_compare",
        "timeline",
        "overlap_timeline",
        "stream_util",
        "pareto",
        "family_share",
        "kernel_scatter",
        "waterfall",
        "scorecard",
        "sweep",
        "kernel_drift",
        "breakdown",
        "topk",
        "metric_trace",
        "metric_dist",
        "category_compare",
        "execution_heatmap",
        "metric_correlation",
    ],
)
def test_kinds_build_and_render_with_matplotlib(
    pair: models.Report, kind: str, tmp_path: pathlib.Path
) -> None:
    ctx = context.DataContext(pair)
    png_path = tmp_path / f"{kind}.png"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chart, _ = viz.build_chart(ctx, kind)
        pair.plot(kind=kind, path=png_path)
    assert chart.panels
    assert png_path.stat().st_size > 1000


def test_step_trace_flags_a_drifting_run(tmp_path: pathlib.Path) -> None:
    report = cta.analyze(
        _kineto_trace(tmp_path / "a.json", steps=12, slowdown_us=60.0),
        label="drift",
        cache_dir=tmp_path / "c",
    )
    chart, _ = viz.build_chart(context.DataContext(report), "step_trace")
    assert "drifts" in chart.notes
    assert any(
        "trend" in (trace.name or "") for trace in chart.panels[0].traces
    )


def test_inapplicable_plots_raise_not_applicable_which_is_a_value_error(
    pair: models.Report,
) -> None:
    inapplicable_kinds = (
        "power_trace",
        "rank_heatmap",
        "straggler",
        "roofline",
        "gates",
        "history",
    )
    for kind in inapplicable_kinds:
        with pytest.raises(ValueError):
            pair.plot(kind=kind)
    with pytest.raises(viz_registry.NotApplicableError):
        viz.build_chart(context.DataContext(pair), "power_trace")


def test_waterfall_adds_up(pair: models.Report) -> None:
    chart, _ = viz.build_chart(context.DataContext(pair), "waterfall")
    totals = chart.panels[0].traces[0]
    total_values = totals.y or [0]
    assert len(totals.x or []) >= 3
    # The candidate is slower than the baseline.
    assert total_values[-1] > total_values[0]


def test_gates_plot_uses_configured_thresholds(tmp_path: pathlib.Path) -> None:
    base_path = _kineto_trace(tmp_path / "a.json")
    cand_path = _kineto_trace(tmp_path / "b.json", slowdown_us=60.0)
    report = cta.compare(
        base_path,
        cand_path,
        gates={"mean_step_ms": 5.0},
        cache_dir=tmp_path / "c",
        labels=["a", "b"],
    )
    chart, _ = viz.build_chart(context.DataContext(report), "gates")
    bar_names = [
        trace.name for trace in chart.panels[0].traces if trace.mark == "barh"
    ]
    assert bar_names == ["violated"]


def _write_history_reports(
    root: pathlib.Path, candidate_step_ms: list[float]
) -> str:
    """Writes one saved `report.json` per value, as a history of runs.

    Args:
        root: Directory that gets one `runNN` subdirectory per report.
        candidate_step_ms: The candidate's `mean_step_ms` in each report, one
            day apart.

    Returns:
        A glob pattern that matches every written report.
    """
    for i, step_ms in enumerate(candidate_step_ms):
        run_dir = root / f"run{i:02d}"
        run_dir.mkdir(parents=True)
        latency_row = {
            "metric": "mean_step_ms",
            "baseline": 1.0,
            "candidate": step_ms,
        }
        saved_report = {
            "created_at": f"2026-01-{i + 1:02d}T00:00:00+00:00",
            "groups": ["a", "b"],
            "aspects": {"latency": [latency_row]},
        }
        (run_dir / "report.json").write_text(json.dumps(saved_report))
    return str(root / "*" / "report.json")


def test_history_control_chart_flags_the_regression(
    tmp_path: pathlib.Path,
) -> None:
    pattern = _write_history_reports(
        tmp_path, [10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0, 15.0]
    )
    chart, _ = viz.build_chart(
        context.DataContext(None, history=pattern), "history"
    )
    flagged = [
        trace for trace in chart.panels[0].traces if trace.name == "regression"
    ]
    assert flagged
    assert len(flagged[0].y or []) == 1
    assert (flagged[0].y or [0])[0] == 15.0
    assert "latest 15" in chart.notes
    empty_history = str(tmp_path / "nothing" / "*.json")
    with pytest.raises(
        viz_registry.NotApplicableError, match="need at least 3"
    ):
        viz.build_chart(
            context.DataContext(None, history=empty_history), "history"
        )


def test_report_json_carries_created_at_for_history(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    pair.export(tmp_path / "r", formats=["json"])
    saved_report = json.loads((tmp_path / "r" / "report.json").read_text())
    assert saved_report["created_at"] and saved_report["cta_version"]


def test_cli_list_kinds_spec_and_errors(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    cli_runner = testing.CliRunner()
    figures_dir = tmp_path / "f"
    cache_dir = tmp_path / "c"
    result = cli_runner.invoke(cli_app.app, ["plot", "--list-kinds"])
    assert result.exit_code == 0
    assert "kernel_drift" in result.output
    assert "history" in result.output
    base_path = _kineto_trace(tmp_path / "a.json")
    cand_path = _kineto_trace(tmp_path / "b.json", slowdown_us=40.0)
    spec_path = tmp_path / "s.yaml"
    spec_path.write_text(
        "- {kind: step_dist, mode: hist}\n"
        "- {kind: pareto, top_k: 3, name: top3}\n"
    )
    result = cli_runner.invoke(
        cli_app.app,
        [
            "plot",
            str(base_path),
            str(cand_path),
            "--spec",
            str(spec_path),
            "-o",
            str(figures_dir),
            "-f",
            "png",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (figures_dir / "step_dist.png").exists()
    assert (figures_dir / "top3.png").exists()
    result = cli_runner.invoke(
        cli_app.app,
        [
            "plot",
            str(base_path),
            "--kind",
            "step_trace",
            "-O",
            "rollin=3",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert result.exit_code == 2
    assert "not accepted" in result.output
    history_pattern = _write_history_reports(
        tmp_path / "h", [10, 10.1, 9.9, 10, 10.2]
    )
    result = cli_runner.invoke(
        cli_app.app,
        [
            "plot",
            "--kind",
            "history",
            "--history",
            history_pattern,
            "-o",
            str(figures_dir),
            "-f",
            "png",
        ],
    )
    assert result.exit_code == 0
    assert (figures_dir / "history.png").exists()


def test_manifest_plots_block(tmp_path: pathlib.Path) -> None:
    from cta.ingest import manifest

    trace_path = _kineto_trace(tmp_path / "a.json")
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        f"groups:\n  - {{id: a, label: A, path: {trace_path}}}\n"
        f"config: {{cache_dir: {tmp_path / 'c'}}}\n"
        "plots:\n  - {kind: step_trace, rolling: 3}\n"
    )
    _, config = manifest.load_manifest(manifest_path)
    assert config.plots == [{"kind": "step_trace", "rolling": 3}]
    figures_dir = tmp_path / "f"
    result = testing.CliRunner().invoke(
        cli_app.app,
        ["plot", "-m", str(manifest_path), "-o", str(figures_dir), "-f", "png"],
    )
    assert result.exit_code == 0
    assert (figures_dir / "step_trace.png").exists()


@pytest.mark.skipif(
    not (REAL_DATA_DIR / "e").exists(),
    reason="real DDP fixtures not generated",
)
def test_real_ddp_rank_plots(tmp_path: pathlib.Path) -> None:
    report = cta.analyze(
        REAL_DATA_DIR / "e", label="ddp", cache_dir=tmp_path / "c"
    )
    for kind in ("rank_heatmap", "straggler", "timeline", "step_trace"):
        chart, _ = viz.build_chart(context.DataContext(report), kind)
        assert chart.panels
    kernels = context.DataContext(report).frame("kernels")
    earliest_by_rank = kernels.group_by("rank").agg(pl.col("t_ms").min())
    assert earliest_by_rank.filter(pl.col("t_ms") < 0).is_empty()


def test_steps_only_bundle_gets_the_same_warmup_slicing_as_the_aspects(
    tmp_path: pathlib.Path,
) -> None:
    from tests._fixtures import trtexec

    timing_path = tmp_path / "timing.json"
    trtexec.write_timing(timing_path, queries=12)
    report = cta.analyze(
        timing_path, label="trt", warmup_steps=2, cache_dir=tmp_path / "c"
    )
    latency = report.to_polars("latency")
    rows_by_metric = {
        row["metric"]: row for row in latency.iter_rows(named=True)
    }
    steps = context.DataContext(report).frame("steps")
    assert steps.height == int(rows_by_metric["total_steps"]["trt"])


def test_multi_trial_groups_keep_trials_apart(tmp_path: pathlib.Path) -> None:
    report = cta.analyze(
        [
            _kineto_trace(tmp_path / "a.json", steps=5),
            _kineto_trace(tmp_path / "b.json", steps=5, slowdown_us=30.0),
        ],
        label="g",
        cache_dir=tmp_path / "c",
    )
    ctx = context.DataContext(report)
    chart, _ = viz.build_chart(ctx, "step_trace")
    step_lines = [
        trace
        for trace in chart.panels[0].traces
        if trace.mark == "line"
        and "rolling" not in (trace.name or "")
        and "trend" not in (trace.name or "")
    ]
    # One line per trial: idx restarts per trial, so merging would zig-zag.
    line_names = sorted(trace.name or "" for trace in step_lines)
    assert line_names == ["g #0", "g #1"]
    assert all(
        list(trace.x or []) == sorted(trace.x or []) for trace in step_lines
    )
    timeline, _ = viz.build_chart(ctx, "timeline")
    lanes = {y for trace in timeline.panels[0].traces for y in trace.y or []}
    assert lanes == {
        "t0/r0/gpu0/s7",
        "t0/r0/gpu0/s8",
        "t1/r0/gpu0/s7",
        "t1/r0/gpu0/s8",
    }


def test_ncu_plots_do_not_pool_groups(tmp_path: pathlib.Path) -> None:
    from tests._fixtures import ncu

    base_path = tmp_path / "a.csv"
    cand_path = tmp_path / "b.csv"
    ncu.write_csv(base_path)
    ncu.write_csv(cand_path, gemm_dur_ns=250_000.0)
    report = cta.compare(
        base_path, cand_path, labels=["base", "cand"], cache_dir=tmp_path / "c"
    )
    ctx = context.DataContext(report)
    kernel_counts = ctx.frame("ncu_kernels").group_by("label").len()
    kernels_per_label = kernel_counts.sort("label")["len"].to_list()
    for kind in ("ncu_util", "stalls", "occupancy"):
        chart, _ = viz.build_chart(ctx, kind)
        assert [panel.title for panel in chart.panels] == ["base", "cand"]
    util_chart, _ = viz.build_chart(ctx, "ncu_util")
    # Kernel ids restart per report, so both groups keep all their kernels.
    plotted_per_label = [
        len(panel.traces[0].y or []) for panel in util_chart.panels
    ]
    assert plotted_per_label == kernels_per_label


def _two_gpu_trace(path: pathlib.Path, steps: int = 8) -> pathlib.Path:
    """Writes a one-rank Kineto trace in which two GPUs run a kernel per step.

    In every step device 0 runs a 100 us kernel and device 1 a 300 us one.

    Args:
        path: File to write.
        steps: Number of `ProfilerStep#i` ranges.

    Returns:
        `path`.
    """
    events: list[dict[str, Any]] = []
    for i in range(steps):
        step_start_us = i * 1000.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"ProfilerStep#{i}",
                "ts": step_start_us,
                "dur": 600.0,
                "pid": 1,
                "tid": 1,
            }
        )
        for device, duration_us in ((0, 100.0), (1, 300.0)):
            correlation = 2 * i + device
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "cudaLaunchKernel",
                    "ts": step_start_us + 10 + device,
                    "dur": 2.0,
                    "pid": 1,
                    "tid": 1,
                    "args": {"correlation": correlation},
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": f"gemm_d{device}",
                    "ts": step_start_us + 20,
                    "dur": duration_us,
                    "pid": device,
                    "tid": 7,
                    "args": {
                        "correlation": correlation,
                        "device": device,
                        "stream": 7,
                    },
                }
            )
    path.write_text(
        json.dumps({"traceEvents": events, "distributedInfo": {"rank": 0}})
    )
    return path


def _metric_value(report: models.Report, metric: str) -> float:
    """Returns the first group's value of a metric from the aspect summaries.

    Args:
        report: The report to read.
        metric: Name of the metric row.

    Returns:
        The value in the first group's column of the first aspect summary
        that has a `metric` row.

    Raises:
        KeyError: No aspect summary has the metric.
    """
    for aspect in report.aspects.values():
        summary = aspect.summary
        if metric in summary["metric"].to_list():
            row = summary.filter(pl.col("metric") == metric).row(0, named=True)
            return float(row[report.groups[0].label])
    raise KeyError(metric)


def test_device_and_rank_filters_reach_metrics_and_plots(
    tmp_path: pathlib.Path,
) -> None:
    trace_path = _two_gpu_trace(tmp_path / "t.json")
    full_report = cta.analyze(trace_path, label="g", cache_dir=tmp_path / "c")
    device1_report = cta.analyze(
        trace_path, label="g", devices=[1], cache_dir=tmp_path / "c"
    )
    assert _metric_value(full_report, "kernel_launches") == 16.0
    assert _metric_value(device1_report, "kernel_launches") == 8.0
    assert _metric_value(device1_report, "total_kernel_ms") == pytest.approx(
        8 * 0.3
    )
    # Plots over the raw tables see the same slice.
    device1_kernels = context.DataContext(device1_report).frame("kernels")
    assert set(device1_kernels["device"].to_list()) == {1}
    # There is no rank 3: the slice is empty, which must not crash.
    missing_rank_report = cta.analyze(
        trace_path, label="g", ranks=[3], cache_dir=tmp_path / "c"
    )
    assert (
        "kernels" not in missing_rank_report.aspects
        or _metric_value(missing_rank_report, "kernel_launches") == 0.0
    )


def test_trace_analysis_catalog_registration() -> None:
    """All five trace analysis kinds are in the catalog."""
    catalog = {kind.name: kind for kind in viz_registry.kind_catalog()}
    expected_kinds = {
        "metric_trace": ("timeline", ("metric_timeseries", "time_series")),
        "metric_dist": ("overview", ("dist", "distribution", "distributions")),
        "category_compare": ("compare", ("cat_compare", "categorical_bars")),
        "execution_heatmap": (
            "distributed",
            ("exec_heatmap", "rank_time_heatmap"),
        ),
        "metric_correlation": (
            "compare",
            ("correlation", "metric_corr", "corr"),
        ),
    }
    for name, (group, aliases) in expected_kinds.items():
        assert name in catalog, f"{name} not in catalog"
        kind = catalog[name]
        assert kind.group == group
        assert set(kind.aliases) == set(aliases)
        assert len(kind.options) >= 5


def test_trace_analysis_svg_and_png(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    """All five kinds render to PNG and SVG."""
    ctx = context.DataContext(pair)
    kinds = (
        "metric_trace",
        "metric_dist",
        "category_compare",
        "execution_heatmap",
        "metric_correlation",
    )
    for kind in kinds:
        chart, opts = viz.build_chart(ctx, kind)
        assert chart.panels
        png_path = tmp_path / f"{kind}.png"
        svg_path = tmp_path / f"{kind}.svg"

        viz.render_chart(chart, opts, png_path)
        assert png_path.stat().st_size > 1000

        viz.render_chart(chart, opts, svg_path)
        assert svg_path.stat().st_size > 500
        svg_content = svg_path.read_text()
        assert "<svg" in svg_content


def test_trace_analysis_options_and_modes(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    """Options and modes of the new plots change what is drawn."""
    ctx = context.DataContext(pair)

    # metric_dist across all 4 modes
    for mode in ("hist", "ecdf", "box", "percentile"):
        chart, _ = viz.build_chart(
            ctx,
            "metric_dist",
            {"mode": mode, "bins": 20, "density": True},
        )
        assert chart.panels
        assert chart.panels[0].traces
        pair.plot(
            kind="metric_dist",
            mode=mode,
            path=tmp_path / f"dist_{mode}.png",
        )
        assert (tmp_path / f"dist_{mode}.png").stat().st_size > 1000

    # category_compare horizontal, stacked, normalized, different aggs
    chart, _ = viz.build_chart(
        ctx,
        "category_compare",
        {
            "orientation": "h",
            "stack": True,
            "normalize": True,
            "agg": "mean",
            "top_k": 5,
            "sort": "asc",
        },
    )
    assert chart.panels[0].traces
    assert chart.panels[0].traces[0].mark == "barh"
    assert chart.panels[0].stacked

    # execution_heatmap with time bins and log scale
    chart, _ = viz.build_chart(
        ctx,
        "execution_heatmap",
        {"x": "time", "y": "stream", "bins": 30, "zscale": "log"},
    )
    assert chart.panels
    assert chart.panels[0].traces[0].mark == "heatmap"

    # metric_trace with rolling median and downsampling
    chart, _ = viz.build_chart(
        ctx,
        "metric_trace",
        {"rolling": 3, "downsample": 100, "by": "category", "unit": "s"},
    )
    assert chart.panels[0].traces
    assert any("median" in (t.name or "") for t in chart.panels[0].traces)

    # metric_correlation with trend line and annotations
    chart, _ = viz.build_chart(
        ctx,
        "metric_correlation",
        {"trend": True, "annotate_top": 2, "logx": False, "logy": False},
    )
    assert chart.panels[0].traces
    has_trend = any(
        "trend" in (t.name or "").lower() for t in chart.panels[0].traces
    )
    assert has_trend
    assert chart.notes
    assert "Pearson" in chart.notes


@pytest.mark.skipif(
    not (REAL_DATA_DIR / "e").exists(),
    reason="real DDP fixtures not generated",
)
def test_trace_analysis_real_ddp_data(tmp_path: pathlib.Path) -> None:
    """The five kinds draw from real DDP trace data."""
    report = cta.analyze(
        REAL_DATA_DIR / "e", label="ddp", cache_dir=tmp_path / "c"
    )
    ctx = context.DataContext(report)
    kinds = (
        "metric_trace",
        "metric_dist",
        "category_compare",
        "execution_heatmap",
        "metric_correlation",
    )
    for kind in kinds:
        chart, opts = viz.build_chart(ctx, kind)
        assert chart.panels
        png_path = tmp_path / f"real_{kind}.png"
        viz.render_chart(chart, opts, png_path)
        assert png_path.stat().st_size > 1000


def test_trace_analysis_two_gpu_trace(tmp_path: pathlib.Path) -> None:
    """The execution heatmap covers both devices of a two-GPU trace."""
    trace_path = _two_gpu_trace(tmp_path / "two_gpu.json")
    report = cta.analyze(trace_path, label="two_gpu", cache_dir=tmp_path / "c")
    ctx = context.DataContext(report)

    chart, opts = viz.build_chart(
        ctx, "execution_heatmap", {"y": "device", "x": "step"}
    )
    assert chart.panels
    assert len(chart.panels[0].traces[0].y or []) == 2
    png_path = tmp_path / "two_gpu_heatmap.png"
    viz.render_chart(chart, opts, png_path)
    assert png_path.stat().st_size > 1000


def test_trace_analysis_input_validation_and_errors(
    pair: models.Report,
) -> None:
    """Bad options and missing columns raise clear errors."""
    ctx = context.DataContext(pair)

    # Invalid option choice
    with pytest.raises(ValueError, match="is not one of"):
        viz.build_chart(ctx, "metric_dist", {"mode": "invalid_mode"})

    # Unknown option with fuzzy suggestion
    with pytest.raises(ValueError, match="did you mean 'rolling'"):
        viz.build_chart(ctx, "metric_trace", {"roolling": 5})

    # Missing column raises NotApplicableError
    with pytest.raises(viz_registry.NotApplicableError, match="not found in"):
        viz.build_chart(ctx, "metric_correlation", {"x": "nonexistent_metric"})

    # Inapplicable table source raises NotApplicableError
    with pytest.raises(viz_registry.NotApplicableError):
        viz.build_chart(ctx, "metric_trace", {"source": "jtop"})


def _network_context(
    pair: models.Report,
) -> context.DataContext:
    """Returns a context whose network_ops has two groups on two ranks.

    "base" runs NCCL allreduce at 2 MB and 32 MB, "cand" runs MPI allreduce
    at the same sizes, half as fast; the second rank starts each call later so
    the durations differ across ranks.
    """
    rows = []
    for label, api, scale in (("base", "nccl", 1), ("cand", "mpi", 2)):
        for rank in (0, 1):
            for call, size in enumerate((2 << 20, 32 << 20, 2 << 20)):
                start = (call + 1) * 10_000_000 + rank * 1_000
                duration = scale * (size // 1000) * (1 + rank)
                rows.append(
                    {
                        "rank": rank,
                        "device": rank,
                        "stream": 7,
                        "step": 0,
                        "api": api,
                        "op": "allreduce",
                        "algo": "",
                        "proto": "",
                        "dtype": "f32",
                        "group": "g",
                        "group_size": 2,
                        "peer": -1,
                        "bytes": size,
                        "posted": False,
                        "launch_ns": start - 500,
                        "start_ns": start,
                        "end_ns": start + duration,
                        "duration_ns": duration,
                        "label": label,
                        "trial": 0,
                    }
                )
    ctx = context.DataContext(pair)
    ctx._raw_tables = {"network_ops": pl.DataFrame(rows)}
    ctx._is_built = True
    return ctx


def _bars(chart: Any) -> dict[str | None, dict[Any, float]]:
    """Maps each trace's name to {category: value} of a one-panel bar chart."""
    return {
        trace.name: dict(zip(trace.x or [], trace.y or [], strict=True))
        for trace in chart.panels[0].traces
    }


@pytest.mark.parametrize(
    "kind", ["network_bandwidth", "network_skew", "network_size_sweep"]
)
def test_network_kinds_build_and_render(
    pair: models.Report, tmp_path: pathlib.Path, kind: str
) -> None:
    ctx = _network_context(pair)
    chart, options = viz.build_chart(ctx, kind)
    assert chart.panels
    assert all(panel.traces for panel in chart.panels)
    viz.render_chart(chart, options, tmp_path / f"{kind}.png")
    assert (tmp_path / f"{kind}.png").stat().st_size > 1000


def test_network_bandwidth_matches_nccl_tests_arithmetic(
    pair: models.Report,
) -> None:
    chart, _ = viz.build_chart(_network_context(pair), "network_bandwidth")
    bars = _bars(chart)
    # Rank 0 and 1 together: 2 MB calls took (2 MB / 1000) and twice that ns.
    # The pooled rate is bytes over time, times 2(n-1)/n = 1 for two ranks.
    small = 2 << 20
    expected = (4 * small) / (2 * (small // 1000) * 3)
    assert bars["base"]["allreduce|1-16MB"] == pytest.approx(expected)
    assert bars["cand"]["allreduce|1-16MB"] == pytest.approx(expected / 2)


def test_network_skew_is_the_duration_spread_across_ranks(
    pair: models.Report,
) -> None:
    chart, _ = viz.build_chart(_network_context(pair), "network_skew")
    bars = _bars(chart)
    # Rank 1 takes twice as long as rank 0 on every call.
    sizes = (2 << 20, 32 << 20, 2 << 20)
    spreads = [size // 1000 for size in sizes]
    assert bars["base"]["nccl|allreduce"] == pytest.approx(
        sum(spreads) / len(spreads) / 1e3
    )


def test_network_kinds_can_split_by_api_and_filter(
    pair: models.Report,
) -> None:
    ctx = _network_context(pair)
    chart, _ = viz.build_chart(ctx, "network_bandwidth", {"by": "api"})
    assert {t.name for t in chart.panels[0].traces} == {
        "base / nccl",
        "cand / mpi",
    }
    chart, _ = viz.build_chart(ctx, "network_bandwidth", {"api": "mpi"})
    assert [t.name for t in chart.panels[0].traces] == ["cand"]
    with pytest.raises(viz_registry.NotApplicableError, match="match"):
        viz.build_chart(ctx, "network_bandwidth", {"api": "ucx"})


def test_network_ops_is_a_plot_source() -> None:
    assert "network_ops" in context.SOURCES


def test_network_matrix_sums_sends_by_rank_pair(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    ctx = _network_context(pair)
    ops = ctx._raw_tables["network_ops"]
    sends = ops.head(3).with_columns(
        op=pl.lit("send"),
        peer=pl.Series([1, 1, 0]),
        rank=pl.Series([0, 0, 1]),
        bytes=pl.Series([1_000_000, 3_000_000, 500_000]),
        label=pl.lit("base"),
    )
    ctx._raw_tables["network_ops"] = pl.concat([ops, sends])
    chart, options = viz.build_chart(ctx, "network_matrix")
    assert [panel.title for panel in chart.panels] == ["base"]
    heatmap = chart.panels[0].traces[0]
    assert heatmap.z == [[0.0, 4.0], [0.5, 0.0]]
    viz.render_chart(chart, options, tmp_path / "matrix.png")
    calls, _ = viz.build_chart(ctx, "network_matrix", {"value": "calls"})
    assert calls.panels[0].traces[0].z == [[0.0, 2.0], [1.0, 0.0]]


def test_network_matrix_needs_a_known_peer(
    pair: models.Report,
) -> None:
    with pytest.raises(viz_registry.NotApplicableError, match="peer"):
        viz.build_chart(_network_context(pair), "network_matrix")


def test_queue_depth_catalog_registration() -> None:
    """queue_depth is registered with its aliases and options."""
    catalog = {kind.name: kind for kind in viz_registry.kind_catalog()}
    assert "queue_depth" in catalog
    kind = catalog["queue_depth"]
    assert kind.group == "timeline"
    assert set(kind.aliases) == {
        "concurrency",
        "stream_concurrency",
        "active_kernels",
    }
    assert "by" in kind.options
    assert "bins" in kind.options
    assert "devices" in kind.options
    assert "max_events" in kind.options
    for alias in kind.aliases:
        assert viz_registry.get_kind(alias).name == "queue_depth"


def test_queue_depth_static_rendering(
    pair: models.Report, tmp_path: pathlib.Path
) -> None:
    """queue_depth renders to PNG, SVG and PDF."""
    ctx = context.DataContext(pair)
    chart, opts = viz.build_chart(ctx, "queue_depth", {"by": "category"})
    assert chart.panels
    assert all(t.mark == "step" for p in chart.panels for t in p.traces)

    png_path = tmp_path / "qd.png"
    svg_path = tmp_path / "qd.svg"
    pdf_path = tmp_path / "qd.pdf"

    viz.render_chart(chart, opts, png_path)
    assert png_path.stat().st_size > 1000

    viz.render_chart(chart, opts, svg_path)
    assert svg_path.stat().st_size > 500
    assert "<svg" in svg_path.read_text()

    viz.render_chart(chart, opts, pdf_path)
    assert pdf_path.stat().st_size > 1000

    # Test options: stream, total, and bins=0
    for by_mode in ("stream", "total"):
        c_by, _ = viz.build_chart(ctx, "queue_depth", {"by": by_mode})
        assert c_by.panels[0].traces

    c_bins0, _ = viz.build_chart(ctx, "queue_depth", {"bins": 0})
    assert c_bins0.panels[0].traces


def _kernel_context(rows: list[dict[str, Any]]) -> context.DataContext:
    """Returns a context whose kernels table is ``rows``."""
    ctx = context.DataContext(None)
    ctx._raw_tables = {"kernels": pl.DataFrame(rows)}
    ctx._is_built = True
    return ctx


def _kernel(
    label: str,
    start: float,
    duration: float,
    *,
    rank: int = 0,
    stream: int = 7,
) -> dict[str, Any]:
    return {
        "label": label,
        "trial": 0,
        "rank": rank,
        "device": rank,
        "stream": stream,
        "category": "compute",
        "t_ms": start,
        "end_ms": start + duration,
        "duration_ms": duration,
    }


def _deepest(chart: Any) -> float:
    return max(max(t.y) for p in chart.panels for t in p.traces)


def test_queue_depth_cap_applies_to_each_group() -> None:
    rows = [_kernel("base", i * 0.01, 0.005) for i in range(50)]
    rows += [_kernel("cand", i * 0.01, 0.005) for i in range(5)]
    chart, _ = viz.build_chart(
        _kernel_context(rows), "queue_depth", {"max_events": 10}
    )
    assert [panel.title for panel in chart.panels] == ["base", "cand"]
    assert "base" in chart.notes
    assert "cand" not in chart.notes


def test_queue_depth_sees_an_overlap_between_bins() -> None:
    # A 1 us kernel on a second stream, far from any bin edge.
    rows = [_kernel("g", 0.0, 1000.0, stream=1)]
    rows += [_kernel("g", 502.5, 0.001, stream=2)]
    chart, _ = viz.build_chart(
        _kernel_context(rows), "queue_depth", {"by": "total"}
    )
    assert _deepest(chart) == 2


def test_queue_depth_back_to_back_kernels_do_not_overlap() -> None:
    rows = [_kernel("g", float(i), 1.0) for i in range(20)]
    chart, _ = viz.build_chart(
        _kernel_context(rows), "queue_depth", {"by": "total", "bins": 0}
    )
    assert _deepest(chart) == 1


def test_queue_depth_counts_each_gpu_on_its_own() -> None:
    rows = [
        _kernel("g", float(i), 0.9, rank=r) for r in range(4) for i in range(20)
    ]
    ctx = _kernel_context(rows)
    busiest, _ = viz.build_chart(ctx, "queue_depth", {"by": "total"})
    assert _deepest(busiest) == 1
    assert len(busiest.panels[0].traces) == 1
    split, _ = viz.build_chart(
        ctx, "queue_depth", {"by": "total", "devices": "split"}
    )
    assert len(split.panels[0].traces) == 4


_EXTENDED_KINDS = (
    "forest",
    "volcano",
    "memcpy_bandwidth",
    "memcpy_sizes",
    "memcpy_overlap",
    "scope_icicle",
    "idle_gaps",
    "critical_path",
    "runtime_top",
    "runtime_timeline",
    "sync_waits",
    "runtime_step_mix",
    "metric_radar",
    "ridgeline",
    "parallel_coords",
    "facet",
)


@pytest.mark.parametrize("kind", _EXTENDED_KINDS)
def test_extended_kinds_on_a_real_report_draw_or_decline(
    pair: models.Report, tmp_path: pathlib.Path, kind: str
) -> None:
    """On cached tables each kind either draws or says why it cannot."""
    ctx = context.DataContext(pair)
    try:
        chart, options = viz.build_chart(ctx, kind)
    except viz_registry.NotApplicableError:
        return
    assert chart.panels
    viz.render_chart(chart, options, tmp_path / f"{kind}.png")
    assert (tmp_path / f"{kind}.png").stat().st_size > 1000


def test_runtime_calls_reach_the_plots_through_the_cache(
    pair: models.Report,
) -> None:
    ctx = context.DataContext(pair)
    assert "runtime_calls" in ctx.available()
    calls = ctx.frame("runtime_calls")
    assert {"label", "t_ms", "end_ms", "idx", "name", "thread"} <= set(
        calls.columns
    )
    assert set(calls["name"].to_list()) == {"cudaLaunchKernel"}
    assert set(calls["label"].to_list()) == {"base", "cand"}
    chart, _ = viz.build_chart(ctx, "runtime_top")
    assert chart.panels[0].traces[0].y == ["cudaLaunchKernel"]
    timeline, _ = viz.build_chart(ctx, "runtime_timeline")
    assert [panel.title for panel in timeline.panels] == [
        "base (rank 0)",
        "cand (rank 0)",
    ]
    for kind in ("memcpy_bandwidth", "sync_waits"):
        with pytest.raises(viz_registry.NotApplicableError):
            viz.build_chart(ctx, kind)
