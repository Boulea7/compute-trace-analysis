"""Tests for the 16 core HPC/GPU plot kinds, lazy registry, and Matplotlib."""

from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import polars as pl
import pytest
from typer import testing

import cta
from cta import models
from cta import table_schemas
from cta.cli import app as cli_app
from cta.viz import context
from cta.viz import ir
from cta.viz import plots
from cta.viz import registry as viz_registry
from cta.viz.kinds import memory
from tests._fixtures import chakra
from tests._fixtures import jtop
from tests._fixtures import kineto
from tests._fixtures import ncu
from tests._fixtures import nsys
from tests._fixtures import trtexec

cli_runner = testing.CliRunner()

_EXPECTED_KINDS = {
    "breakdown",
    "critical_path",
    "memcpy_bandwidth",
    "network_bandwidth",
    "network_matrix",
    "overlap_timeline",
    "power_trace",
    "roofline",
    "scaling",
    "skew",
    "stalls",
    "step_compare",
    "step_trace",
    "timeline",
    "topk",
    "traffic_delta",
}

_EXPECTED_EXPORTED = {
    "breakdown",
    "roofline",
    "scaling",
    "skew",
    "topk",
    "traffic_delta",
}


def _kineto_trace(
    path: pathlib.Path,
    *,
    steps: int = 8,
    slowdown_us: float = 0.0,
    with_copy: bool = True,
) -> pathlib.Path:
    events = []
    for i in range(steps):
        t0 = i * 2000.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"ProfilerStep#{i}",
                "ts": t0,
                "dur": 1000.0 + slowdown_us * i,
                "pid": 0,
                "tid": 1,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ampere_sgemm_128x128",
                "ts": t0 + 50.0,
                "dur": 400.0 + slowdown_us * i,
                "pid": 0,
                "tid": 7,
                "args": {"stream": 7, "device": 0},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ncclKernel_AllReduce_RING",
                "ts": t0 + 300.0,
                "dur": 250.0,
                "pid": 0,
                "tid": 8,
                "args": {
                    "stream": 8,
                    "device": 0,
                    "Collective name": "allreduce",
                    "In msg nelems": 1048576,
                    "Out msg nelems": 1048576,
                    "dtype": "Float",
                    "Group size": 4,
                },
            }
        )
        if with_copy:
            events.append(
                {
                    "ph": "X",
                    "cat": "gpu_memcpy",
                    "name": "Memcpy HtoD (Pinned -> Device)",
                    "ts": t0 + 600.0,
                    "dur": 100.0,
                    "pid": 0,
                    "tid": 9,
                    "args": {"stream": 9, "device": 0, "bytes": 4194304},
                }
            )
    path.write_text(json.dumps({"traceEvents": events}))
    return path


def test_kernels_get_the_index_of_their_own_loop(
    tmp_path: pathlib.Path,
) -> None:
    trace_path = _kineto_trace(tmp_path / "t.json", steps=4)
    trace_path.write_text(
        trace_path.read_text()
        .replace("ProfilerStep#2", "ProfilerStep#0")
        .replace("ProfilerStep#3", "ProfilerStep#1")
    )
    report = cta.analyze(trace_path, label="A", cache_dir=tmp_path / "c")
    kernels = context.DataContext(report).frame("kernels")
    for name in kernels["name"].unique():
        rows = kernels.filter(pl.col("name") == name).sort("t_ms")
        assert rows["step"].to_list() == [0, 1, 0, 1]
        assert rows["idx"].to_list() == [0, 1, 2, 3]


def test_registry_catalog_aliases_and_unknown_option_errors() -> None:
    catalog = {kind.name: kind for kind in viz_registry.kind_catalog()}
    assert set(catalog) == _EXPECTED_KINDS
    assert set(viz_registry.exported_kinds()) == _EXPECTED_EXPORTED

    assert viz_registry.get_kind("tornado").name == "topk"
    assert viz_registry.get_kind("heatmap").name == "traffic_delta"
    assert viz_registry.get_kind("netbw").name == "network_bandwidth"
    assert viz_registry.get_kind("p2p_matrix").name == "network_matrix"
    assert viz_registry.get_kind("copy_bandwidth").name == "memcpy_bandwidth"

    with pytest.raises(ValueError, match="Did you mean 'breakdown'"):
        viz_registry.get_kind("breakdwn")
    with pytest.raises(ValueError, match="Unknown option"):
        viz_registry.resolve_options(
            viz_registry.get_kind("topk"), {"not_an_opt": 1}
        )


def test_kineto_pair_builds_and_renders_timeline_and_network_plots(
    tmp_path: pathlib.Path,
) -> None:
    base = _kineto_trace(tmp_path / "base.json")
    cand = _kineto_trace(tmp_path / "cand.json", slowdown_us=60.0)
    report = cta.compare(
        base, cand, labels=["base", "cand"], cache_dir=tmp_path / "cache"
    )
    ctx = context.DataContext(report)

    for kind_name in (
        "breakdown",
        "scaling",
        "topk",
        "timeline",
        "overlap_timeline",
        "step_trace",
        "step_compare",
        "network_bandwidth",
        "memcpy_bandwidth",
    ):
        chart, resolved = plots.build_chart(ctx, kind_name)
        assert chart.panels
        out_path = tmp_path / "out" / f"{kind_name}.svg"
        fig = plots.render_chart(chart, resolved, out_path)
        plt.close(fig)
        assert out_path.exists()
        assert out_path.stat().st_size > 200


def _two_kernel_trace(
    path: pathlib.Path, names: tuple[str, str], slowdown_us: float = 0.0
) -> pathlib.Path:
    _kineto_trace(path, slowdown_us=slowdown_us, with_copy=False)
    path.write_text(
        path.read_text()
        .replace("ampere_sgemm_128x128", names[0])
        .replace("ncclKernel_AllReduce_RING", names[1])
    )
    return path


def _topk_bars(report: models.Report) -> dict[str, float]:
    chart, _ = plots.build_chart(
        context.DataContext(report), "topk", {"table": "by_kernel"}
    )
    bars = [
        bar
        for trace in chart.panels[0].traces
        for bar in zip(trace.y or (), trace.x or (), strict=True)
    ]
    assert len(dict(bars)) == len(bars)
    return dict(bars)


def test_topk_keeps_kernels_with_the_same_start_on_separate_rows(
    tmp_path: pathlib.Path,
) -> None:
    prefix = "sm80_xmma_gemm_f32f32_f32f32_f32"
    names = (f"{prefix}_nn_n_tilesize64x64x8", f"{prefix}_tn_n_tilesize64x64x8")
    base = _two_kernel_trace(tmp_path / "base.json", names)
    cand = _two_kernel_trace(tmp_path / "cand.json", names, slowdown_us=60.0)
    cache_dir = tmp_path / "cache"

    single = _topk_bars(cta.analyze(base, cache_dir=cache_dir))
    pair = _topk_bars(cta.compare(base, cand, cache_dir=cache_dir))

    assert single == pytest.approx({f"{prefix} #0": 3.2, f"{prefix} #1": 2.0})
    assert set(pair) == {f"{prefix} #0", f"{prefix} #1"}


def test_topk_leaves_anonymous_namespace_out_of_labels(
    tmp_path: pathlib.Path,
) -> None:
    trace = _two_kernel_trace(
        tmp_path / "t.json",
        ("(anonymous namespace)::softmax_kernel", "at::native::reduce_kernel"),
    )

    bars = _topk_bars(cta.analyze(trace, cache_dir=tmp_path / "cache"))

    assert set(bars) == {"softmax_kernel", "at::native::reduce_kernel"}


def test_step_trace_flags_drifting_run(tmp_path: pathlib.Path) -> None:
    drifting = _kineto_trace(
        tmp_path / "drift.json", steps=15, slowdown_us=120.0
    )
    report = cta.analyze(drifting, cache_dir=tmp_path / "cache")
    chart, _ = plots.build_chart(context.DataContext(report), "step_trace")
    assert "drifts" in chart.notes


def test_distributed_chakra_plots(tmp_path: pathlib.Path) -> None:
    base_dir = tmp_path / "chakra_base"
    cand_dir = tmp_path / "chakra_cand"
    chakra.write_run(base_dir, world_size=4, steps=3, compute_us=100)
    chakra.write_run(cand_dir, world_size=4, steps=3, compute_us=140)
    report = cta.compare(
        base_dir, cand_dir, labels=["base", "cand"], cache_dir=tmp_path / "c"
    )
    ctx = context.DataContext(report)
    for kind_name in (
        "breakdown",
        "scaling",
        "skew",
        "critical_path",
        "traffic_delta",
    ):
        chart, resolved = plots.build_chart(ctx, kind_name)
        assert chart.panels
        out_path = tmp_path / f"{kind_name}.png"
        plots.render_chart(chart, resolved, out_path, dpi=72)
        assert out_path.exists()


@pytest.mark.parametrize("kind_name", ["breakdown", "critical_path"])
def test_critical_path_bars_add_up_to_the_path(
    tmp_path: pathlib.Path, kind_name: str
) -> None:
    chakra.write_memory_bound_et(tmp_path / "run" / "trace.rank0.et")
    report = cta.analyze(
        tmp_path / "run", aspects=["critical_path"], cache_dir=tmp_path / "c"
    )
    chart, _ = plots.build_chart(context.DataContext(report), kind_name)
    stack = chart.panels[0].traces
    assert [trace.y for trace in stack] == [[100], [300], [600]]


def test_ncu_and_edge_plots(tmp_path: pathlib.Path) -> None:
    bundle = tmp_path / "bundle"
    ncu.write_csv(bundle / "ncu.csv")
    jtop.write_trace(bundle / "jtop.json")
    trtexec.write_timing(bundle / "times.json")
    nsys.write_sqlite(bundle / "profile.sqlite")
    report = cta.analyze(bundle, cache_dir=tmp_path / "cache")
    ctx = context.DataContext(report)

    for kind_name in ("roofline", "stalls", "power_trace"):
        chart, resolved = plots.build_chart(ctx, kind_name)
        assert chart.panels
        out_path = tmp_path / f"{kind_name}.pdf"
        plots.render_chart(chart, resolved, out_path)
        assert out_path.exists()


def test_network_matrix_plot_with_mpi_peers(tmp_path: pathlib.Path) -> None:
    ops = pl.DataFrame(
        {
            "rank": [0, 0, 1],
            "step": [0, 0, 0],
            "api": ["mpi", "mpi", "mpi"],
            "op": ["send", "send", "send"],
            "algo": ["", "", ""],
            "proto": ["", "", ""],
            "dtype": ["", "", ""],
            "group": ["", "", ""],
            "group_size": [2, 2, 2],
            "peer": [1, 2, 0],
            "bytes": [1_000_000, 2_000_000, 500_000],
            "posted": [False, False, False],
            "launch_ns": [0, 0, 0],
            "start_ns": [0, 100, 0],
            "end_ns": [100, 300, 50],
            "duration_ns": [100, 200, 50],
        }
    )
    ops_path = tmp_path / "network_ops.parquet"
    ops.write_parquet(ops_path)
    steps_path = tmp_path / "steps.parquet"
    pl.DataFrame(
        {
            "rank": [0, 1],
            "step": [0, 0],
            "start_ns": [0, 0],
            "end_ns": [500, 500],
            "duration_ns": [500, 500],
        }
    ).write_parquet(steps_path)
    group = models.TrialGroup(group_id="g0", label="run0", trials=())
    report = models.Report(
        mode="single",
        groups=(group,),
        aspects={},
        sources={
            "g0": [{"nsys.steps": steps_path, "nsys.network_ops": ops_path}]
        },
    )
    ctx = context.DataContext(report)
    chart, resolved = plots.build_chart(ctx, "network_matrix")
    assert chart.panels
    out_path = tmp_path / "network_matrix.svg"
    plots.render_chart(chart, resolved, out_path)
    assert out_path.exists()


def _network_ctx(
    tmp_path: pathlib.Path,
    trials_by_label: dict[str, list[list[dict[str, object]]]],
    config: models.AnalysisConfig | None = None,
) -> context.DataContext:
    steps_path = tmp_path / "steps.parquet"
    pl.DataFrame(
        {
            "step": [0, 0],
            "start_ns": [0, 0],
            "end_ns": [10_000, 10_000],
            "duration_ns": [10_000, 10_000],
            "rank": [0, 1],
        },
        schema=table_schemas.STEPS,
    ).write_parquet(steps_path)
    defaults = {
        "rank": 0,
        "device": -1,
        "stream": 0,
        "step": 0,
        "api": "mpi",
        "op": "send",
        "algo": "",
        "proto": "",
        "dtype": "",
        "group": "",
        "group_size": 2,
        "peer": 1,
        "bytes": 1_000_000,
        "posted": False,
        "launch_ns": 0,
        "start_ns": 0,
        "end_ns": 1000,
        "duration_ns": 1000,
    }
    groups = []
    sources: dict[str, list[dict[str, pathlib.Path]]] = {}
    for label, trials in trials_by_label.items():
        groups.append(models.TrialGroup(group_id=label, label=label, trials=()))
        sources[label] = []
        for i, calls in enumerate(trials):
            path = tmp_path / f"{label}_{i}.parquet"
            pl.DataFrame(
                [{**defaults, **call} for call in calls],
                schema=table_schemas.NETWORK_OPS,
            ).write_parquet(path)
            sources[label].append(
                {"nsys.steps": steps_path, "nsys.network_ops": path}
            )
    report = models.Report(
        mode="pair",
        groups=tuple(groups),
        aspects={},
        sources=sources,
        config=config,
    )
    return context.DataContext(report)


def test_network_matrix_is_per_trial_and_keeps_host_calls_under_devices(
    tmp_path: pathlib.Path,
) -> None:
    calls: list[dict[str, object]] = [{}, {"rank": 1, "peer": 0}]
    ctx = _network_ctx(
        tmp_path,
        {"one": [calls], "three": [calls] * 3},
        models.AnalysisConfig(devices=(0,)),
    )
    chart, _ = plots.build_chart(ctx, "network_matrix")
    grids = [panel.traces[0].z for panel in chart.panels]
    assert grids == [[[0.0, 1.0], [1.0, 0.0]]] * 2


def test_network_bandwidth_ranks_keys_by_time_per_trial(
    tmp_path: pathlib.Path,
) -> None:
    small: list[dict[str, object]] = [
        {"op": "allreduce", "bytes": 100, "duration_ns": 2000}
    ]
    large: list[dict[str, object]] = [
        {"op": "broadcast", "bytes": 4 << 20, "duration_ns": 3000}
    ]
    ctx = _network_ctx(tmp_path, {"many": [small] * 3, "few": [large]})
    chart, _ = plots.build_chart(ctx, "network_bandwidth", {"top_k": 1})
    assert chart.panels[0].traces[0].x == ["broadcast|1-16MB"]


def test_inapplicable_plot_raises_not_applicable(
    tmp_path: pathlib.Path,
) -> None:
    trace = _kineto_trace(tmp_path / "nocopy.json", with_copy=False)
    report = cta.analyze(trace, cache_dir=tmp_path / "cache")
    with pytest.raises(viz_registry.NotApplicableError):
        plots.build_chart(context.DataContext(report), "roofline")
    with pytest.raises(viz_registry.NotApplicableError):
        plots.build_chart(context.DataContext(report), "memcpy_bandwidth")


def test_ir_rejects_unknown_mark() -> None:
    with pytest.raises(ValueError, match="Unknown mark"):
        ir.Trace("not_a_mark", x=[1], y=[2])


def test_copy_direction_helper() -> None:
    assert memory.direction_of("Memcpy HtoD") == "H2D"
    assert memory.direction_of("Memcpy DtoH") == "D2H"
    assert memory.direction_of("Memcpy DtoD") == "D2D"
    assert memory.direction_of("Memcpy P2P") == "P2P"
    assert memory.direction_of("cudaMemsetAsync") == "memset"


def test_cli_list_kinds_and_all_plots(tmp_path: pathlib.Path) -> None:
    list_res = cli_runner.invoke(cli_app.app, ["plot", "--list-kinds"])
    assert list_res.exit_code == 0
    assert "breakdown" in list_res.output
    assert "network_bandwidth" in list_res.output

    trace = tmp_path / "k.json"
    kineto.write_trace(trace)
    out_dir = tmp_path / "figs"
    res = cli_runner.invoke(
        cli_app.app,
        [
            "plot",
            str(trace),
            "--kind",
            "all",
            "--format",
            "svg",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "breakdown.svg").exists()
    assert (out_dir / "timeline.svg").exists()

    bad = cli_runner.invoke(
        cli_app.app,
        [
            "plot",
            str(trace),
            "--kind",
            "breakdown",
            "--opt",
            "bogus=1",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert bad.exit_code == 2
    assert isinstance(models.AnalysisConfig().warmup_steps, int)
