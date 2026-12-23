"""Tests for the core comparison engine and its shared helpers.

A mock adapter and aspect exercise the Parquet cache, pairwise and
manifest-driven comparisons, gates, diagnoses and exporters. Further tests
cover kernel-name alignment, op-family classification, entity-table diffs,
lazy imports and the Chakra node-type constants.
"""

from __future__ import annotations

import json
import pathlib

import polars as pl
import pytest
from rich import console as rich_console

import cta
from cta import gating
from cta.analysis import alignment
from cta.analysis import stats
from cta.export import terminal
from cta.ingest import cache


@cta.register_adapter("mock_trace", version="1.0")
class _MockAdapter:
    """Adapter for `.mocktrace` files, each holding one JSON row of metrics.

    Attributes:
        format_name: The format name the adapter is registered under.
        version: The adapter version.
        ingest_calls: How many times `ingest` ran; tests read it to detect
            cache hits.
    """

    format_name = "mock_trace"
    version = "1.0"
    ingest_calls = 0

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether `path` is a `.mocktrace` file.

        Args:
            path: The candidate trace file.

        Returns:
            True when the file has the `.mocktrace` suffix.
        """
        return path.suffix == ".mocktrace"

    def ingest(
        self, artifact: cta.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Writes the JSON rows of all files of `artifact` as one table.

        Args:
            artifact: The mock trace files to read.
            out_dir: Directory for the Parquet output.

        Returns:
            The path of the `metrics` table.
        """
        _MockAdapter.ingest_calls += 1
        rows = [json.loads(path.read_text()) for path in artifact.paths]
        metrics = pl.DataFrame(rows)
        metrics_path = out_dir / "metrics.parquet"
        metrics.write_parquet(metrics_path)
        return {"metrics": metrics_path}


@cta.register_aspect(
    "mock_perf", title="Mock Performance", required_formats=("mock_trace",)
)
class _MockAspect:
    """Aspect that compares the latency and time shares of mock traces.

    Attributes:
        name: The aspect name.
        title: The human-readable aspect title.
        required_formats: The trace formats the aspect needs.
        any_of_formats: Whether the aspect needs only one of
            `required_formats` rather than all of them.
    """

    name = "mock_perf"
    title = "Mock Performance"
    required_formats = ("mock_trace",)
    any_of_formats = False

    def run(
        self,
        groups: tuple[cta.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: cta.AnalysisConfig,
    ) -> cta.AspectResult:
        """Compares summed latency and reports compute and comm shares.

        Args:
            groups: The trial groups being compared.
            tables: For each group id, one mapping of table name to Parquet
                path per trial.
            config: The comparison settings; only `alpha` is used.

        Returns:
            A `latency_ms` summary row and the time shares of each group.
        """
        labels = [group.label for group in groups]
        trials: list[dict[str, list[float]]] = []
        scalars: dict[str, dict[str, float]] = {}
        for group in groups:
            latencies_ms: list[float] = []
            exposed_comm: list[float] = []
            compute: list[float] = []
            for table_paths in tables[group.group_id]:
                metrics = cache.read_table(table_paths["mock_trace.metrics"])
                latency_ms = metrics["latency_ms"].cast(pl.Float64).sum()
                latencies_ms.append(float(latency_ms))
                exposed_comm.append(
                    float(metrics["exposed_comm"].to_numpy().mean())
                )
                compute.append(float(metrics["compute"].to_numpy().mean()))
            trials.append({"latency_ms": latencies_ms})
            total = (sum(compute) + sum(exposed_comm)) or 1.0
            scalars[group.label] = {
                "share_Compute": sum(compute) / total,
                "share_Exposed-Comm": sum(exposed_comm) / total,
            }
        summary = stats.compare_scalar_metrics(
            [("latency_ms", "ms", True)],
            labels,
            trials,
            alpha=config.alpha,
        )
        return cta.AspectResult(
            name=self.name, title=self.title, summary=summary, scalars=scalars
        )


def test_cache_and_pair_comparison(tmp_path: pathlib.Path) -> None:
    _MockAdapter.ingest_calls = 0
    cache_dir = tmp_path / ".cache"
    baseline_trace_path = tmp_path / "base.mocktrace"
    candidate_trace_path = tmp_path / "cand.mocktrace"
    baseline_trace_path.write_text(
        json.dumps({"latency_ms": 100.0, "compute": 80.0, "exposed_comm": 20.0})
    )
    candidate_trace_path.write_text(
        json.dumps({"latency_ms": 125.0, "compute": 35.0, "exposed_comm": 65.0})
    )

    first_report = cta.compare(
        baseline_trace_path,
        candidate_trace_path,
        gates={"latency_ms": 10.0},
        cache_dir=cache_dir,
    )
    assert _MockAdapter.ingest_calls == 2
    summary = first_report.to_polars("mock_perf")
    assert summary["delta_pct"][0] == pytest.approx(25.0)
    assert summary["speedup"][0] == pytest.approx(0.8)
    assert len(first_report.violations) == 1
    pair_diagnosis = first_report.diagnoses[0]
    assert pair_diagnosis.baseline_regime == "Compute-Dominated"
    assert pair_diagnosis.candidate_regime == "Exposed-Comm-Dominated"

    # The second call hits the content-addressed Parquet cache without
    # ingesting again.
    cached_report = cta.compare(
        baseline_trace_path, candidate_trace_path, cache_dir=cache_dir
    )
    assert _MockAdapter.ingest_calls == 2
    cached_summary = cached_report.to_polars("mock_perf")
    assert cached_summary["candidate"][0] == pytest.approx(125.0)

    info = cta.inspect_trace(baseline_trace_path, cache_dir=cache_dir)
    assert info["formats"]["mock_trace"]["tables"]["metrics"]["rows"] == 1
    assert cache.CacheStore(cache_dir).status()["entries"] == 2
    assert cache.CacheStore(cache_dir).clear() == 2


def _write_mock_run(run_dir: pathlib.Path, latencies_ms: list[float]) -> None:
    """Writes one `.mocktrace` file per latency below `run_dir`."""
    run_dir.mkdir(parents=True)
    for trial, latency_ms in enumerate(latencies_ms):
        metrics = {
            "latency_ms": latency_ms,
            "compute": 80.0,
            "exposed_comm": 20.0,
        }
        (run_dir / f"t{trial}.mocktrace").write_text(json.dumps(metrics))


def test_compare_directories_with_the_same_name(tmp_path: pathlib.Path) -> None:
    baseline_dir = tmp_path / "baseline" / "run"
    candidate_dir = tmp_path / "candidate" / "run"
    _write_mock_run(baseline_dir, [100.0])
    _write_mock_run(candidate_dir, [125.0])

    report = cta.compare(
        baseline_dir,
        candidate_dir,
        labels=["base", "cand"],
        gates={"latency_ms": 10.0},
        cache_dir=tmp_path / ".cache",
    )
    row = report.to_polars("mock_perf").row(0, named=True)
    assert row["baseline"] == pytest.approx(100.0)
    assert row["candidate"] == pytest.approx(125.0)
    assert len(report.violations) == 1
    assert [group.label for group in report.groups] == ["base", "cand"]
    assert list(report.sources) == [g.group_id for g in report.groups]
    assert len(report.sources) == 2


def test_compare_same_id_with_different_trial_counts(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "run", [100.0, 110.0])
    trials = [tmp_path / "run" / f"t{trial}.mocktrace" for trial in (0, 1)]
    bundles = tuple(cta.resolve_bundle(path) for path in trials)
    baseline = cta.TrialGroup(group_id="run", label="base", trials=bundles)
    candidate = cta.TrialGroup(group_id="run", label="cand", trials=bundles[1:])

    report = cta.compare(baseline, candidate, cache_dir=tmp_path / ".cache")
    row = report.to_polars("mock_perf").row(0, named=True)
    assert row["baseline"] == pytest.approx(105.0)
    assert row["candidate"] == pytest.approx(110.0)
    assert (baseline.group_id, candidate.group_id) == ("run", "run")


def test_compare_keeps_ids_unique_when_one_looks_suffixed(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "run", [100.0])
    trace_path = tmp_path / "run" / "t0.mocktrace"
    bundle = cta.resolve_bundle(trace_path)
    groups = [
        cta.TrialGroup(group_id=group_id, label=label, trials=(bundle,))
        for group_id, label in [("run", "a"), ("run", "b"), ("run_1", "c")]
    ]
    report = cta.compare(*groups, cache_dir=tmp_path / ".cache")
    assert len({group.group_id for group in report.groups}) == 3
    assert [group.label for group in report.groups] == ["a", "b", "c"]


def test_manifest_with_duplicate_group_ids_is_rejected(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "a", [100.0])
    _write_mock_run(tmp_path / "b", [125.0])
    manifest_path = tmp_path / "sweep.yaml"
    manifest_path.write_text(
        """
groups:
  - {id: run, label: Baseline, path: a}
  - {id: run, label: Optimized, path: b}
"""
    )
    groups, config = cta.load_manifest(manifest_path)
    with pytest.raises(
        ValueError, match="'run' is used by Baseline, Optimized"
    ):
        cta.run_comparison(groups, config)


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("max_steps", 0, "max_steps must be >= 1, got 0"),
        ("max_steps", -1, "max_steps must be >= 1, got -1"),
        ("warmup_steps", -1, "warmup_steps must be >= 0, got -1"),
    ],
)
def test_step_limits_out_of_range_are_rejected(
    tmp_path: pathlib.Path, option: str, value: int, message: str
) -> None:
    _write_mock_run(tmp_path / "a", [100.0])
    manifest_path = tmp_path / "sweep.yaml"
    manifest_path.write_text(
        f"groups:\n  - {{id: a, path: a}}\nconfig:\n  {option}: {value}\n"
    )
    groups, config = cta.load_manifest(manifest_path)
    with pytest.raises(ValueError, match=message):
        cta.run_comparison(groups, config)


def test_manifest_multitrial_and_exporters(tmp_path: pathlib.Path) -> None:
    for group_prefix, latencies_ms in [
        ("g0", [10.0, 10.2, 9.8]),
        ("g1", [5.0, 5.1, 4.9]),
        ("g2", [7.5, 7.6, 7.4]),
    ]:
        for trial, latency_ms in enumerate(latencies_ms):
            trial_dir = tmp_path / f"{group_prefix}_t{trial}"
            trial_dir.mkdir()
            trial_metrics = {
                "latency_ms": latency_ms,
                "compute": 70.0,
                "exposed_comm": 30.0,
            }
            (trial_dir / "run.mocktrace").write_text(json.dumps(trial_metrics))

    manifest_path = tmp_path / "sweep.yaml"
    manifest_path.write_text(
        """
groups:
  - id: base
    label: Baseline
    trials: [g0_t0, g0_t1, g0_t2]
  - id: fast
    label: Optimized
    trials: [g1_t0, g1_t1, g1_t2]
config:
  alpha: 0.05
  gates:
    latency_ms: 5.0
"""
    )
    groups, config = cta.load_manifest(manifest_path)
    report = cta.run_comparison(groups, config)
    row = report.to_polars("mock_perf").row(0, named=True)
    assert bool(row["significant"]) is True
    assert row["speedup"] == pytest.approx(2.0, rel=1e-2)
    assert len(report.violations) == 0

    out_dir = tmp_path / "out"
    written = report.export(out_dir, formats=("markdown", "csv", "json"))
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.json").exists()
    assert len(written) == 3


def test_alignment_and_entity_comparison() -> None:
    signature = alignment.normalize_signature(
        "void cutlass::Kernel<float, 128>(float const*, int)"
    )
    assert signature == "cutlass::Kernel"
    kernels = pl.DataFrame(
        {
            "name": [
                "ncclDevKernel_AllReduce_Sum_f16",
                "ampere_fp16_s16816gemm",
                "aten::layer_norm",
            ]
        }
    )
    enriched = alignment.enrich_ops_df(kernels)
    assert enriched["op_family"].to_list() == [
        "NCCL_AllReduce",
        "GEMM",
        "Normalization",
    ]

    baseline_families = pl.DataFrame(
        {
            "op_family": ["GEMM", "NCCL_AllReduce"],
            "dur_ms": [50.0, 20.0],
            "calls": [10, 5],
        }
    )
    candidate_families = pl.DataFrame(
        {
            "op_family": ["GEMM", "FlashAttention"],
            "dur_ms": [25.0, 15.0],
            "calls": [10, 4],
        }
    )
    diff = stats.compare_entity_tables(
        ["Base", "Cand"],
        [baseline_families, candidate_families],
        key_column="op_family",
        value_column="dur_ms",
        count_column="calls",
    )
    assert set(diff["op_family"].to_list()) == {
        "GEMM",
        "NCCL_AllReduce",
        "FlashAttention",
    }
    gates = gating.parse_gate_spec("p99:+5%, throughput:-10%")
    assert gates == {"p99": 5.0, "throughput": -10.0}


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("ncclDevKernel_AllReduce_Sum_f32_RING_LL", "NCCL_AllReduce"),
        ("ncclDevKernel_ReduceScatter_Sum_f16_RING", "NCCL_ReduceScatter"),
        ("ncclDevKernel_SendRecv", "Comm_P2P"),
        ("sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize128x128x32", "GEMM"),
        ("ampere_h884gemm_256x128_ldg8_nn", "GEMM"),
        ("void gemv2T_kernel_val<int, int, float>", "GEMM"),
        ("cublasLt::splitKreduce_kernel", "GEMM"),
        (
            "void flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128>>",
            "FlashAttention",
        ),
        (
            "sm80_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_"
            "nhwckrsc_nhwc_tilesize64x64x32",
            "Convolution",
        ),
        ("aten::_convolution", "Convolution"),
        ("void cudnn::bn_fw_inf_1C11_kernel_NCHW", "Normalization"),
        (
            "void at::native::(anonymous namespace)::"
            "indexSelectLargeIndex<float>",
            "Embedding",
        ),
        (
            "void at::native::reduce_kernel<512, 1, "
            "at::native::ReduceOp<float, MeanOps>>",
            "Reduction",
        ),
        ("void cub::DeviceReduceKernel<float>", "Reduction"),
        ("triton_red_fused_sum_1", "Reduction"),
        (
            "void at::native::vectorized_elementwise_kernel<4, "
            "at::native::AddFunctor<float>>",
            "Elementwise",
        ),
        ("Memcpy HtoD (Pageable -> Device)", "Memcpy_H2D"),
        ("void comma_separated_kernel", "Other"),
        ("dilemma_kernel", "Other"),
    ],
)
def test_op_family_classification(name: str, family: str) -> None:
    kernels = pl.DataFrame({"name": [name]})
    op_family = alignment.op_family_expr("name").alias("op_family")
    assert kernels.select(op_family)["op_family"][0] == family


def test_import_cta_is_lazy() -> None:
    import subprocess
    import sys

    code = (
        "import sys, cta; "
        "heavy = [m for m in ('polars', 'scipy', 'pandas', 'matplotlib') "
        "if m in sys.modules]; "
        "assert not heavy, heavy; "
        "cta.compare; assert 'polars' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_compare_entity_tables_survives_an_empty_untyped_group() -> None:
    # For example, a capture without OS-runtime rows.
    empty = pl.DataFrame({"name": [], "duration_ms": [], "calls": []})
    full = pl.DataFrame({"name": ["read"], "duration_ms": [2.0], "calls": [3]})
    diff = stats.compare_entity_tables(
        ["a", "b"],
        [empty, full],
        key_column="name",
        value_column="duration_ms",
        count_column="calls",
    )
    assert diff["name"].to_list() == ["read"]
    assert diff["delta"].to_list() == [2.0]


@pytest.mark.parametrize(
    ("lower_is_better", "speedup"), [(True, 0.5), (False, 2.0)]
)
def test_compare_entity_tables_speedup_follows_the_direction(
    lower_is_better: bool, speedup: float
) -> None:
    tables = [
        pl.DataFrame({"key": ["allreduce|1-16MB"], "busbw": [value]})
        for value in (100.0, 200.0)
    ]
    diff = stats.compare_entity_tables(
        ["base", "cand"],
        tables,
        key_column="key",
        value_column="busbw",
        lower_is_better=lower_is_better,
    )
    assert diff["speedup"].to_list() == [speedup]


def test_three_group_comparison_fails_gates_per_candidate(
    tmp_path: pathlib.Path,
) -> None:
    run_dirs = []
    for name, latency_ms in [("base", 100.0), ("ok", 104.0), ("slow", 300.0)]:
        run_dir = tmp_path / name
        _write_mock_run(run_dir, [latency_ms])
        run_dirs.append(run_dir)

    report = cta.compare(
        *run_dirs,
        labels=["base", "ok", "slow"],
        gates={"latency_ms": 10.0},
        cache_dir=tmp_path / ".cache",
    )
    assert report.mode == "multi"
    assert [v.candidate for v in report.violations] == ["slow"]
    assert report.violations[0].observed_pct == pytest.approx(200.0)


@cta.register_aspect(
    "mock_table",
    title="Mock Table",
    required_formats=("mock_trace",),
    default_enabled=False,
)
class _MockTableAspect:
    """Aspect whose summary lists a metric without any change column.

    Attributes:
        name: The aspect name.
        title: The human-readable aspect title.
        required_formats: The trace formats the aspect needs.
        any_of_formats: Whether the aspect needs only one of
            `required_formats` rather than all of them.
    """

    name = "mock_table"
    title = "Mock Table"
    required_formats = ("mock_trace",)
    any_of_formats = False

    def run(
        self,
        groups: tuple[cta.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: cta.AnalysisConfig,
    ) -> cta.AspectResult:
        """Returns a one-row summary with a metric and a unit only.

        Args:
            groups: The trial groups being compared; unused.
            tables: Parquet paths per group and trial; unused.
            config: The comparison settings; unused.

        Returns:
            The summary, without ``delta_pct``.
        """
        del groups, tables, config
        return cta.AspectResult(
            name=self.name,
            title=self.title,
            summary=pl.DataFrame({"metric": ["table_ms"], "unit": ["ms"]}),
        )


def test_gate_without_a_change_raises_unless_allowed(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "a", [100.0])
    _write_mock_run(tmp_path / "b", [200.0])

    def compare(allow_missing_gates: bool) -> cta.Report:
        return cta.compare(
            tmp_path / "a",
            tmp_path / "b",
            aspects=["mock_table"],
            gates={"table_ms": 5.0},
            allow_missing_gates=allow_missing_gates,
            cache_dir=tmp_path / ".cache",
        )

    with pytest.raises(ValueError, match="without a change to check"):
        compare(allow_missing_gates=False)
    assert compare(allow_missing_gates=True).violations == []


def test_exports_hide_direction_column_but_keep_it_in_data(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "a", [100.0])
    _write_mock_run(tmp_path / "b", [200.0])
    report = cta.compare(
        tmp_path / "a", tmp_path / "b", cache_dir=tmp_path / ".cache"
    )
    assert report.to_polars("mock_perf")["lower_is_better"].to_list() == [True]

    out_dir = tmp_path / "out"
    report.export(out_dir, formats=("markdown", "json"))
    assert "lower_is_better" not in (out_dir / "report.md").read_text()
    exported = json.loads((out_dir / "report.json").read_text())
    assert exported["aspects"]["mock_perf"][0]["lower_is_better"] is True

    console = rich_console.Console(record=True, width=200)
    terminal.render_terminal_report(report, console=console)
    assert "lower_is_better" not in console.export_text()


@cta.register_aspect(
    "mock_sparse",
    title="Mock Sparse",
    required_formats=("mock_trace",),
    default_enabled=False,
)
class _MockSparseAspect:
    """Aspect that reports `sparse_ms` from fixed values per group label.

    A label missing from `values` has no values for the metric.

    Attributes:
        name: The aspect name.
        title: The human-readable aspect title.
        required_formats: The trace formats the aspect needs.
        any_of_formats: Whether the aspect needs only one of
            `required_formats` rather than all of them.
        values: Trial values of `sparse_ms` per group label.
    """

    name = "mock_sparse"
    title = "Mock Sparse"
    required_formats = ("mock_trace",)
    any_of_formats = False
    values: dict[str, list[float]] = {}

    def run(
        self,
        groups: tuple[cta.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: cta.AnalysisConfig,
    ) -> cta.AspectResult:
        """Compares `sparse_ms` across the groups.

        Args:
            groups: The trial groups being compared.
            tables: Parquet paths per group and trial; unused.
            config: The comparison settings; only `alpha` is used.

        Returns:
            The summary of `sparse_ms`.
        """
        del tables
        labels = [group.label for group in groups]
        trials = [
            {"sparse_ms": self.values[label]} if label in self.values else {}
            for label in labels
        ]
        summary = stats.compare_scalar_metrics(
            [("sparse_ms", "ms", True)], labels, trials, alpha=config.alpha
        )
        return cta.AspectResult(
            name=self.name, title=self.title, summary=summary
        )


def _compare_sparse(
    tmp_path: pathlib.Path,
    values: dict[str, list[float]],
    labels: list[str],
    allow_missing_gates: bool = False,
) -> cta.Report:
    """Compares one mock run per label with `mock_sparse` and a 5% gate."""
    _MockSparseAspect.values = values
    for label in labels:
        if not (tmp_path / label).exists():
            _write_mock_run(tmp_path / label, [100.0])
    return cta.compare(
        *[tmp_path / label for label in labels],
        labels=labels,
        aspects=["mock_sparse"],
        gates={"sparse_ms": 5.0},
        allow_missing_gates=allow_missing_gates,
        cache_dir=tmp_path / ".cache",
    )


def test_gate_on_a_candidate_without_values(tmp_path: pathlib.Path) -> None:
    values = {"base": [10.0], "c2": [20.0]}
    labels = ["base", "c1", "c2"]
    with pytest.raises(
        ValueError,
        match=r"without a change to check: 'sparse_ms' \(mock_sparse, c1\): "
        "the candidate has no values for it",
    ):
        _compare_sparse(tmp_path, values, labels)
    report = _compare_sparse(tmp_path, values, labels, allow_missing_gates=True)
    assert [v.candidate for v in report.violations] == ["c2"]


def test_gate_on_a_zero_baseline(tmp_path: pathlib.Path) -> None:
    values = {"base": [0.0], "cand": [7.0]}
    with pytest.raises(ValueError, match="the baseline is 0"):
        _compare_sparse(tmp_path, values, ["base", "cand"])


def test_null_changes_export_cleanly(tmp_path: pathlib.Path) -> None:
    report = _compare_sparse(
        tmp_path, {"base": [0.0], "cand": [7.0]}, ["base", "cand"], True
    )
    out_dir = tmp_path / "out"
    report.export(out_dir, formats=("markdown", "json", "csv"))

    def reject(constant: str) -> None:
        raise AssertionError(f"invalid JSON constant {constant}")

    exported = json.loads(
        (out_dir / "report.json").read_text(), parse_constant=reject
    )
    assert exported["aspects"]["mock_sparse"][0]["delta_pct"] is None
    assert "| - |" in (out_dir / "report.md").read_text()

    console = rich_console.Console(record=True, width=200)
    terminal.render_terminal_report(report, console=console)
    assert "sparse_ms" in console.export_text()


@pytest.mark.parametrize("cache_name", ["cache[/v1]", "cache[1]", "cache*"])
def test_warm_cache_works_in_a_directory_named_like_a_glob(
    tmp_path: pathlib.Path, cache_name: str
) -> None:
    run_dir = tmp_path / "run"
    _write_mock_run(run_dir, [100.0])
    trace_path = run_dir / "t0.mocktrace"
    reports = [
        cta.analyze(trace_path, cache_dir=tmp_path / name)
        for name in ("cache1", cache_name, cache_name)
    ]
    summaries = [report.to_polars("mock_perf") for report in reports]
    assert summaries[1].equals(summaries[0])
    assert summaries[2].equals(summaries[0])

    info = cta.inspect_trace(trace_path, cache_dir=tmp_path / cache_name)
    metrics = info["formats"]["mock_trace"]["tables"]["metrics"]
    assert metrics["rows"] == 1
    assert "latency_ms" in metrics["columns"]


@pytest.mark.parametrize("trial", ["runs/t0.mocktrace", "runs/*.mocktrace"])
def test_manifest_directory_is_not_read_as_a_glob(
    tmp_path: pathlib.Path, trial: str
) -> None:
    for name in ("sweep[1]", "sweep1"):
        _write_mock_run(tmp_path / name / "runs", [100.0])
    manifest_path = tmp_path / "sweep[1]" / "manifest.json"
    manifest_path.write_text(
        json.dumps({"groups": [{"label": "a", "path": trial}]})
    )
    groups, _ = cta.load_manifest(manifest_path)
    (artifact,) = groups[0].trials[0].artifacts.values()
    expected = tmp_path / "sweep[1]" / "runs" / "t0.mocktrace"
    assert artifact.paths == (expected.resolve(),)


def test_manifest_reports_a_missing_trial_in_a_bracketed_directory(
    tmp_path: pathlib.Path,
) -> None:
    _write_mock_run(tmp_path / "sweep1" / "runs", [100.0])
    manifest_path = tmp_path / "sweep[1]" / "manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        json.dumps({"groups": [{"path": "runs/t0.mocktrace"}]})
    )
    with pytest.raises(FileNotFoundError, match=r"sweep\[1\]/runs/t0"):
        cta.load_manifest(manifest_path)
