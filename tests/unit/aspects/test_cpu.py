"""Unit tests for the ``cpu`` comparison aspect."""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

import cta
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod
from cta.profiling.profilers import perf

REAL_CPU_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "data_real" / "i" / "cprofile"
)


def _make_cpu_bundle(
    tmp_path: pathlib.Path,
    name: str,
    rows: list[tuple[str, str, int, int, int, int, int]],
) -> pathlib.Path:
    """Writes a canonical CTA bundle holding ``cpu_functions`` rows.

    Each tuple is ``(name, module, calls, self_ns, cum_ns, samples, rank)``.
    """
    rec = recorder_mod.TraceRecorder()
    for fn_name, module, calls, self_ns, cum_ns, samples, rank in rows:
        rec.add_cpu_function(
            fn_name,
            self_ns,
            cum_ns=cum_ns,
            calls=calls,
            samples=samples,
            module=module,
            rank=rank,
        )
    return _write_cpu_table(
        tmp_path, name, rec.to_tables()["cpu_functions"], "cprofile"
    )


def _write_cpu_table(
    tmp_path: pathlib.Path, name: str, table: pl.DataFrame, profiler: str
) -> pathlib.Path:
    out_dir = tmp_path / name
    bundle_mod.write_canonical_bundle(
        out_dir,
        {"cpu_functions": table},
        label=name,
        profiler=profiler,
        sidecar=None,
        command=None,
        duration_s=0.1,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=tmp_path / f"_raw_{name}",
        keep_raw=False,
    )
    return out_dir


def test_cpu_aspect_deterministic_calls_compare(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"
    base_dir = _make_cpu_bundle(
        tmp_path,
        "base",
        [
            ("matmul", "ops.py", 10, 80_000_000, 90_000_000, 0, 0),
            ("tokenize", "io.py", 5, 20_000_000, 20_000_000, 0, 0),
        ],
    )
    cand_dir = _make_cpu_bundle(
        tmp_path,
        "cand",
        [
            ("matmul", "ops.py", 10, 40_000_000, 45_000_000, 0, 0),
            ("tokenize", "io.py", 5, 10_000_000, 10_000_000, 0, 0),
        ],
    )
    report = cta.compare(
        base_dir,
        cand_dir,
        labels=["Base", "Cand"],
        cache_dir=cache_dir,
    )
    assert list(report.aspects) == ["cpu"]
    summary = report.to_polars("cpu")
    metrics = {row["metric"]: row for row in summary.iter_rows(named=True)}
    assert metrics["total_cpu_ms"]["baseline"] == pytest.approx(100.0)
    assert metrics["total_cpu_ms"]["candidate"] == pytest.approx(50.0)
    assert metrics["total_cpu_ms"]["speedup"] == pytest.approx(2.0)
    assert metrics["total_calls"]["baseline"] == pytest.approx(15.0)
    assert metrics["top1_share_pct"]["baseline"] == pytest.approx(80.0)
    assert "total_samples" not in metrics

    by_fn = report.to_polars("cpu", table="by_function")
    assert set(by_fn["name"].to_list()) == {"matmul", "tokenize"}
    by_mod = report.to_polars("cpu", table="by_module")
    assert set(by_mod["module"].to_list()) == {"ops.py", "io.py"}
    by_cum = report.to_polars("cpu", table="by_cum_time")
    assert set(by_cum["name"].to_list()) == {"matmul", "tokenize"}


def test_cpu_aspect_sampling_and_rank_filter(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / ".cache"
    bundle_dir = _make_cpu_bundle(
        tmp_path,
        "sampled",
        [
            ("gemm", "libblas.so", 0, 60_000_000, 60_000_000, 6, 0),
            ("copy", "", 0, 40_000_000, 40_000_000, 4, 0),
            ("straggler", "libblas.so", 0, 200_000_000, 200_000_000, 20, 1),
        ],
    )
    report = cta.analyze(bundle_dir, ranks=[0], cache_dir=cache_dir)
    summary = report.to_polars("cpu")
    values = {
        row["metric"]: row["sampled"] for row in summary.iter_rows(named=True)
    }
    assert values["total_cpu_ms"] == pytest.approx(100.0)
    assert values["total_samples"] == pytest.approx(10.0)
    assert "total_calls" not in values
    by_mod = report.to_polars("cpu", table="by_module")
    assert "(unknown)" in by_mod["module"].to_list()


@pytest.mark.parametrize("count", ["calls", "samples"])
def test_cpu_means_include_ranks_missing_a_function(
    tmp_path: pathlib.Path, count: str
) -> None:
    calls, samples = (1, 0) if count == "calls" else (0, 1)
    directory = _make_cpu_bundle(
        tmp_path,
        "run",
        [
            ("foo", "a", calls, 10_000_000, 20_000_000, samples, 2),
            ("foo", "b", calls, 20_000_000, 30_000_000, samples, 2),
            ("foo", "a", 2 * calls, 30_000_000, 40_000_000, 2 * samples, 7),
            ("bar", "a", calls, 20_000_000, 20_000_000, samples, 7),
        ],
    )
    report = cta.analyze(directory, cache_dir=tmp_path / ".cache")
    values = {
        row["metric"]: row["run"]
        for row in report.to_polars("cpu").iter_rows(named=True)
    }
    assert values["total_cpu_ms"] == 40
    assert values[f"total_{count}"] == 2.5
    assert values["top1_share_pct"] == 50
    assert values["top5_share_pct"] == 100
    funcs = report.to_polars("cpu", table="by_function").sort("name", "module")
    assert funcs["run"].to_list() == [10, 20, 10]
    assert funcs["run_count"].to_list() == [0.5, 1.5, 0.5]
    cum = report.to_polars("cpu", table="by_cum_time").sort("name", "module")
    assert cum["run"].to_list() == [10, 30, 15]
    modules = report.to_polars("cpu", table="by_module").sort("module")
    assert modules["run"].to_list() == [30, 10]


@pytest.mark.parametrize("count", ["calls", "samples"])
def test_cpu_means_include_trials_missing_a_function(
    tmp_path: pathlib.Path, count: str
) -> None:
    calls, samples = (3, 0) if count == "calls" else (0, 3)
    step = ("step", "model", calls, 10_000_000, 10_000_000, samples, 0)
    jit = ("jit", "compiler", calls, 30_000_000, 45_000_000, samples, 0)
    cold = _make_cpu_bundle(tmp_path, "cold", [step, jit])
    warm = _make_cpu_bundle(tmp_path, "warm", [step])
    other = _make_cpu_bundle(
        tmp_path, "other", [("run", "main", 1, 1_000_000, 1_000_000, 0, 1)]
    )
    report = cta.analyze(
        [cold, warm, other], ranks=[0], cache_dir=tmp_path / ".cache"
    )
    funcs = report.to_polars("cpu", table="by_function").sort("name")
    assert funcs["cold"].to_list() == [15, 10]
    assert funcs["cold_count"].to_list() == [1.5, 3]
    assert funcs["share_pct"].to_list() == [60, 40]
    cum = report.to_polars("cpu", table="by_cum_time").sort("name")
    assert cum["cold"].to_list() == [22.5, 10]
    modules = report.to_polars("cpu", table="by_module").sort("module")
    assert modules["cold"].to_list() == [15, 10]


def test_cpu_call_means_exclude_sample_only_trials(
    tmp_path: pathlib.Path,
) -> None:
    calls = _make_cpu_bundle(
        tmp_path, "calls", [("step", "model", 3, 10_000_000, 10_000_000, 0, 0)]
    )
    samples = _make_cpu_bundle(
        tmp_path, "samples", [("step", "model", 0, 8_000_000, 8_000_000, 8, 0)]
    )
    report = cta.analyze([calls, samples], cache_dir=tmp_path / ".cache")
    funcs = report.to_polars("cpu", table="by_function")
    assert funcs["calls"].item() == 9
    assert funcs["calls_count"].item() == 3


def test_cpu_unranked_table_keeps_same_name_in_separate_modules(
    tmp_path: pathlib.Path,
) -> None:
    directory = _make_cpu_bundle(
        tmp_path,
        "run",
        [
            ("foo", "a", 1, 10_000_000, 15_000_000, 0, 0),
            ("foo", "b", 1, 20_000_000, 25_000_000, 0, 0),
        ],
    )
    path = directory / "tables" / "cpu_functions.parquet"
    pl.read_parquet(path).drop("rank").write_parquet(path)
    report = cta.analyze(directory, cache_dir=tmp_path / ".cache")
    for key, expected in [("by_function", [10, 20]), ("by_cum_time", [15, 25])]:
        rows = report.to_polars("cpu", table=key).sort("module")
        assert rows["name"].to_list() == ["foo", "foo"]
        assert rows["module"].to_list() == ["a", "b"]
        assert rows["run"].to_list() == expected


def test_cpu_widens_narrow_columns_before_summing(
    tmp_path: pathlib.Path,
) -> None:
    directory = _make_cpu_bundle(
        tmp_path,
        "run",
        [("foo", "a", 1, 1_500_000_000, 2_000_000_000, 0, r) for r in (1, 2)],
    )
    path = directory / "tables" / "cpu_functions.parquet"
    pl.read_parquet(path).with_columns(
        pl.col("self_ns", "cum_ns").cast(pl.Int32)
    ).write_parquet(path)
    report = cta.analyze(directory, cache_dir=tmp_path / ".cache")
    values = {
        row["metric"]: row["run"]
        for row in report.to_polars("cpu").iter_rows(named=True)
    }
    assert values["total_cpu_ms"] == 1500
    assert values["top1_share_pct"] == 100
    assert report.to_polars("cpu", table="by_function")["run"].item() == 1500
    assert report.to_polars("cpu", table="by_cum_time")["run"].item() == 2000


@pytest.mark.parametrize("workload", ["resnet", "gpt2"])
def test_cpu_total_is_the_mean_over_real_ranks(
    tmp_path: pathlib.Path, workload: str
) -> None:
    run = REAL_CPU_DIR / workload / "ranks4"
    if not (run / "rank3" / "cta_profile.json").exists():
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py i)"
        )
    tables = [
        pl.read_parquet(path)
        for path in sorted(run.glob("rank*/tables/cpu_functions.parquet"))
    ]
    per_rank_ms = [float(table["self_ns"].sum()) / 1e6 for table in tables]

    def summary(ranks: list[int] | None) -> dict[str, float]:
        report = cta.analyze(
            run,
            aspects=["cpu"],
            ranks=ranks,
            label="run",
            cache_dir=tmp_path / ".cache",
        )
        return {
            row["metric"]: row["run"]
            for row in report.to_polars("cpu").iter_rows(named=True)
        }

    values = summary(None)
    assert values["total_cpu_ms"] == pytest.approx(sum(per_rank_ms) / 4)
    assert values["unique_functions"] == pl.concat(tables)["name"].n_unique()
    assert summary([2])["total_cpu_ms"] == pytest.approx(per_rank_ms[2])


def test_cpu_keeps_nested_perf_symbols_in_separate_modules(
    tmp_path: pathlib.Path,
) -> None:
    text = "".join(
        f"python 100 {i}.000001: 1000000 cpu-clock:\n"
        "\t7f0001 [unknown] (/a.so)\n"
        "\t7f0002 [unknown] (/b.so)\n"
        "\t7f0003 [unknown] (/c.so)\n\n"
        for i in range(10)
    )
    directory = _write_cpu_table(
        tmp_path, "run", perf.parse_perf_script(text, freq_hz=1000), "perf"
    )
    report = cta.analyze(directory, cache_dir=tmp_path / ".cache")
    summary = report.to_polars("cpu")
    assert (
        summary.filter(pl.col("metric") == "total_cpu_ms")["run"].item() == 10
    )
    cumulative = report.to_polars("cpu", table="by_cum_time")
    assert cumulative["run"].to_list() == [10, 10, 10]
    assert cumulative["module"].n_unique() == 3


def test_cpu_identical_ranks_have_unit_speedup(tmp_path: pathlib.Path) -> None:
    def run(ranks: int) -> pathlib.Path:
        return _make_cpu_bundle(
            tmp_path,
            f"ranks{ranks}",
            [
                ("foo", "a", 3, 60_000_000, 100_000_000, 0, r)
                for r in range(ranks)
            ],
        )

    report = cta.compare(run(1), run(4), cache_dir=tmp_path / ".cache")
    calls = report.to_polars("cpu").filter(pl.col("metric") == "total_calls")
    assert calls["speedup"].item() == 1
    funcs = report.to_polars("cpu", table="by_function")
    assert funcs["speedup"].item() == 1


def test_cpu_real_resnet_keeps_package_imports_separate(
    tmp_path: pathlib.Path,
) -> None:
    run = REAL_CPU_DIR / "resnet"
    if not all(
        (run / f"ranks{n}" / f"rank{rank}" / "cta_profile.json").exists()
        for n in (1, 4)
        for rank in range(n)
    ):
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py i)"
        )
    report = cta.compare(
        run / "ranks1",
        run / "ranks4",
        labels=["one", "four"],
        aspects=["cpu"],
        cache_dir=tmp_path / ".cache",
    )
    summary = report.to_polars("cpu")
    calls = summary.filter(pl.col("metric") == "total_calls")
    assert calls["speedup"].item() == pytest.approx(1, rel=0.05)
    total = summary.filter(pl.col("metric") == "total_cpu_ms")[
        "candidate"
    ].item()
    imports = report.to_polars("cpu", table="by_cum_time").filter(
        pl.col("name") == "__init__.py:1:<module>"
    )
    assert 0 < imports.select(pl.col("four").max()).item() < total
    assert imports.height > 1


def test_cpu_counts_stay_float_when_rank_filter_empties_a_group(
    tmp_path: pathlib.Path,
) -> None:
    left = _make_cpu_bundle(tmp_path, "left", [("f", "a", 1, 10, 10, 0, 2)])
    right = _make_cpu_bundle(tmp_path, "right", [("f", "b", 1, 10, 10, 0, 7)])
    report = cta.compare(
        left, right, ranks=[2], labels=["a", "b"], cache_dir=tmp_path / ".cache"
    )
    rows = report.to_polars("cpu", table="by_function")
    assert rows["b_count"].dtype == pl.Float64
    assert rows["b_count"].item() == 0.0
