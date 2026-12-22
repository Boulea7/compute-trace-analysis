"""Unit tests for the canonical CTA Parquet bundle adapter and interop."""

from __future__ import annotations

import json
import pathlib

import polars as pl
import pytest

import cta
from cta import table_schemas
from cta.adapters.cta import reader as cta_reader
from cta.ingest import cache
from cta.ingest import discovery
from cta.profiling import base
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod
from cta.viz import context as viz_context
from tests._fixtures import jtop as jtop_fixture
from tests._fixtures import kineto as kineto_fixture
from tests._fixtures import ncu as ncu_fixture
from tests._fixtures import nsys as nsys_fixture
from tests._fixtures import trtexec as trtexec_fixture


def _write_nsys_cta_bundle(
    tmp_path: pathlib.Path,
    name: str,
    *,
    gemm_us: int = 800,
    keep_raw: bool = False,
) -> pathlib.Path:
    raw_dir = tmp_path / f"_raw_{name}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = nsys_fixture.write_sqlite(
        raw_dir / "trace.sqlite", gemm_us=gemm_us
    )
    tables_stage = tmp_path / f"_stage_{name}"
    tables = base.ingest_with_adapter("nsys", [sqlite_path], tables_stage)
    out_dir = tmp_path / name
    bundle_mod.write_canonical_bundle(
        out_dir,
        tables,
        label=name,
        profiler="nsys",
        sidecar=None,
        command=["python", "train.py"],
        duration_s=1.2,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=raw_dir,
        keep_raw=keep_raw,
    )
    return out_dir


def _write_kineto_cta_bundle(
    tmp_path: pathlib.Path, name: str, *, gemm_us: float = 500.0
) -> pathlib.Path:
    raw_dir = tmp_path / f"_raw_{name}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    trace_path = kineto_fixture.write_trace(
        raw_dir / "trace.json.gz", gemm_us=gemm_us
    )
    tables_stage = tmp_path / f"_stage_{name}"
    tables = base.ingest_with_adapter("kineto", [trace_path], tables_stage)
    out_dir = tmp_path / name
    bundle_mod.write_canonical_bundle(
        out_dir,
        tables,
        label=name,
        profiler="kineto",
        sidecar=None,
        command=None,
        duration_s=0.9,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=raw_dir,
        keep_raw=False,
    )
    return out_dir


def test_detect_and_ingest_single_and_multi_manifest(
    tmp_path: pathlib.Path,
) -> None:
    adapter = cta_reader.CtaBundleAdapter()
    non_cta = tmp_path / "other.json"
    non_cta.write_text('{"hello": "world"}', encoding="utf-8")
    assert adapter.detect(non_cta) is False

    bundle_a = _write_nsys_cta_bundle(tmp_path, "bundle_a", keep_raw=True)
    manifest_a = bundle_a / cta_reader.MANIFEST_NAME
    assert adapter.detect(manifest_a) is True
    assert discovery.detect_format(manifest_a) == "cta"

    # Discovery skips raw/ inside a canonical CTA bundle so raw files do not
    # trigger double ingestion, while direct file paths still resolve.
    resolved = discovery.resolve_bundle(bundle_a)
    assert resolved.formats == {"cta"}
    raw_sqlite = bundle_a / "raw" / "trace.sqlite"
    assert raw_sqlite.exists()
    assert discovery.resolve_bundle(raw_sqlite).formats == {"nsys"}

    # Ingesting into cache must never move or delete original bundle tables.
    cache_dir = tmp_path / ".cache"
    store = cache.CacheStore(cache_dir)
    cached_tables = store.get_or_ingest(resolved.artifacts["cta"], adapter)
    assert "kernels" in cached_tables
    assert (bundle_a / "tables" / "kernels.parquet").exists()

    # Multi-manifest ingest concatenates tables across shards.
    bundle_b = _write_nsys_cta_bundle(tmp_path, "bundle_b")
    manifest_b = bundle_b / cta_reader.MANIFEST_NAME
    multi_artifact = cta.TraceArtifact(
        format="cta", paths=(manifest_a, manifest_b), world_size=2
    )
    multi_out = tmp_path / "multi_out"
    multi_tables = adapter.ingest(multi_artifact, multi_out)
    single_rows = pl.read_parquet(bundle_a / "tables" / "steps.parquet").height
    multi_rows = pl.read_parquet(multi_tables["steps"]).height
    assert multi_rows == 2 * single_rows


def test_malformed_and_missing_table_manifest_errors(
    tmp_path: pathlib.Path,
) -> None:
    adapter = cta_reader.CtaBundleAdapter()
    bad_manifest = tmp_path / cta_reader.MANIFEST_NAME
    bad_manifest.write_text('{"cta_profile_version": 1, "tables": "bad"}')
    artifact = cta.TraceArtifact(format="cta", paths=(bad_manifest,))
    with pytest.raises(ValueError, match="Malformed CTA profile manifest"):
        adapter.ingest(artifact, tmp_path / "out1")

    missing_table = tmp_path / "missing" / cta_reader.MANIFEST_NAME
    missing_table.parent.mkdir()
    missing_table.write_text(
        json.dumps(
            {
                "cta_profile_version": 1,
                "tables": {"steps": {"path": "tables/steps.parquet"}},
            }
        )
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        adapter.ingest(
            cta.TraceArtifact(format="cta", paths=(missing_table,)),
            tmp_path / "out2",
        )


def test_cross_profiler_and_bundle_vs_raw_compare(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"
    nsys_bundle = _write_nsys_cta_bundle(tmp_path, "nsys_run", gemm_us=800)
    kineto_bundle = _write_kineto_cta_bundle(
        tmp_path, "kineto_run", gemm_us=500.0
    )

    # 1. Cross-profiler: CTA bundle (nsys) vs CTA bundle (kineto).
    cross = cta.compare(
        nsys_bundle,
        kineto_bundle,
        labels=["NsysCTA", "KinetoCTA"],
        cache_dir=cache_dir,
    )
    assert {"latency", "kernels", "overlap", "network"} <= set(cross.aspects)
    # Kineto has no osrt table, so os_runtime must be skipped cleanly.
    assert "os_runtime" not in cross.aspects

    # 2. Canonical CTA bundle vs raw .sqlite file.
    raw_sqlite = nsys_fixture.write_sqlite(
        tmp_path / "raw_cand.sqlite", gemm_us=600
    )
    bundle_vs_raw = cta.compare(
        nsys_bundle,
        raw_sqlite,
        labels=["NsysCTA", "RawSqlite"],
        cache_dir=cache_dir,
    )
    assert {"latency", "kernels", "overlap", "os_runtime", "network"} <= set(
        bundle_vs_raw.aspects
    )

    # 3. Canonical CTA bundle (ncu) vs raw ncu CSV.
    ncu_raw_dir = tmp_path / "_ncu_raw"
    ncu_csv = ncu_fixture.write_csv(ncu_raw_dir / "base.csv", gemm_dur_ns=500e3)
    ncu_tables = base.ingest_with_adapter(
        "ncu", [ncu_csv], tmp_path / "_ncu_stage"
    )
    ncu_bundle = tmp_path / "ncu_cta"
    bundle_mod.write_canonical_bundle(
        ncu_bundle,
        ncu_tables,
        label="ncu_cta",
        profiler="ncu",
        sidecar=None,
        command=None,
        duration_s=0.5,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=ncu_raw_dir,
        keep_raw=False,
    )
    raw_ncu_cand = ncu_fixture.write_csv(
        tmp_path / "cand.csv", gemm_dur_ns=300e3
    )
    ncu_report = cta.compare(
        ncu_bundle, raw_ncu_cand, cache_dir=cache_dir, labels=["Base", "Cand"]
    )
    assert "roofline" in ncu_report.aspects

    # 4. Incompatible CTA bundles (cpu_functions vs ncu_kernels) raise cleanly.
    rec = recorder_mod.TraceRecorder()
    rec.add_cpu_function("work", 5_000_000, calls=10)
    cpu_bundle = tmp_path / "cpu_cta"
    bundle_mod.write_canonical_bundle(
        cpu_bundle,
        rec.to_tables(),
        label="cpu_cta",
        profiler="cprofile",
        sidecar=None,
        command=None,
        duration_s=0.1,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=tmp_path / "_empty",
        keep_raw=False,
    )
    with pytest.raises(ValueError, match="no compatible tables"):
        cta.compare(cpu_bundle, ncu_bundle, cache_dir=cache_dir)


def test_viz_data_context_reads_canonical_cta_tables(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"
    nsys_raw = tmp_path / "_nsys_raw"
    sqlite_path = nsys_fixture.write_sqlite(nsys_raw / "trace.sqlite")
    jtop_path = jtop_fixture.write_trace(nsys_raw / "jtop.json")
    tables: dict[str, base.TableOutput] = dict(
        base.ingest_with_adapter("nsys", [sqlite_path], tmp_path / "_t1")
    )
    tables.update(
        base.ingest_with_adapter("jtop", [jtop_path], tmp_path / "_t2")
    )
    tables["cpu_functions"] = pl.DataFrame(
        {
            "name": ["step"],
            "module": ["train.py"],
            "calls": [4],
            "self_ns": [1_000_000],
            "cum_ns": [2_000_000],
            "samples": [0],
            "stack": [""],
            "rank": [0],
        },
        schema=table_schemas.CPU_FUNCTIONS,
    )
    bundle_dir = tmp_path / "full_cta"
    bundle_mod.write_canonical_bundle(
        bundle_dir,
        tables,
        label="FullCTA",
        profiler="nsys",
        sidecar="jtop",
        command=None,
        duration_s=2.0,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=nsys_raw,
        keep_raw=False,
    )
    report = cta.analyze(bundle_dir, cache_dir=cache_dir)
    assert {"latency", "kernels", "overlap", "energy", "cpu"} <= set(
        report.aspects
    )
    ctx = viz_context.DataContext(report)
    available = set(ctx.available())
    assert {"steps", "kernels", "jtop", "cpu_functions", "osrt"} <= available
    assert ctx.frame("cpu_functions").height == 1
    assert ctx.frame("jtop").height > 0


def test_manifest_table_name_cannot_leave_the_cache_dir(
    tmp_path: pathlib.Path,
) -> None:
    pl.DataFrame({"x": [1]}).write_parquet(tmp_path / "t.parquet")
    (tmp_path / "cta_profile.json").write_text(
        '{"cta_profile_version": 1, "tables": {"../../escaped": "t.parquet"}}'
    )
    artifact = cta.TraceArtifact(
        format="cta", paths=((tmp_path / "cta_profile.json").resolve(),)
    )
    with pytest.raises(ValueError, match="invalid table name"):
        cta_reader.CtaBundleAdapter().ingest(artifact, tmp_path / "a" / "b")
    assert not (tmp_path / "escaped.parquet").exists()


def test_trtexec_bundle_compares_like_its_raw_export(
    tmp_path: pathlib.Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    times = trtexec_fixture.write_timing(raw / "times.json")
    bundle = tmp_path / "bundle"
    tables = base.ingest_with_adapter(
        "trtexec_timing", [times], tmp_path / "tables"
    )
    bundle_mod.write_canonical_bundle(
        bundle,
        tables,
        label="raw",
        profiler="tensorrt",
        sidecar=None,
        command=None,
        duration_s=0.0,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=tmp_path / "none",
        keep_raw=False,
    )

    cache_dir = tmp_path / ".cache"
    from_raw = cta.analyze(raw, cache_dir=cache_dir)
    from_bundle = cta.analyze(bundle, cache_dir=cache_dir)

    assert set(from_raw.aspects) == set(from_bundle.aspects)
    assert "kernels" in from_raw.aspects
    for table in ("summary", "by_family", "by_kernel"):
        raw_rows = from_raw.to_polars("kernels", table=table).rows()
        assert raw_rows == from_bundle.to_polars("kernels", table=table).rows()


def test_editing_a_bare_path_table_invalidates_the_cache(
    tmp_path: pathlib.Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "tables").mkdir(parents=True)
    table_path = bundle_dir / "tables" / "steps.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(table_path)
    manifest = bundle_dir / cta_reader.MANIFEST_NAME
    manifest.write_text(
        json.dumps(
            {
                "cta_profile_version": 1,
                "tables": {"steps": "tables/steps.parquet"},
            }
        ),
        encoding="utf-8",
    )
    artifact = cta.TraceArtifact(format="cta", paths=(manifest,))
    adapter = cta_reader.CtaBundleAdapter()
    store = cache.CacheStore(tmp_path / ".cache")

    first = store.get_or_ingest(artifact, adapter)
    assert pl.read_parquet(first["steps"])["x"].to_list() == [1]

    pl.DataFrame({"x": [2]}).write_parquet(table_path)
    second = store.get_or_ingest(artifact, adapter)
    assert pl.read_parquet(second["steps"])["x"].to_list() == [2]


def test_referenced_paths_lists_every_manifest_table(
    tmp_path: pathlib.Path,
) -> None:
    bundle_a = _write_nsys_cta_bundle(tmp_path, "bundle_a")
    manifest = bundle_a / cta_reader.MANIFEST_NAME
    artifact = cta.TraceArtifact(format="cta", paths=(manifest,))
    paths = cta_reader.CtaBundleAdapter().referenced_paths(artifact)
    assert paths
    assert all(path.parent == (bundle_a / "tables").resolve() for path in paths)


@pytest.mark.parametrize(
    ("directory", "glob_match"),
    [("run[/v1]", "run"), ("run[1]", "run1"), ("run*", "run_b")],
)
def test_multi_manifest_ingest_takes_table_paths_literally(
    tmp_path: pathlib.Path, directory: str, glob_match: str
) -> None:
    for name, value in ((directory, 1), (glob_match, 10)):
        for rank in range(2):
            rank_dir = tmp_path / name / f"rank{rank}"
            rank_dir.mkdir(parents=True)
            pl.DataFrame({"x": [value + rank]}).write_parquet(
                rank_dir / "steps.parquet"
            )
            (rank_dir / cta_reader.MANIFEST_NAME).write_text(
                json.dumps(
                    {
                        "cta_profile_version": 1,
                        "tables": {"steps": "steps.parquet"},
                    }
                ),
                encoding="utf-8",
            )
    artifact = discovery.resolve_bundle(tmp_path / directory).artifacts["cta"]
    tables = cta_reader.CtaBundleAdapter().ingest(artifact, tmp_path / "out")
    assert pl.read_parquet(tables["steps"])["x"].to_list() == [1, 2]


@pytest.mark.parametrize("cache_name", ["cache[/v1]", "cache[1]", "cache*"])
def test_plot_sources_do_not_depend_on_the_cache_directory_name(
    tmp_path: pathlib.Path, cache_name: str
) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    nsys_fixture.write_sqlite(traces / "trace.sqlite")
    jtop_fixture.write_trace(traces / "power.json")
    frames = {}
    for name in ("cache1", cache_name):
        report = cta.analyze(traces, cache_dir=tmp_path / name)
        ctx = viz_context.DataContext(report)
        frames[name] = {source: ctx.frame(source) for source in ctx.available()}
    assert frames[cache_name].keys() == frames["cache1"].keys()
    for source, frame in frames["cache1"].items():
        assert frames[cache_name][source].equals(frame), source
