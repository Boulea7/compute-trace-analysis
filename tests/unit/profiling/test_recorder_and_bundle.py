"""Unit tests for TraceRecorder, option parsing and canonical bundle I/O."""

from __future__ import annotations

import pathlib
import sys

import orjson
import polars as pl
import pytest
import yaml

import cta
from cta import table_schemas
from cta.adapters.cta import reader as cta_reader
from cta.adapters.jtop import reader as jtop_reader
from cta.profiling import base
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod


def test_parse_options_coercion_and_validation() -> None:
    parsed = base.parse_options(
        [
            "flag=true",
            "off=FALSE",
            "freq=99",
            "interval=0.25",
            "trace=cuda,nvtx",
        ]
    )
    assert parsed == {
        "flag": True,
        "off": False,
        "freq": 99,
        "interval": 0.25,
        "trace": "cuda,nvtx",
    }
    with pytest.raises(ValueError, match="key=value"):
        base.parse_options(["missing_equals"])
    with pytest.raises(ValueError, match="must not be empty"):
        base.parse_options(["=value"])


def test_trace_recorder_builds_all_canonical_schemas() -> None:
    rec = recorder_mod.TraceRecorder()
    assert rec.is_empty()

    rec.add_step(0, 1_000, 2_001_000)
    rec.add_kernel(
        "ampere_fp16_s16816gemm",
        10_000,
        510_000,
        step=0,
        scope="linear",
        category="compute",
    )
    rec.add_runtime("cudaLaunchKernel", 5_000, calls=2)
    rec.add_runtime("cudaLaunchKernel", 3_000, calls=1)
    rec.add_osrt("pthread_mutex_lock", 12_000, calls=4)
    rec.add_runtime_call(
        "cudaLaunchKernel", 8_000, 9_500, step=0, correlation=1
    )
    rec.add_gpu_metric("sm_active", 100_000, 72.5)
    rec.add_network_op(
        "nccl",
        "allreduce",
        600_000,
        1_600_000,
        num_bytes=1_048_576,
        group_size=4,
    )
    rec.add_cpu_function("train_step", 2_000_000, cum_ns=3_000_000, calls=5)
    rec.add_sample(0.0, power_total_w=10.0, gpu_util_pct=50.0)
    rec.add_sample(2.0, power_total_w=20.0, gpu_util_pct=90.0)
    rec.add_table("custom_extra", pl.DataFrame({"k": [1, 2]}))

    assert not rec.is_empty()
    tables = rec.to_tables()

    assert tables["steps"].schema == table_schemas.STEPS
    assert tables["kernels"].schema == table_schemas.KERNELS
    assert tables["kernels"]["op_family"].to_list() == ["GEMM"]
    assert tables["runtime"].schema == table_schemas.RUNTIME
    assert tables["runtime"]["duration_ns"].to_list() == [8_000]
    assert tables["runtime"]["calls"].to_list() == [3]
    assert tables["osrt"].schema == table_schemas.OSRT
    assert tables["runtime_calls"].schema == table_schemas.RUNTIME_CALLS
    assert tables["gpu_metrics"].schema == table_schemas.GPU_METRICS
    assert tables["network_ops"].schema == table_schemas.NETWORK_OPS
    assert tables["cpu_functions"].schema == table_schemas.CPU_FUNCTIONS
    assert tables["samples"].schema == jtop_reader.JTOP_SAMPLES_SCHEMA
    # Trapezoidal integral of power from 10W to 20W over 2s = 30 J.
    assert tables["samples"]["cumulative_energy_j"].to_list() == pytest.approx(
        [0.0, 30.0]
    )
    assert tables["custom_extra"].height == 2


def test_resolve_out_dir_defaults_and_overwrite(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    default_dir, existed = bundle_mod.resolve_out_dir(
        None, profiler="cprofile", label="my run", overwrite=False
    )
    assert not existed
    assert default_dir.parent == (tmp_path / "cta_profiles").resolve()
    assert default_dir.name.startswith("my_run_")

    existing = tmp_path / "non_empty"
    existing.mkdir()
    (existing / "old.txt").write_text("hi")
    with pytest.raises(FileExistsError, match="not empty"):
        bundle_mod.resolve_out_dir(
            existing, profiler="cprofile", label=None, overwrite=False
        )
    resolved, existed2 = bundle_mod.resolve_out_dir(
        existing, profiler="cprofile", label=None, overwrite=True
    )
    assert resolved == existing.resolve()
    assert existed2 is True

    file_target = tmp_path / "a_file"
    file_target.write_text("not a dir")
    with pytest.raises(FileExistsError, match="not a directory"):
        bundle_mod.resolve_out_dir(
            file_target, profiler="cprofile", label=None, overwrite=True
        )


def test_write_and_cleanup_failed_run(tmp_path: pathlib.Path) -> None:
    raw_dir = tmp_path / "stage_raw"
    raw_dir.mkdir()
    (raw_dir / "capture.bin").write_bytes(b"rawbytes")

    # Failure with keep_raw=False removes newly created out_dir completely.
    fail_discard = tmp_path / "fail_discard"
    fail_discard.mkdir()
    (fail_discard / "bundle.yaml").write_text("partial")
    preserved = bundle_mod.cleanup_failed_run(
        fail_discard, existed_before=False, raw_dir=raw_dir, keep_raw=False
    )
    assert preserved == ()
    assert not fail_discard.exists()

    # Failure with keep_raw=True preserves raw/ and strips manifest/tables.
    fail_keep = tmp_path / "fail_keep"
    preserved_keep = bundle_mod.cleanup_failed_run(
        fail_keep, existed_before=False, raw_dir=raw_dir, keep_raw=True
    )
    assert len(preserved_keep) == 1
    assert (fail_keep / "raw" / "capture.bin").read_bytes() == b"rawbytes"
    assert not (fail_keep / cta_reader.MANIFEST_NAME).exists()
    assert not (fail_keep / "tables").exists()

    # Normal bundle write produces manifest, bundle.yaml, and tables.
    rec = recorder_mod.TraceRecorder()
    rec.add_cpu_function("fn", 1_000, calls=1)
    ok_dir = tmp_path / "ok_bundle"
    written, raw_paths, meta = bundle_mod.write_canonical_bundle(
        ok_dir,
        rec.to_tables(),
        label="OkRun",
        profiler="cprofile",
        sidecar=None,
        command=["python", "app.py"],
        duration_s=0.42,
        options={"builtins": True},
        profiler_args=(),
        metadata={"tag": "smoke"},
        raw_dir=raw_dir,
        keep_raw=True,
    )
    assert "cpu_functions" in written
    assert len(raw_paths) == 1
    loaded_meta = yaml.safe_load((ok_dir / "bundle.yaml").read_text())
    assert loaded_meta["label"] == "OkRun"
    assert loaded_meta["tag"] == "smoke"
    assert meta["profiler"] == "cprofile"


def _py_script(folder: pathlib.Path, name: str, body: str) -> pathlib.Path:
    path = folder / name
    path.write_text(body)
    return path


def test_failed_overwrite_keeps_the_previous_bundle(
    tmp_path: pathlib.Path,
) -> None:
    ok = _py_script(tmp_path, "ok.py", "sum(range(1000))\n")
    bad = _py_script(tmp_path, "bad.py", "raise RuntimeError('boom')\n")
    out = tmp_path / "run"
    cta.profile_command(
        "cprofile", [sys.executable, str(ok)], out_dir=out, keep_raw=True
    )
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

    for keep_raw in (False, True):
        with pytest.raises(cta.ProfileCommandError):
            cta.profile_command(
                "cprofile",
                [sys.executable, str(bad)],
                out_dir=out,
                overwrite=True,
                keep_raw=keep_raw,
            )
        assert {p: p.read_bytes() for p in before} == before


def test_overwrite_deletes_only_files_cta_wrote(tmp_path: pathlib.Path) -> None:
    ok = _py_script(tmp_path, "ok.py", "sum(range(1000))\n")
    out = tmp_path / "project"
    (out / "raw").mkdir(parents=True)
    (out / "tables").mkdir()
    (out / "raw" / "data.csv").write_text("mine")
    (out / "tables" / "notes.txt").write_text("mine")

    with (
        cta.profile("cprofile", out_dir=out, overwrite=True) as prof,
        prof.step(0),
    ):
        pass
    assert (out / "tables" / "steps.parquet").exists()

    # The second run records no steps: the first run's table goes, mine stay.
    cta.profile_command(
        "cprofile", [sys.executable, str(ok)], out_dir=out, overwrite=True
    )
    assert not (out / "tables" / "steps.parquet").exists()
    assert (out / "raw" / "data.csv").read_text() == "mine"
    assert (out / "tables" / "notes.txt").read_text() == "mine"


def test_writer_rejects_table_names_that_are_paths(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="Invalid CTA table name"):
        bundle_mod.write_canonical_bundle(
            tmp_path / "out",
            {"../escape": pl.DataFrame({"x": [1]})},
            label="x",
            profiler="custom",
            sidecar=None,
            command=None,
            duration_s=0.0,
            options={},
            profiler_args=(),
            metadata=None,
            raw_dir=tmp_path / "raw",
            keep_raw=False,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("directory", ["prof[/v1]", "prof[red]x"])
def test_bundle_counts_parquet_rows_in_a_bracketed_directory(
    tmp_path: pathlib.Path, directory: str
) -> None:
    source = tmp_path / "source.parquet"
    pl.DataFrame({"name": ["a", "b"]}).write_parquet(source)
    out_dir = tmp_path / directory
    written, _, _ = bundle_mod.write_canonical_bundle(
        out_dir,
        {"kernels": source},
        label="run",
        profiler="kineto",
        sidecar=None,
        command=None,
        duration_s=1.0,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=tmp_path / "raw",
        keep_raw=False,
    )
    manifest = orjson.loads((out_dir / cta_reader.MANIFEST_NAME).read_bytes())
    assert written["kernels"].is_file()
    assert manifest["tables"]["kernels"]["rows"] == 2
