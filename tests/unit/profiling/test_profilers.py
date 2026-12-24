"""Unit tests for all 9 built-in profilers, custom hooks and runner."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time
import types
from typing import Any
from unittest import mock

import polars as pl
import pytest

import cta
from cta import plugins
from cta.adapters import common as adapters_common
from cta.profiling import base
from cta.profiling import recorder as recorder_mod
from cta.profiling.profilers import chakra as chakra_prof
from cta.profiling.profilers import cprofile as cprofile_prof
from cta.profiling.profilers import jax as jax_prof
from cta.profiling.profilers import jtop as jtop_prof
from cta.profiling.profilers import kineto as kineto_prof
from cta.profiling.profilers import ncu as ncu_prof
from cta.profiling.profilers import nsys as nsys_prof
from cta.profiling.profilers import perf as perf_prof
from cta.profiling.profilers import tensorrt as tensorrt_prof
from tests._fixtures import chakra as chakra_fixture
from tests._fixtures import jax as jax_fixture
from tests._fixtures import jtop as jtop_fixture
from tests._fixtures import kineto as kineto_fixture
from tests._fixtures import ncu as ncu_fixture
from tests._fixtures import nsys as nsys_fixture
from tests._fixtures import trtexec as trtexec_fixture

REAL_CPU_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "data_real" / "i" / "cprofile"
)
REAL_TRTEXEC_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "data_real" / "k" / "trtexec"
)

_SAMPLE_PERF_SCRIPT = (
    "# captured on : Linux\n"
    "python3 4242 [001] 100.010000:   1000000 cycles:\n"
    "        7f0000001010 hot_inner+0x18 (/usr/lib/libcompute.so)\n"
    "        7f0000001000 driver_loop+0x08 (/usr/lib/libcompute.so)\n"
    "        550000000100 main+0x10 (/usr/bin/python3)\n"
    "\n"
    "python3 4242 [001] 100.020000:   1000000 cycles:\n"
    "        7f0000001010 hot_inner+0x20 (/usr/lib/libcompute.so)\n"
    "        7f0000001000 driver_loop+0x08 (/usr/lib/libcompute.so)\n"
    "        550000000100 main+0x10 (/usr/bin/python3)\n"
    "\n"
    "python3 4242 [001] 100.030000:   1000000 cycles: "
    "7f0000002000 flat_leaf+0x4 (/usr/lib/libio.so)\n"
)


def _ctx(
    tmp_path: pathlib.Path,
    *,
    options: dict[str, Any] | None = None,
    profiler_args: tuple[str, ...] = (),
    keep_raw: bool = False,
) -> base.ProfilerContext:
    raw_dir = tmp_path / "raw"
    tables_dir = tmp_path / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return base.ProfilerContext(
        raw_dir=raw_dir,
        tables_dir=tables_dir,
        options=options or {},
        profiler_args=profiler_args,
        recorder=recorder_mod.TraceRecorder(),
        keep_raw=keep_raw,
        label="test",
    )


def test_all_builtin_profilers_and_aliases_registered() -> None:
    expected = {
        "nsys",
        "ncu",
        "tensorrt",
        "jtop",
        "kineto",
        "jax",
        "chakra",
        "cprofile",
        "perf",
    }
    assert expected <= set(plugins.PROFILERS)
    assert plugins.PROFILERS["trtexec"].name == "tensorrt"
    assert plugins.PROFILERS["trt"].name == "tensorrt"
    assert plugins.PROFILERS["torch"].name == "kineto"
    assert plugins.PROFILERS["pytorch"].name == "kineto"
    assert plugins.PROFILERS["xprof"].name == "jax"
    assert plugins.PROFILERS["chakra_host"].name == "chakra"


def test_cprofile_inprocess_and_subprocess_end_to_end(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"

    def _busy_work(n: int) -> int:
        return sum(i * i for i in range(n))

    inproc_dir = tmp_path / "cprof_inproc"
    with cta.profile(
        "cprofile", out_dir=inproc_dir, label="InProc", keep_raw=True
    ) as prof:
        for step_id in range(3):
            with prof.step(step_id):
                _busy_work(5000)

    assert prof.result is not None
    assert "cpu_functions" in prof.result.tables
    assert "steps" in prof.result.tables
    assert len(prof.result.raw_paths) == 1
    assert prof.result.raw_paths[0].name == "profile.pstats"

    report = prof.result.analyze(cache_dir=cache_dir)
    assert {"cpu", "latency"} <= set(report.aspects)
    by_fn = report.to_polars("cpu", table="by_function")
    assert any("_busy_work" in name for name in by_fn["name"].to_list())

    # Subprocess with Python script file.
    script = tmp_path / "workload.py"
    script.write_text("total = sum(i * i for i in range(10000))\n")
    sub_dir = tmp_path / "cprof_sub"
    sub_result = cta.profile_command(
        "cprofile",
        [sys.executable, str(script)],
        out_dir=sub_dir,
        label="SubScript",
    )
    assert "cpu_functions" in sub_result.tables
    assert sub_result.raw_paths == ()
    assert not (sub_dir / "raw").exists()

    # Subprocess with `-c` inline code (routed through _inproc_runner).
    inline_dir = tmp_path / "cprof_inline"
    inline_result = cta.profile_command(
        "cprofile",
        [sys.executable, "-c", "sum(range(5000))"],
        out_dir=inline_dir,
    )
    assert "cpu_functions" in inline_result.tables
    compared = cta.compare(
        sub_result.bundle, inline_result.bundle, cache_dir=cache_dir
    )
    assert "cpu" in compared.aspects


def test_failure_discards_output_and_respects_keep_raw(
    tmp_path: pathlib.Path,
) -> None:
    # 1. In-process exception discards out_dir when keep_raw=False.
    err_dir = tmp_path / "err_discard"
    with (
        pytest.raises(RuntimeError, match="boom"),
        cta.profile("cprofile", out_dir=err_dir),
    ):
        raise RuntimeError("boom")
    assert not err_dir.exists()

    # 2. In-process exception preserves raw/ when keep_raw=True.
    err_keep = tmp_path / "err_keep"
    with (
        pytest.raises(RuntimeError, match="boom2"),
        cta.profile("cprofile", out_dir=err_keep, keep_raw=True),
    ):
        raise RuntimeError("boom2")
    assert (err_keep / "raw" / "profile.pstats").exists()
    assert not (err_keep / "cta_profile.json").exists()
    assert not (err_keep / "tables").exists()

    # 3. Failing subprocess command raises ProfileCommandError and cleans up.
    fail_cmd_dir = tmp_path / "fail_cmd"
    with pytest.raises(cta.ProfileCommandError) as exc_info:
        cta.profile_command(
            "cprofile",
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            out_dir=fail_cmd_dir,
        )
    assert exc_info.value.exit_code == 7
    assert not fail_cmd_dir.exists()


def test_custom_hooks_and_sidecar_co_collection(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"

    @cta.register_profiler("test_custom_inproc")
    class _CustomInProc:
        modes = ("inprocess",)
        description = "Custom hook test profiler"

        def start(self, ctx: base.ProfilerContext) -> list[str]:
            return []

        @contextlib.contextmanager
        def on_scope(
            self, state: list[str], name: str, ctx: base.ProfilerContext
        ) -> Iterator[None]:
            state.append(name)
            yield

        def stop(self, state: list[str], ctx: base.ProfilerContext) -> None:
            (ctx.raw_dir / "scopes.json").write_text(json.dumps(state))

        def convert(
            self, ctx: base.ProfilerContext, state: list[str] | None = None
        ) -> dict[str, base.TableOutput]:
            for idx, scope_name in enumerate(state or ()):
                ctx.recorder.add_kernel(
                    "ampere_fp16_s16816gemm",
                    idx * 100_000,
                    idx * 100_000 + 80_000,
                    step=0,
                    scope=scope_name,
                )
            ctx.recorder.add_step(0, 0, 200_000)
            return dict(ctx.recorder.to_tables())

    sample_idx = {"i": 0}

    def _fake_jtop_sample() -> dict[str, Any]:
        i = sample_idx["i"]
        sample_idx["i"] += 1
        return {
            "time": 1_700_000_000.0 + i * 0.5,
            "GPU": 80.0,
            "RAM": 2048.0,
            "CPU1": 40.0,
            "Power TOT": 15_000.0,
            "VDD_GPU_SOC": 9_000.0,
            "Temp gpu": 55.0,
        }

    # Combine custom primary hook with built-in jtop sidecar into one bundle!
    out_dir = tmp_path / "custom_plus_jtop"
    with cta.profile(
        "test_custom_inproc",
        out_dir=out_dir,
        sidecar="jtop",
        sidecar_options={"interval_s": 0.01, "sampler": _fake_jtop_sample},
    ) as prof:
        with prof.scope("attn"):
            pass
        with prof.scope("mlp"):
            pass

    assert prof.result is not None
    assert {"kernels", "steps", "samples"} <= set(prof.result.tables)
    report = prof.result.analyze(cache_dir=cache_dir)
    assert {"latency", "kernels", "overlap", "energy"} <= set(report.aspects)

    # Ad-hoc custom SubprocessProfiler instance (no registry needed).
    class _AdHocSub:
        name = "adhoc_sub"
        version = "1.0"
        modes = ("subprocess",)
        description = "Ad-hoc subprocess profiler"

        def build_command(
            self, command: Sequence[str], ctx: base.ProfilerContext
        ) -> list[str]:
            return list(command)

        def convert(
            self, ctx: base.ProfilerContext
        ) -> dict[str, base.TableOutput]:
            ctx.recorder.add_cpu_function("adhoc_fn", 10_000_000, calls=2)
            return dict(ctx.recorder.to_tables())

    adhoc_res = cta.profile_command(
        _AdHocSub(),
        [sys.executable, "-c", "pass"],
        out_dir=tmp_path / "adhoc_out",
    )
    assert "cpu" in adhoc_res.analyze(cache_dir=cache_dir).aspects

    # Standalone jtop sidecar wrapping a command.
    jtop_standalone = cta.profile_command(
        "jtop",
        [sys.executable, "-c", "import time; time.sleep(0.03)"],
        out_dir=tmp_path / "jtop_only",
        options={"interval_s": 0.01, "sampler": _fake_jtop_sample},
    )
    assert "samples" in jtop_standalone.tables
    assert "energy" in jtop_standalone.analyze(cache_dir=cache_dir).aspects


@pytest.mark.parametrize(
    ("times", "user_flags", "has_timing", "warned"),
    [
        (True, (), False, True),
        (True, (), True, False),
        (False, (), False, False),
        (False, ("--exportTimes=user_times.json",), False, True),
    ],
)
def test_trtexec_warns_when_requested_timings_are_missing(
    tmp_path: pathlib.Path,
    recwarn: pytest.WarningsRecorder,
    times: bool,
    user_flags: tuple[str, ...],
    has_timing: bool,
    warned: bool,
) -> None:
    ctx = _ctx(
        tmp_path, options={"times": times, "separate_profile_run": False}
    )
    profiler = tensorrt_prof.TensorRTProfiler()
    profiler.build_command(["trtexec", "--onnx=model.onnx", *user_flags], ctx)
    trtexec_fixture.write_layers(
        ctx.raw_dir / "profile.json", ctx.raw_dir / "layer_info.json"
    )
    if has_timing:
        trtexec_fixture.write_timing(ctx.raw_dir / "times.json")
    tables = profiler.convert(ctx)
    messages = [str(item.message) for item in recwarn]
    assert any("exported no timings" in text for text in messages) is warned
    assert {"trt_profile", "trt_engine"} <= set(tables)
    assert ("steps" in tables) is has_timing


@pytest.mark.parametrize("rewritten", [False, True])
@pytest.mark.parametrize(
    ("flag", "name", "table"),
    [
        ("--exportTimes", "times.json", "steps"),
        ("--exportProfile", "profile.json", "trt_profile"),
        ("--exportLayerInfo", "layer_info.json", "trt_engine"),
    ],
)
def test_trtexec_ignores_exports_older_than_the_run(
    tmp_path: pathlib.Path,
    recwarn: pytest.WarningsRecorder,
    flag: str,
    name: str,
    table: str,
    rewritten: bool,
) -> None:
    ctx = _ctx(tmp_path, options={"separate_profile_run": False})
    trtexec_fixture.write_timing(ctx.raw_dir / "times.json")
    trtexec_fixture.write_layers(
        ctx.raw_dir / "profile.json", ctx.raw_dir / "layer_info.json"
    )
    user_path = tmp_path / "user.json"
    (ctx.raw_dir / name).rename(user_path)
    os.utime(user_path, (1, 1))
    profiler = tensorrt_prof.TensorRTProfiler()
    profiler.build_command(["trtexec", f"{flag}={user_path}"], ctx)
    if rewritten:
        os.utime(user_path)
    tables = profiler.convert(ctx)
    assert (table in tables) is rewritten
    warned = [f"did not write {flag}=" in str(w.message) for w in recwarn]
    assert any(warned) is not rewritten


def _replay_trtexec(path: pathlib.Path, capture: str, *exports: str) -> str:
    source = REAL_TRTEXEC_DIR / capture
    if not source.is_dir():
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py k)"
        )
    names = {
        "--exportTimes": "times.json",
        "--exportProfile": "profile.json",
        "--exportLayerInfo": "layer_info.json",
    }
    cases = "\n".join(
        f"{flag}=*) cp '{source / names[flag]}' \"${{arg#*=}}\" ;;"
        for flag in exports
    )
    path.write_text(
        f'#!/bin/sh\nfor arg in "$@"; do case "$arg" in\n{cases}\nesac; done\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return str(path)


@pytest.mark.filterwarnings("ignore:trtexec")
def test_real_trtexec_runs_sharing_an_export_path_stay_apart(
    tmp_path: pathlib.Path,
) -> None:
    layers = ("--exportProfile", "--exportLayerInfo")
    exe = tmp_path / "trtexec"
    rows: list[int | None] = []
    for idx, (capture, exports) in enumerate(
        [
            ("resnet50_fp32", ("--exportTimes", *layers)),
            ("resnet50_fp16", layers),
            ("resnet50_fp16", ("--exportTimes", *layers)),
        ]
    ):
        trtexec = _replay_trtexec(exe, capture, *exports)
        result = cta.profile_command(
            "tensorrt",
            [trtexec, "--onnx=model.onnx", "--exportTimes=times.json"],
            out_dir=tmp_path / f"bundle{idx}",
            cwd=tmp_path,
        )
        steps = result.tables.get("steps")
        rows.append(pl.read_parquet(steps).height if steps else None)
    assert rows == [1563, None, 4887]


def test_trtexec_reads_relative_exports_from_the_commands_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    cta_dir = tmp_path / "cta"
    cta_dir.mkdir()
    monkeypatch.chdir(cta_dir)
    trtexec_fixture.write_timing(cta_dir / "times.json", queries=5)
    ctx = _ctx(tmp_path, options={"separate_profile_run": False})
    ctx.cwd = run_dir
    profiler = tensorrt_prof.TensorRTProfiler()
    profiler.build_command(["trtexec", "--exportTimes=times.json"], ctx)
    trtexec_fixture.write_timing(run_dir / "times.json", queries=7)
    steps = profiler.convert(ctx)["steps"]
    assert isinstance(steps, pathlib.Path)
    assert pl.read_parquet(steps).height == 7


def test_nsys_ncu_trtexec_command_and_conversion(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"

    # nsys
    nsys_p = nsys_prof.NsysProfiler()
    ctx = _ctx(
        tmp_path / "nsys",
        options={
            "executable": "/opt/nsys",
            "trace": "cuda,nvtx,osrt,mpi",
            "gpu_metrics": "all",
            "sample": "none",
            "cuda_memory": True,
        },
        profiler_args=("--stats=false",),
    )
    cmd = nsys_p.build_command(["python", "train.py"], ctx)
    assert cmd[:3] == ["/opt/nsys", "profile", "--trace=cuda,nvtx,osrt,mpi"]
    assert "--export=sqlite" in cmd
    assert "--gpu-metrics-device=all" in cmd
    assert "--sample=none" in cmd
    assert "--cuda-memory-usage=true" in cmd
    assert "--stats=false" in cmd
    assert cmd[-2:] == ["python", "train.py"]

    nsys_fixture.write_sqlite(ctx.raw_dir / "trace.sqlite")
    nsys_tables = nsys_p.convert(ctx)
    assert {"kernels", "steps", "osrt", "network_ops"} <= set(nsys_tables)

    # ncu
    ncu_p = ncu_prof.NcuProfiler()
    ncu_ctx = _ctx(
        tmp_path / "ncu",
        options={
            "executable": "/opt/ncu",
            "set": "roofline",
            "csv": True,
            "kernel_name": "gemm",
            "launch_skip": 2,
            "launch_count": 5,
        },
    )
    ncu_cmd = ncu_p.build_command(["./bench"], ncu_ctx)
    assert ncu_cmd[:3] == ["/opt/ncu", "--set", "roofline"]
    assert "--csv" in ncu_cmd
    assert ncu_cmd[ncu_cmd.index("--print-units") + 1] == "base"
    assert "--kernel-name" in ncu_cmd
    assert ncu_cmd[-1] == "./bench"

    ncu_fixture.write_csv(ncu_ctx.raw_dir / "report.csv")
    ncu_tables = ncu_p.convert(ncu_ctx)
    assert {"ncu_kernels", "ncu_findings"} <= set(ncu_tables)

    # tensorrt (trtexec)
    trt_p = tensorrt_prof.TensorRTProfiler()
    trt_ctx = _ctx(tmp_path / "trt", options={"executable": "/opt/trtexec"})
    with mock.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess(
            ["/opt/trtexec", "--help"],
            0,
            stdout="  --separateProfileRun  Do not attach the profiler\n",
        ),
    ):
        trt_cmd = trt_p.build_command(["--onnx=model.onnx"], trt_ctx)
    assert trt_cmd[0] == "/opt/trtexec"
    assert any(arg.startswith("--exportTimes=") for arg in trt_cmd)
    assert any(arg.startswith("--exportProfile=") for arg in trt_cmd)
    assert any(arg.startswith("--exportLayerInfo=") for arg in trt_cmd)
    assert "--profilingVerbosity=detailed" in trt_cmd
    assert "--separateProfileRun" in trt_cmd

    # Explicit trtexec path + option overrides do not duplicate flags.
    trt_ctx2 = _ctx(
        tmp_path / "trt_opts",
        options={
            "separate_profile_run": False,
            "profiling_verbosity": "layer_names_only",
        },
    )
    trt_cmd2 = trt_p.build_command(
        ["/usr/src/tensorrt/bin/trtexec", "--loadEngine=m.plan"], trt_ctx2
    )
    assert trt_cmd2[0] == "/usr/src/tensorrt/bin/trtexec"
    assert "--separateProfileRun" not in trt_cmd2
    assert "--profilingVerbosity=layer_names_only" in trt_cmd2

    # Non-trtexec executables raise a clear error directing users to nsys.
    with pytest.raises(ValueError, match="cta profile nsys"):
        trt_p.build_command(["python", "infer.py"], trt_ctx)

    trtexec_fixture.write_timing(trt_ctx.raw_dir / "times.json")
    trtexec_fixture.write_layers(
        trt_ctx.raw_dir / "profile.json",
        trt_ctx.raw_dir / "layer_info.json",
    )
    trt_tables = trt_p.convert(trt_ctx)
    assert {"steps", "kernels", "trt_profile", "trt_engine"} <= set(trt_tables)

    # User-supplied --export* paths outside raw_dir are converted and kept.
    custom_dir = tmp_path / "trt_custom_exports"
    custom_times = custom_dir / "user_times.json"
    trt_ctx3 = _ctx(
        tmp_path / "trt_user_path",
        options={
            "executable": "/opt/trtexec",
            "profile": False,
            "layer_info": False,
        },
        keep_raw=True,
    )
    trt_cmd3 = trt_p.build_command(
        ["--onnx=model.onnx", f"--exportTimes={custom_times}"], trt_ctx3
    )
    assert sum(arg.startswith("--exportTimes") for arg in trt_cmd3) == 1
    assert "--separateProfileRun" not in trt_cmd3
    assert not any(arg.startswith("--profilingVerbosity") for arg in trt_cmd3)
    trtexec_fixture.write_timing(custom_times)
    user_tables = trt_p.convert(trt_ctx3)
    assert {"steps", "kernels"} <= set(user_tables)
    assert (trt_ctx3.raw_dir / "user_times.json").exists()

    # jtop fixture conversion
    jtop_ctx = _ctx(tmp_path / "jtop_conv")
    jtop_fixture.write_trace(jtop_ctx.raw_dir / "jtop.json")
    jtop_tables = jtop_prof.JtopProfiler().convert(jtop_ctx)
    assert "samples" in jtop_tables
    assert cache_dir is not None


_EXPORT_HELP = "  --exportProfile=<file>      Write the profile information\n"
_SEPARATE_HELP = "  --separateProfileRun        Do not attach the profiler\n"
_DEPRECATED_HELP = (
    "  --separateProfileRun        [Deprecated] Separate profile run is now "
    "always enabled. This flag is a no-op.\n"
)


@pytest.mark.parametrize(
    ("help_text", "expected"),
    [
        (_EXPORT_HELP + _SEPARATE_HELP, True),
        (_EXPORT_HELP + _DEPRECATED_HELP, False),
        (_EXPORT_HELP, False),
        (_EXPORT_HELP + "  --separateProfileRunExtra   Other\n", False),
        ("", True),
        ("Starting container\n", True),
    ],
)
def test_trtexec_separate_profile_run_follows_help(
    tmp_path: pathlib.Path, help_text: str, expected: bool
) -> None:
    exe = "/opt/trt/bin/trtexec"
    with mock.patch.object(
        subprocess,
        "run",
        return_value=subprocess.CompletedProcess([exe, "--help"], 0, help_text),
    ):
        cmd = tensorrt_prof.TensorRTProfiler().build_command(
            [exe, "--onnx=model.onnx"], _ctx(tmp_path)
        )
    assert ("--separateProfileRun" in cmd) is expected
    assert any(arg.startswith("--exportTimes=") for arg in cmd)
    assert any(arg.startswith("--exportProfile=") for arg in cmd)


@pytest.mark.parametrize(
    ("options", "profiler_args", "expected"),
    [
        ({"separate_profile_run": False}, (), False),
        ({"times": False}, (), False),
        ({"profile": False}, (), False),
        ({}, ("--separateProfileRun",), True),
    ],
)
def test_trtexec_skips_help_probe_when_not_injecting_flag(
    tmp_path: pathlib.Path,
    options: dict[str, Any],
    profiler_args: tuple[str, ...],
    expected: bool,
) -> None:
    ctx = _ctx(tmp_path, options=options, profiler_args=profiler_args)
    with mock.patch.object(subprocess, "run") as run:
        cmd = tensorrt_prof.TensorRTProfiler().build_command(
            ["trtexec", "--onnx=model.onnx"], ctx
        )
    run.assert_not_called()
    assert cmd.count("--separateProfileRun") == int(expected)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        subprocess.CalledProcessError(1, ["trtexec", "--help"]),
        subprocess.TimeoutExpired(["trtexec", "--help"], 10),
    ],
)
def test_trtexec_help_probe_failure_keeps_the_flag(
    tmp_path: pathlib.Path, error: Exception
) -> None:
    with mock.patch.object(subprocess, "run", side_effect=error):
        cmd = tensorrt_prof.TensorRTProfiler().build_command(
            ["trtexec", "--onnx=model.onnx"], _ctx(tmp_path)
        )
    assert "--separateProfileRun" in cmd


def test_trtexec_startup_error_is_not_masked_by_probe(
    tmp_path: pathlib.Path,
) -> None:
    exe = tmp_path / "trtexec"
    exe.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
    exe.chmod(0o755)
    with pytest.raises(cta.ProfileCommandError) as info:
        cta.profile_command(
            "tensorrt",
            [str(exe), "--onnx=model.onnx"],
            out_dir=tmp_path / "bundle",
        )
    assert info.value.exit_code == 127


def test_trtexec_probe_uses_profile_command_environment(
    tmp_path: pathlib.Path,
) -> None:
    trtexec_fixture.write_timing(tmp_path / "times.json")
    trtexec_fixture.write_layers(
        tmp_path / "profile.json", tmp_path / "layer_info.json"
    )
    exe = tmp_path / "trtexec"
    exe.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, shutil, sys\n"
        "assert os.environ['CTA_TEST_TRT'] == '11'\n"
        "assert pathlib.Path('times.json').is_file()\n"
        "args = sys.argv[1:]\n"
        "if args == ['--help']:\n"
        "    print('  --separateProfileRun [Deprecated] Always enabled')\n"
        "    sys.exit(0)\n"
        "assert '--separateProfileRun' not in args\n"
        "for flag, source in [('exportTimes', 'times.json'), "
        "('exportProfile', 'profile.json'), "
        "('exportLayerInfo', 'layer_info.json')]:\n"
        "    dest = next(a.split('=', 1)[1] for a in args "
        "if a.startswith('--' + flag + '='))\n"
        "    shutil.copyfile(source, dest)\n",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    result = cta.profile_command(
        "tensorrt",
        ["./trtexec", "--onnx=model.onnx"],
        out_dir=tmp_path / "bundle",
        cwd=tmp_path,
        env={"CTA_TEST_TRT": "11"},
    )
    assert {"steps", "kernels", "trt_profile", "trt_engine"} <= set(
        result.tables
    )


def test_perf_command_and_script_conversion(tmp_path: pathlib.Path) -> None:
    perf_p = perf_prof.PerfProfiler()
    ctx = _ctx(
        tmp_path / "perf",
        options={
            "executable": "/usr/bin/perf",
            "freq": 100,
            "event": "cycles",
            "call_graph": "dwarf",
        },
        profiler_args=("-a",),
    )
    cmd = perf_p.build_command(["./app", "--run"], ctx)
    assert cmd[:4] == ["/usr/bin/perf", "record", "-F", "100"]
    assert "--call-graph" in cmd
    assert "-e" in cmd
    assert cmd[-3:] == ["--", "./app", "--run"]

    (ctx.raw_dir / "perf.script").write_text(
        _SAMPLE_PERF_SCRIPT, encoding="utf-8"
    )
    tables = perf_p.convert(ctx)
    cpu_df = tables["cpu_functions"]
    assert isinstance(cpu_df, type(perf_prof.parse_perf_script("")))
    by_name = {row["name"]: row for row in cpu_df.iter_rows(named=True)}
    assert by_name["hot_inner"]["samples"] == 2
    assert by_name["hot_inner"]["self_ns"] == 20_000_000
    assert by_name["hot_inner"]["stack"] == "main > driver_loop > hot_inner"
    assert by_name["driver_loop"]["samples"] == 0
    assert by_name["driver_loop"]["cum_ns"] == 20_000_000
    assert by_name["flat_leaf"]["samples"] == 1
    assert by_name["flat_leaf"]["module"] == "/usr/lib/libio.so"


def _perf_rows(text: str) -> dict[str, dict[str, Any]]:
    return {
        row["name"]: row
        for row in perf_prof.parse_perf_script(text).iter_rows(named=True)
    }


def test_perf_script_reads_call_graph_output() -> None:
    rows = _perf_rows(
        "python3    4242 [001]   100.010000:    1000000 task-clock:u: \n"
        "\t    7f0000001010 hot_inner+0x18 (/usr/lib/libcompute.so)\n"
        "\t    550000000100 main+0x10 (/usr/bin/python3)\n"
        "\n"
        "python3    4242 [001]   100.011000:    1000000 task-clock:u: \n"
        "\tffffffff81000000 __schedule+0x2f0 ([kernel.kallsyms])\n"
        "\t    7f0000001010 hot_inner+0x20 (/usr/lib/libcompute.so)\n"
        "\t    550000000100 main+0x10 (/usr/bin/python3)\n"
        "\n"
    )
    assert rows["hot_inner"]["samples"] == 1
    assert rows["hot_inner"]["self_ns"] == 1_000_000
    assert rows["hot_inner"]["cum_ns"] == 2_000_000
    assert rows["__schedule"]["module"] == "[kernel.kallsyms]"
    assert rows["__schedule"]["self_ns"] == 1_000_000
    assert rows["main"]["cum_ns"] == 2_000_000


def test_perf_script_reads_right_aligned_flat_headers() -> None:
    rows = _perf_rows(
        "         python3    4242   100.010000:     250000 cycles:u:  "
        "    7f0000002000 flat_leaf+0x4 (/usr/lib/libio.so)\n"
        "         python3    4242   100.020000:     250000 cycles:u:  "
        "    7f0000002000 flat_leaf+0x8 (/usr/lib/libio.so)\n"
    )
    assert rows["flat_leaf"]["samples"] == 2
    assert rows["flat_leaf"]["self_ns"] == 2 * round(1e9 / 99.0)

    clock = _perf_rows(
        "         python3    4242 [001]   100.010000:    1000000 "
        "cpu-clock:ppp:      7f0000002000 flat_leaf+0x4 (/usr/lib/libio.so)\n"
    )
    assert clock["flat_leaf"]["self_ns"] == 1_000_000


def test_perf_script_header_and_frame_lookalikes() -> None:
    hex_comm = _perf_rows(
        "            cafe    4242 [001]   100.010000:    1000000 task-clock: "
        "     7f0000002000 flat_leaf+0x4 (/usr/lib/libio.so)\n"
    )
    assert set(hex_comm) == {"flat_leaf"}
    assert hex_comm["flat_leaf"]["self_ns"] == 1_000_000

    jit = _perf_rows(
        "python3    4242 [001]   100.010000:    1000000 task-clock: \n"
        "\t    7f0000001010 run 12 3.5: tick: (/tmp/perf-4242.map)\n"
    )
    assert jit["run 12 3.5: tick:"]["self_ns"] == 1_000_000

    trace = _perf_rows(
        "python3    4242 [001]   100.010000:          1 sched:sched_switch: "
        "prev_comm=python3 prev_pid=4242 ==> next_comm=swapper/1\n"
        "\tffffffff81000000 __schedule+0x2f0 ([kernel.kallsyms])\n"
    )
    assert trace["__schedule"]["samples"] == 1


def test_chakra_times_the_host_trace_ops_with_kineto(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path / "chakra")
    calls: list[str] = []

    class _FakeObserver:
        def __init__(self) -> None:
            self.path = pathlib.Path()

        def register_callback(self, path: str) -> None:
            self.path = pathlib.Path(path)

        def start(self) -> None:
            calls.append("et start")

        def stop(self) -> None:
            calls.append("et stop")

        def unregister_callback(self) -> None:
            chakra_fixture.write_observer_trace(self.path, op_times=False)

    class _FakeKineto:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(f"kineto {kwargs['activities']}")

        def __enter__(self) -> None:
            calls.append("kineto start")

        def __exit__(self, *args: Any) -> None:
            calls.append("kineto stop")

        def export_chrome_trace(self, path: str) -> None:
            events = [
                {
                    "cat": "cpu_op",
                    "name": "op",
                    "dur": dur_us,
                    "args": {"Record function id": rf_id},
                }
                for rf_id, dur_us in ((10, 100), (11, 30), (12, 20), (13, 50))
            ]
            events.append({"cat": "cpu_op", "name": "untraced", "dur": 9})
            pathlib.Path(path).write_text(json.dumps({"traceEvents": events}))

    class _FakeActivity:
        CPU = "cpu"

    fake_torch_prof = types.ModuleType("torch.profiler")
    fake_torch_prof.__dict__.update(
        {
            "ExecutionTraceObserver": _FakeObserver,
            "profile": _FakeKineto,
            "ProfilerActivity": _FakeActivity,
        }
    )
    monkeypatch.setitem(sys.modules, "torch.profiler", fake_torch_prof)

    profiler = chakra_prof.ChakraProfiler()
    profiler.stop(profiler.start(ctx), ctx)
    nodes = profiler.convert(ctx)["nodes"]
    assert isinstance(nodes, pathlib.Path)
    durations = pl.read_parquet(nodes)["duration_ns"].to_list()
    assert calls == [
        "et start",
        "kineto ['cpu']",
        "kineto start",
        "kineto stop",
        "et stop",
    ]
    assert durations == [50_000, 30_000, 20_000, 50_000, 0, 0]


def test_kineto_jax_chakra_lifecycle_and_conversion(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Kineto mocked torch.profiler + real fixture conversion.
    k_ctx = _ctx(tmp_path / "kineto", options={"activities": "cpu"})
    events_seen: list[str] = []

    class _FakeActivity:
        CPU = "cpu"
        CUDA = "cuda"

    class _FakeTorchProf:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> _FakeTorchProf:
            events_seen.append("enter")
            return self

        def __exit__(self, *args: Any) -> None:
            events_seen.append("exit")

        def step(self) -> None:
            events_seen.append("step")

        def export_chrome_trace(self, path: str) -> None:
            kineto_fixture.write_trace(pathlib.Path(path))

    @contextlib.contextmanager
    def _fake_record_fn(name: str) -> Iterator[None]:
        events_seen.append(f"rf:{name}")
        yield

    fake_torch_prof = types.ModuleType("torch.profiler")
    fake_torch_prof.__dict__.update(
        {
            "ProfilerActivity": _FakeActivity,
            "profile": _FakeTorchProf,
            "record_function": _fake_record_fn,
        }
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.__dict__["profiler"] = fake_torch_prof
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", fake_torch_prof)

    kp = kineto_prof.KinetoProfiler()
    assert "-m" in kp.build_command(["python", "train.py"], k_ctx)
    k_state = kp.start(k_ctx)
    with kp.on_step(k_state, 0, k_ctx), kp.on_scope(k_state, "fwd", k_ctx):
        pass
    kp.stop(k_state, k_ctx)
    assert events_seen == [
        "enter",
        "rf:ProfilerStep#0",
        "rf:fwd",
        "step",
        "exit",
    ]
    k_tables = kp.convert(k_ctx)
    assert {"kernels", "steps", "runtime", "network_ops"} <= set(k_tables)

    # Chakra mocked ExecutionTraceObserver + real fixture conversion.
    c_ctx = _ctx(tmp_path / "chakra")

    class _FakeObserver:
        def __init__(self) -> None:
            self.path = ""

        def register_callback(self, path: str) -> None:
            self.path = path

        def start(self) -> None:
            pass

        def stop(self) -> None:
            chakra_fixture.write_host_trace(pathlib.Path(self.path))

        def unregister_callback(self) -> None:
            pass

    fake_torch_prof.__dict__["ExecutionTraceObserver"] = _FakeObserver
    cp = chakra_prof.ChakraProfiler()
    assert "-m" in cp.build_command(["python", "train.py"], c_ctx)
    c_state = cp.start(c_ctx)
    cp.stop(c_state, c_ctx)
    c_tables = cp.convert(c_ctx)
    assert {"nodes", "edges", "traffic"} <= set(c_tables)

    # JAX mocked jax.profiler + real fixture conversion.
    j_ctx = _ctx(tmp_path / "jax")
    jax_events: list[str] = []

    fake_jax_prof = types.ModuleType("jax.profiler")

    def _start_trace(log_dir: str, **kwargs: Any) -> None:
        jax_events.append("start")
        jax_fixture.write_trace(pathlib.Path(log_dir) / "host0.trace.json.gz")

    def _stop_trace() -> None:
        jax_events.append("stop")

    @contextlib.contextmanager
    def _step_ann(name: str, step_num: int = 0) -> Iterator[None]:
        jax_events.append(f"step:{step_num}")
        yield

    @contextlib.contextmanager
    def _trace_ann(name: str) -> Iterator[None]:
        jax_events.append(f"scope:{name}")
        yield

    fake_jax_prof.__dict__.update(
        {
            "start_trace": _start_trace,
            "stop_trace": _stop_trace,
            "StepTraceAnnotation": _step_ann,
            "TraceAnnotation": _trace_ann,
        }
    )
    fake_jax = types.ModuleType("jax")
    fake_jax.__dict__["profiler"] = fake_jax_prof
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.profiler", fake_jax_prof)

    jp = jax_prof.JaxProfiler()
    assert "-m" in jp.build_command(["python", "train.py"], j_ctx)
    j_state = jp.start(j_ctx)
    with jp.on_step(j_state, 1, j_ctx), jp.on_scope(j_state, "loss", j_ctx):
        pass
    jp.stop(j_state, j_ctx)
    assert jax_events == ["start", "step:1", "scope:loss", "stop"]
    j_tables = jp.convert(j_ctx)
    assert {"kernels", "steps", "runtime", "network_ops"} <= set(j_tables)


@pytest.mark.parametrize(
    "target",
    [["exit3.py"], ["-u", "exit3.py"], ["-X", "utf8", "-um", "exit3"]],
)
def test_cprofile_keeps_exit_code_and_interpreter_flags(
    tmp_path: pathlib.Path, target: list[str]
) -> None:
    (tmp_path / "exit3.py").write_text("import sys\nsys.exit(3)\n")
    with pytest.raises(cta.ProfileCommandError) as exc_info:
        cta.profile_command(
            "cprofile",
            [sys.executable, *target],
            out_dir=tmp_path / "out",
            cwd=tmp_path,
        )
    assert exc_info.value.exit_code == 3
    assert not (tmp_path / "out").exists()


def test_cprofile_target_needs_no_cta_and_sees_its_own_modules(
    tmp_path: pathlib.Path,
) -> None:
    # "base" is also a module next to the runner; the target's must win.
    (tmp_path / "base.py").write_text("VALUE = 41\n")
    (tmp_path / "main.py").write_text(
        "import sys\nimport base\nassert base.VALUE == 41\n"
        "assert sys.argv[1:] == ['--flag']\nsys.exit(0)\n"
    )
    result = cta.profile_command(
        "cprofile",
        [sys.executable, "-I", str(tmp_path / "main.py"), "--flag"],
        out_dir=tmp_path / "out",
    )
    assert "cpu_functions" in result.tables


def test_jtop_accepts_what_jetson_stats_returns(tmp_path: pathlib.Path) -> None:
    def _sampler() -> dict[str, object]:
        return {
            "time": datetime.datetime.now(),
            "uptime": datetime.timedelta(hours=1),
            "CPU1": 40,
            "CPU2": "OFF",
            "GPU": 73.0,
            "RAM": 1024.0,
            "Power VDD_GPU_SOC": 3000,
            "Power TOT": 9000,
        }

    with cta.profile(
        "jtop",
        out_dir=tmp_path / "out",
        options={"sampler": _sampler, "interval_s": 0.01},
    ):
        time.sleep(0.05)
    samples = pl.read_parquet(tmp_path / "out" / "tables" / "samples.parquet")
    row = samples.row(0, named=True)
    assert row["cpu_util_pct"] == 40.0
    assert row["power_total_w"] == 9.0
    assert row["power_gpu_w"] == 3.0


@pytest.mark.parametrize("rank", [0, 1])
def test_per_rank_captures_merge_as_separate_ranks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    script = tmp_path / "w.py"
    script.write_text("sum(range(1000))\n")
    monkeypatch.setenv("WORLD_SIZE", "2")
    for this_rank in (0, 1):
        monkeypatch.setenv("RANK", str(this_rank))
        cta.profile_command(
            "cprofile",
            [sys.executable, str(script)],
            out_dir=tmp_path / "out" / f"rank{this_rank}",
        )
    table = pl.read_parquet(
        tmp_path / "out" / f"rank{rank}" / "tables" / "cpu_functions.parquet"
    )
    assert table["rank"].unique().to_list() == [rank]
    manifest = json.loads(
        (tmp_path / "out" / f"rank{rank}" / "cta_profile.json").read_text()
    )
    assert manifest["world_size"] == 2


@pytest.mark.parametrize("workload", ["resnet", "gpt2"])
def test_real_per_rank_cprofile_captures_match_their_pstats(
    workload: str,
) -> None:
    run = REAL_CPU_DIR / workload / "ranks4"
    if not (run / "rank3" / "raw" / "profile.pstats").exists():
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py i)"
        )
    key = ["name", "module"]
    for rank in range(4):
        bundle = run / f"rank{rank}"
        table = pl.read_parquet(bundle / "tables" / "cpu_functions.parquet")
        parsed = cprofile_prof.parse_pstats_file(
            bundle / "raw" / "profile.pstats", rank=rank
        )
        assert table.sort(key).equals(parsed.sort(key))
        manifest = json.loads((bundle / "cta_profile.json").read_text())
        assert manifest["world_size"] == 4


def test_kineto_schedule_options_are_refused_on_the_command_line(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match=r"prof\.step"):
        cta.profile_command(
            "kineto",
            [sys.executable, "train.py"],
            out_dir=tmp_path / "out",
            options={"active": 2},
        )
    assert not (tmp_path / "out").exists()


def test_kineto_schedule_windows_are_one_rank(tmp_path: pathlib.Path) -> None:
    names = [
        kineto_prof._trace_path(tmp_path, f"kineto_trace_{window}")
        for window in range(2)
    ]
    assert [adapters_common.infer_rank(path, 7) for path in names] == [0, 0]


@pytest.mark.parametrize(
    ("has_schedule", "marked"), [(False, ["ProfilerStep#3"]), (True, [])]
)
def test_kineto_marks_a_step_only_when_torch_does_not(
    tmp_path: pathlib.Path, has_schedule: bool, marked: list[str]
) -> None:
    ranges: list[str] = []
    steps: list[None] = []

    @contextlib.contextmanager
    def _record_function(name: str) -> Iterator[None]:
        ranges.append(name)
        yield

    state = kineto_prof._KinetoState(
        prof=types.SimpleNamespace(step=lambda: steps.append(None)),
        torch_profiler=types.SimpleNamespace(record_function=_record_function),
        raw_dir=tmp_path,
        has_schedule=has_schedule,
    )
    with kineto_prof.KinetoProfiler().on_step(state, 3, None):  # type: ignore[arg-type]
        pass
    assert ranges == marked
    assert len(steps) == 1


def test_tag_rank_reads_a_table_in_a_bracketed_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    for name, value in (("run[1]", 1), ("run1", 2)):
        (tmp_path / name).mkdir()
        pl.DataFrame({"rank": [0], "x": [value]}).write_parquet(
            tmp_path / name / "steps.parquet"
        )
    tagged = base.tag_rank({"steps": tmp_path / "run[1]" / "steps.parquet"})
    assert isinstance(tagged["steps"], pl.DataFrame)
    assert tagged["steps"].rows() == [(1, 1)]


def _tag(
    monkeypatch: pytest.MonkeyPatch, ranks: dict[str, list[int]]
) -> dict[str, list[int]]:
    """The ranks of a profiler's tables after tagging, on Slurm task 1 of 2."""
    for key in ("RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    tagged = base.tag_rank(
        {
            name: pl.DataFrame({"rank": values}, schema={"rank": pl.Int32})
            for name, values in ranks.items()
        }
    )
    assert all(
        isinstance(frame, pl.DataFrame) and frame.schema["rank"] == pl.Int32
        for frame in tagged.values()
    )
    return {
        name: frame["rank"].to_list()
        for name, frame in tagged.items()
        if isinstance(frame, pl.DataFrame)
    }


def test_tag_rank_moves_every_rank_of_a_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ranks = {"kernels": [0, 1, 2], "gpu_metrics": [0, 0], "network_ops": [1]}
    assert _tag(monkeypatch, ranks) == {
        "kernels": [3, 4, 5],
        "gpu_metrics": [3, 3],
        "network_ops": [4],
    }


def test_tag_rank_keeps_real_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _tag(monkeypatch, {"kernels": [1], "steps": []}) == {
        "kernels": [1],
        "steps": [],
    }
