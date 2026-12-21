"""Tests for cta.profiling.runner."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib
import sys
import types

import pytest

import cta
from cta.profiling import base
from cta.profiling.profilers import chakra as chakra_prof
from tests._fixtures import chakra as chakra_fixture

_JTOP_OPTIONS = {"interval_s": 0.01, "sampler": lambda: {"GPU": 50.0}}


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


class _FakeKineto:
    def __init__(self, **kwargs: object) -> None:
        pass

    def __enter__(self) -> None:
        pass

    def __exit__(self, *args: object) -> None:
        pass

    def export_chrome_trace(self, path: str) -> None:
        pathlib.Path(path).write_text('{"traceEvents": []}')


_FAKE_TORCH_PROFILER = types.SimpleNamespace(
    ExecutionTraceObserver=_FakeObserver,
    profile=_FakeKineto,
    ProfilerActivity=types.SimpleNamespace(CPU="cpu"),
)


def test_session_keeps_sidecar_raw_out_of_primary_raw_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        chakra_prof, "_import_profiler", lambda: _FAKE_TORCH_PROFILER
    )
    out_dir = tmp_path / "run"
    with cta.profile(
        "chakra",
        out_dir=out_dir,
        keep_raw=True,
        sidecar="jtop",
        sidecar_options=_JTOP_OPTIONS,
    ) as prof:
        pass

    assert prof.result is not None
    assert {"nodes", "samples"} <= set(prof.result.tables)
    assert (out_dir / "raw" / "host_execution_trace.json").is_file()
    assert (out_dir / "raw" / "sidecar" / "jtop_samples.json").is_file()


def test_profile_command_keeps_sidecar_raw_out_of_primary_raw_dir(
    tmp_path: pathlib.Path,
) -> None:
    seen: list[pathlib.Path] = []

    class _Primary:
        name = "primary"
        version = "1.0"
        modes = ("subprocess",)
        description = "Primary that records its raw_dir"

        def build_command(
            self, command: Sequence[str], ctx: base.ProfilerContext
        ) -> list[str]:
            (ctx.raw_dir / "primary.json").write_text("{}")
            return list(command)

        def convert(
            self, ctx: base.ProfilerContext
        ) -> dict[str, base.TableOutput]:
            seen.extend(ctx.raw_dir.rglob("*"))
            ctx.recorder.add_cpu_function("fn", 1_000, calls=1)
            return dict(ctx.recorder.to_tables())

    out_dir = tmp_path / "run"
    result = cta.profile_command(
        _Primary(),
        [sys.executable, "-c", "pass"],
        out_dir=out_dir,
        keep_raw=True,
        sidecar="jtop",
        sidecar_options=_JTOP_OPTIONS,
    )

    assert [path.name for path in seen] == ["primary.json"]
    assert {"cpu_functions", "samples"} <= set(result.tables)
    assert (out_dir / "raw" / "primary.json").is_file()
    assert (out_dir / "raw" / "sidecar" / "jtop_samples.json").is_file()


def test_failed_session_keeps_sidecar_raw(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        chakra_prof, "_import_profiler", lambda: _FAKE_TORCH_PROFILER
    )
    out_dir = tmp_path / "run"
    with (
        pytest.raises(RuntimeError, match="boom"),
        cta.profile(
            "chakra",
            out_dir=out_dir,
            keep_raw=True,
            sidecar="jtop",
            sidecar_options=_JTOP_OPTIONS,
        ),
    ):
        raise RuntimeError("boom")

    assert (out_dir / "raw" / "host_execution_trace.json").is_file()
    assert (out_dir / "raw" / "sidecar" / "jtop_samples.json").is_file()
