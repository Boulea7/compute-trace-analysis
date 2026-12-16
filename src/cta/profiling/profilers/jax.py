"""JAX / XProf wrapper profiler."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import importlib
from typing import Any

from cta import plugins
from cta.profiling import _inproc_runner
from cta.profiling import base


@dataclasses.dataclass
class _JaxState:
    """Active JAX profiler module handle."""

    jax_profiler: Any


def _import_jax_profiler() -> Any:
    """Imports ``jax.profiler`` lazily."""
    try:
        return importlib.import_module("jax.profiler")
    except ImportError as exc:
        raise ImportError(
            "Cannot run 'jax' profiler: JAX ('jax') is not installed."
        ) from exc


@plugins.register_profiler("jax", aliases=("xprof",))
class JaxProfiler:
    """Wraps ``jax.profiler.start_trace`` / ``stop_trace`` via ``JaxAdapter``.

    Options (``--opt key=value``):
        create_perfetto_trace: Emit Perfetto JSON trace (default ``True``).
        create_perfetto_link: Open/print Perfetto UI link (default ``False``).
    """

    name = "jax"
    version = "1.0"
    modes = ("inprocess", "subprocess")
    description = "JAX / XProf profiler (jax.profiler)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Runs a Python command under this in-process JAX profiler."""
        return _inproc_runner.build_inproc_command("jax", command, ctx)

    def start(self, ctx: base.ProfilerContext) -> _JaxState:
        """Starts a JAX profiler trace session writing into ``ctx.raw_dir``."""
        jax_profiler = _import_jax_profiler()
        jax_profiler.start_trace(
            str(ctx.raw_dir),
            create_perfetto_link=bool(
                ctx.options.get("create_perfetto_link", False)
            ),
            create_perfetto_trace=bool(
                ctx.options.get("create_perfetto_trace", True)
            ),
        )
        return _JaxState(jax_profiler=jax_profiler)

    @contextlib.contextmanager
    def on_step(
        self, state: _JaxState, step_id: int, ctx: base.ProfilerContext
    ) -> Iterator[None]:
        """Wraps a step in ``jax.profiler.StepTraceAnnotation``."""
        with state.jax_profiler.StepTraceAnnotation("step", step_num=step_id):
            yield

    @contextlib.contextmanager
    def on_scope(
        self, state: _JaxState, name: str, ctx: base.ProfilerContext
    ) -> Iterator[None]:
        """Wraps a scope in ``jax.profiler.TraceAnnotation``."""
        with state.jax_profiler.TraceAnnotation(name):
            yield

    def stop(self, state: _JaxState, ctx: base.ProfilerContext) -> None:
        """Stops the active JAX trace session."""
        state.jax_profiler.stop_trace()

    def convert(
        self, ctx: base.ProfilerContext, state: _JaxState | None = None
    ) -> dict[str, base.TableOutput]:
        """Converts captured JAX/XProf trace files via ``JaxAdapter``."""
        adapter = plugins.ADAPTERS["jax"]
        matched = sorted(
            path
            for path in ctx.raw_dir.rglob("*")
            if path.is_file() and adapter.detect(path)
        )
        if not matched:
            raise FileNotFoundError(
                f"jax produced no recognized XProf/Perfetto files in "
                f"{ctx.raw_dir}"
            )
        return dict(base.ingest_with_adapter("jax", matched, ctx.tables_dir))
