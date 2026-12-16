"""PyTorch Chakra ExecutionTraceObserver wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import importlib
from typing import Any

from cta import plugins
from cta.profiling import _inproc_runner
from cta.profiling import base


@dataclasses.dataclass
class _ChakraState:
    """Active PyTorch ExecutionTraceObserver handle."""

    observer: Any


def _import_observer() -> Any:
    """Imports ``torch.profiler.ExecutionTraceObserver`` lazily."""
    try:
        torch_prof = importlib.import_module("torch.profiler")
    except ImportError as exc:
        raise ImportError(
            "Cannot run 'chakra' profiler: PyTorch ('torch') is not installed."
        ) from exc
    observer_cls = getattr(torch_prof, "ExecutionTraceObserver", None)
    if observer_cls is None:
        raise RuntimeError(
            "Installed PyTorch version does not expose "
            "torch.profiler.ExecutionTraceObserver."
        )
    return observer_cls


@plugins.register_profiler("chakra", aliases=("chakra_host",))
class ChakraProfiler:
    """Wraps PyTorch ``ExecutionTraceObserver`` and converts via CTA.

    Captures a host execution trace JSON file and converts it with
    ``ChakraHostAdapter`` (or ``ChakraAdapter`` when ``.et`` files are present).
    """

    name = "chakra"
    version = "1.0"
    modes = ("inprocess", "subprocess")
    description = "Chakra Execution Trace Observer (PyTorch host ET)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Runs a Python command under this in-process Chakra observer."""
        return _inproc_runner.build_inproc_command("chakra", command, ctx)

    def start(self, ctx: base.ProfilerContext) -> _ChakraState:
        """Registers and starts ``ExecutionTraceObserver``."""
        observer_cls = _import_observer()
        # The adapter reads the rank from the name, for traffic src/dst.
        rank, world_size = base.launcher_rank()
        suffix = f"_rank{rank}" if world_size > 1 else ""
        out_path = ctx.raw_dir / f"host_execution_trace{suffix}.json"
        observer = observer_cls()
        observer.register_callback(str(out_path))
        observer.start()
        return _ChakraState(observer=observer)

    def stop(self, state: _ChakraState, ctx: base.ProfilerContext) -> None:
        """Stops and unregisters ``ExecutionTraceObserver``."""
        try:
            state.observer.stop()
        finally:
            state.observer.unregister_callback()

    def convert(
        self, ctx: base.ProfilerContext, state: _ChakraState | None = None
    ) -> dict[str, base.TableOutput]:
        """Converts captured ``.et`` or host ET ``.json`` via CTA adapters."""
        et_files = sorted(ctx.raw_dir.rglob("*.et"))
        if et_files:
            return dict(
                base.ingest_with_adapter("chakra", et_files, ctx.tables_dir)
            )
        json_files = sorted(ctx.raw_dir.rglob("*.json"))
        if not json_files:
            raise FileNotFoundError(
                f"chakra produced no .et or host ET .json files in "
                f"{ctx.raw_dir}"
            )
        return dict(
            base.ingest_with_adapter("chakra_host", json_files, ctx.tables_dir)
        )
