"""PyTorch Chakra ExecutionTraceObserver wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import importlib
import pathlib
import tempfile
from typing import Any

import orjson

from cta import plugins
from cta.profiling import _inproc_runner
from cta.profiling import base


@dataclasses.dataclass
class _ChakraState:
    """Active ExecutionTraceObserver and the Kineto profiler timing its ops."""

    observer: Any
    prof: Any
    trace_path: pathlib.Path


def _import_profiler() -> Any:
    """Imports ``torch.profiler`` lazily and checks for the observer."""
    try:
        torch_prof = importlib.import_module("torch.profiler")
    except ImportError as exc:
        raise ImportError(
            "Cannot run 'chakra' profiler: PyTorch ('torch') is not installed."
        ) from exc
    if getattr(torch_prof, "ExecutionTraceObserver", None) is None:
        raise RuntimeError(
            "Installed PyTorch version does not expose "
            "torch.profiler.ExecutionTraceObserver."
        )
    return torch_prof


def _add_op_times(prof: Any, trace_path: pathlib.Path) -> None:
    """Adds Kineto's op durations to a host trace as ``cta_op_times``.

    The host trace records no durations. Each entry is ``[rf_id, dur_us]``,
    from the CPU ops whose ``Record function id`` names a host trace node.
    """
    if not trace_path.is_file():
        return
    with tempfile.TemporaryDirectory() as tmp:
        kineto_path = pathlib.Path(tmp) / "kineto.json"
        prof.export_chrome_trace(str(kineto_path))
        events = orjson.loads(kineto_path.read_bytes()).get("traceEvents", ())
    op_times = [
        [event["args"]["Record function id"], event["dur"]]
        for event in events
        if event.get("cat") == "cpu_op"
        and "Record function id" in event.get("args", {})
        and "dur" in event
    ]
    payload = orjson.loads(trace_path.read_bytes())
    payload["cta_op_times"] = op_times
    trace_path.write_bytes(orjson.dumps(payload))


@plugins.register_profiler("chakra", aliases=("chakra_host",))
class ChakraProfiler:
    """Wraps PyTorch ``ExecutionTraceObserver`` and converts via CTA.

    Captures a host execution trace JSON file and converts it with
    ``ChakraHostAdapter`` (or ``ChakraAdapter`` when ``.et`` files are present).
    A CPU-only Kineto profile runs alongside, and its op durations are added
    to the host trace, which has none of its own.
    """

    name = "chakra"
    version = "1.1"
    modes = ("inprocess", "subprocess")
    description = "PyTorch host execution trace, timed by a CPU Kineto profile"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Runs a Python command under this in-process Chakra observer."""
        return _inproc_runner.build_inproc_command("chakra", command, ctx)

    def start(self, ctx: base.ProfilerContext) -> _ChakraState:
        """Starts ``ExecutionTraceObserver`` and a CPU Kineto profile."""
        torch_prof = _import_profiler()
        # The adapter reads the rank from the name, for traffic src/dst.
        rank, world_size = base.launcher_rank()
        suffix = f"_rank{rank}" if world_size > 1 else ""
        out_path = ctx.raw_dir / f"host_execution_trace{suffix}.json"
        observer = torch_prof.ExecutionTraceObserver()
        observer.register_callback(str(out_path))
        observer.start()
        prof = torch_prof.profile(activities=[torch_prof.ProfilerActivity.CPU])
        prof.__enter__()
        return _ChakraState(observer=observer, prof=prof, trace_path=out_path)

    def stop(self, state: _ChakraState, ctx: base.ProfilerContext) -> None:
        """Stops both, writes the host trace and adds the op durations."""
        try:
            state.prof.__exit__(None, None, None)
        finally:
            try:
                state.observer.stop()
            finally:
                state.observer.unregister_callback()
        _add_op_times(state.prof, state.trace_path)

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
