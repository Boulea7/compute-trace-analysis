"""PyTorch Profiler / Kineto wrapper profiler."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import gzip
import importlib
import pathlib
import shutil
from typing import Any

from cta import plugins
from cta.profiling import _inproc_runner
from cta.profiling import base

_SCHEDULE_OPTIONS = frozenset({"wait", "warmup", "active", "repeat"})


@dataclasses.dataclass
class _KinetoState:
    """Active PyTorch profiler state."""

    prof: Any
    torch_profiler: Any
    raw_dir: pathlib.Path
    has_schedule: bool
    exported_count: int = 0


def _import_torch() -> tuple[Any, Any]:
    """Imports ``torch`` and ``torch.profiler`` lazily."""
    try:
        torch_mod = importlib.import_module("torch")
        torch_prof = importlib.import_module("torch.profiler")
    except ImportError as exc:
        raise ImportError(
            "Cannot run 'kineto' profiler: PyTorch ('torch') is not installed."
        ) from exc
    return torch_mod, torch_prof


def _resolve_activities(
    raw_activities: Any, torch_mod: Any, torch_prof: Any
) -> list[Any]:
    """Resolves ``activities`` option into ``ProfilerActivity`` values."""
    activity_cls = torch_prof.ProfilerActivity
    if raw_activities is None:
        activities = [activity_cls.CPU]
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            activities.append(activity_cls.CUDA)
        return activities
    if isinstance(raw_activities, str):
        names = [item.strip().upper() for item in raw_activities.split(",")]
    else:
        names = [str(item).strip().upper() for item in raw_activities]
    resolved: list[Any] = []
    for name in names:
        if not name:
            continue
        if not hasattr(activity_cls, name):
            raise ValueError(f"Unknown PyTorch ProfilerActivity: {name!r}")
        resolved.append(getattr(activity_cls, name))
    return resolved


def _trace_path(raw_dir: pathlib.Path, stem: str) -> pathlib.Path:
    """Names a trace file after the launcher's rank.

    The rank is always in the name: the adapter would otherwise number several
    schedule windows of one process 0, 1, ... as if they were ranks.
    """
    rank, _ = base.launcher_rank()
    return raw_dir / f"{stem}_rank{rank}.json.gz"


def _export_gzipped_chrome_trace(
    prof: Any, out_gz: pathlib.Path
) -> pathlib.Path:
    """Exports a PyTorch Chrome trace and compresses it with gzip."""
    tmp_json = out_gz.with_suffix("")
    prof.export_chrome_trace(str(tmp_json))
    with tmp_json.open("rb") as src, gzip.open(out_gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp_json.unlink(missing_ok=True)
    return out_gz


@plugins.register_profiler("kineto", aliases=("torch", "pytorch"))
class KinetoProfiler:
    """Wraps ``torch.profiler.profile`` and converts via ``KinetoAdapter``.

    Options (``--opt key=value``):
        activities: Comma-separated activities (e.g. ``"cpu,cuda"``).
        record_shapes: Record tensor shapes (default ``True``).
        with_stack: Capture Python call stacks (default ``False``).
        profile_memory: Record tensor memory allocations (default ``False``).
        wait: Optional schedule wait steps.
        warmup: Optional schedule warmup steps.
        active: Optional schedule active steps.
        repeat: Optional schedule repeat count (default ``1`` when scheduled).
    """

    name = "kineto"
    version = "1.0"
    modes = ("inprocess", "subprocess")
    description = "PyTorch Kineto profiler (torch.profiler)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Runs a Python command under this in-process Kineto profiler.

        Raises:
            ValueError: A schedule option was given. A schedule advances on
                ``prof.step()``, which only ``with cta.profile(...)`` offers.
        """
        scheduled = sorted(_SCHEDULE_OPTIONS & set(ctx.options))
        if scheduled:
            raise ValueError(
                f"Options {scheduled} need 'with cta.profile(\"kineto\")' and "
                "prof.step(); 'cta profile kineto' records the whole run."
            )
        return _inproc_runner.build_inproc_command("kineto", command, ctx)

    def start(self, ctx: base.ProfilerContext) -> _KinetoState:
        """Starts ``torch.profiler.profile``."""
        torch_mod, torch_prof = _import_torch()
        activities = _resolve_activities(
            ctx.options.get("activities"), torch_mod, torch_prof
        )
        kwargs: dict[str, Any] = {
            "activities": activities,
            "record_shapes": bool(ctx.options.get("record_shapes", True)),
            "with_stack": bool(ctx.options.get("with_stack", False)),
            "profile_memory": bool(ctx.options.get("profile_memory", False)),
        }
        has_schedule = any(
            key in ctx.options for key in ("wait", "warmup", "active")
        )
        state = _KinetoState(
            prof=None,
            torch_profiler=torch_prof,
            raw_dir=ctx.raw_dir,
            has_schedule=has_schedule,
        )
        if has_schedule:
            kwargs["schedule"] = torch_prof.schedule(
                wait=int(ctx.options.get("wait", 0)),
                warmup=int(ctx.options.get("warmup", 1)),
                active=int(ctx.options.get("active", 3)),
                repeat=int(ctx.options.get("repeat", 1)),
            )

            def _on_trace_ready(ready_prof: Any) -> None:
                idx = state.exported_count
                state.exported_count += 1
                _export_gzipped_chrome_trace(
                    ready_prof,
                    _trace_path(ctx.raw_dir, f"kineto_trace_{idx}"),
                )

            kwargs["on_trace_ready"] = _on_trace_ready

        prof = torch_prof.profile(**kwargs)
        prof.__enter__()
        state.prof = prof
        return state

    @contextlib.contextmanager
    def on_step(
        self,
        state: _KinetoState,
        step_id: int,
        ctx: base.ProfilerContext,
    ) -> Iterator[None]:
        """Marks one step and advances the schedule.

        With a schedule, ``torch.profiler`` emits the ``ProfilerStep#N`` ranges
        itself (numbered by ``step()`` calls); a second range here would count
        every step twice.
        """
        if state.has_schedule:
            yield
        else:
            name = f"ProfilerStep#{step_id}"
            with state.torch_profiler.record_function(name):
                yield
        state.prof.step()

    @contextlib.contextmanager
    def on_scope(
        self, state: _KinetoState, name: str, ctx: base.ProfilerContext
    ) -> Iterator[None]:
        """Emits a ``torch.profiler.record_function`` range."""
        with state.torch_profiler.record_function(name):
            yield

    def stop(self, state: _KinetoState, ctx: base.ProfilerContext) -> None:
        """Stops ``torch.profiler.profile`` and exports the Chrome trace."""
        state.prof.__exit__(None, None, None)
        if not state.has_schedule or state.exported_count == 0:
            try:
                _export_gzipped_chrome_trace(
                    state.prof, _trace_path(state.raw_dir, "kineto_trace")
                )
            except AssertionError as exc:
                raise RuntimeError(
                    "The kineto schedule never recorded: run at least "
                    "wait + warmup + 1 steps inside prof.step()."
                ) from exc

    def convert(
        self, ctx: base.ProfilerContext, state: _KinetoState | None = None
    ) -> dict[str, base.TableOutput]:
        """Converts captured Kineto Chrome trace(s) via ``KinetoAdapter``."""
        gz_files = sorted(ctx.raw_dir.rglob("*.json.gz"))
        json_files = sorted(ctx.raw_dir.rglob("*.json"))
        selected = gz_files or json_files
        if not selected:
            raise FileNotFoundError(
                f"kineto produced no .json/.json.gz traces in {ctx.raw_dir}"
            )
        return dict(
            base.ingest_with_adapter("kineto", selected, ctx.tables_dir)
        )
