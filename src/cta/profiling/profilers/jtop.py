"""NVIDIA Jetson ``jtop`` background telemetry sidecar profiler."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import datetime as datetime_module
import importlib
import pathlib
import threading
import time
from typing import Any

import orjson

from cta import plugins
from cta.profiling import base


@dataclasses.dataclass
class _JtopState:
    """Mutable state of an active jtop background sampling thread."""

    stop_event: threading.Event
    thread: threading.Thread
    samples: list[dict[str, Any]]
    output_path: pathlib.Path
    error: BaseException | None = None


def _json_default(value: object) -> object:
    """Serialises the values ``jtop.stats`` holds that JSON has no type for."""
    if isinstance(value, datetime_module.timedelta):  # ``uptime``
        return value.total_seconds()
    return str(value)


def _default_sampler(
    stop_event: threading.Event,
    interval_s: float,
    samples: list[dict[str, Any]],
) -> None:
    """Samples Jetson hardware stats with the ``jtop`` Python package."""
    try:
        jtop_mod = importlib.import_module("jtop")
    except ImportError as exc:
        raise RuntimeError(
            "Cannot run 'jtop' profiler: the 'jetson-stats' (jtop) Python "
            "package is not installed."
        ) from exc

    with jtop_mod.jtop(interval=interval_s) as jetson:
        while jetson.ok() and not stop_event.is_set():
            stats = dict(jetson.stats)
            stats.setdefault("time", time.time())
            # ``stats`` gives memory as a used fraction; CTA's tables hold MB.
            for key in ("RAM", "SWAP"):
                stats[key] = jetson.memory[key]["used"] / 1024  # from KiB
            samples.append(stats)
            stop_event.wait(interval_s)


@plugins.register_profiler("jtop")
class JtopProfiler:
    """Samples Jetson power, utilisation and thermals as a sidecar or primary.

    Options (``--opt key=value``):
        interval_s: Sampling period in seconds (default ``0.5``).
        sampler: Optional callable ``() -> dict[str, Any]`` for testing or
            custom telemetry sources in Python.
    """

    name = "jtop"
    version = "1.0"
    modes = ("sidecar",)
    description = "Jetson jtop power, thermal & utilisation telemetry sidecar"

    def start(self, ctx: base.ProfilerContext) -> _JtopState:
        """Starts background jtop telemetry polling."""
        interval_s = float(ctx.options.get("interval_s", 0.5))
        custom_sampler: Callable[[], dict[str, Any]] | None = ctx.options.get(
            "sampler"
        )
        if custom_sampler is None:
            try:
                importlib.import_module("jtop")
            except ImportError as exc:
                raise RuntimeError(
                    "Cannot run 'jtop' profiler: the 'jetson-stats' (jtop) "
                    "Python package is not installed."
                ) from exc

        stop_event = threading.Event()
        samples: list[dict[str, Any]] = []
        output_path = ctx.raw_dir / "jtop_samples.json"
        state = _JtopState(
            stop_event=stop_event,
            thread=threading.Thread(),
            samples=samples,
            output_path=output_path,
        )

        def _worker() -> None:
            try:
                if custom_sampler is not None:
                    while not stop_event.is_set():
                        sample = dict(custom_sampler())
                        sample.setdefault("time", time.time())
                        samples.append(sample)
                        stop_event.wait(interval_s)
                else:
                    _default_sampler(stop_event, interval_s, samples)
            except BaseException as exc:
                state.error = exc

        thread = threading.Thread(
            target=_worker, name="cta-jtop-sampler", daemon=True
        )
        state.thread = thread
        thread.start()
        return state

    def stop(self, state: _JtopState, ctx: base.ProfilerContext) -> None:
        """Stops the background sampler and flushes captured JSON samples."""
        state.stop_event.set()
        state.thread.join(timeout=5.0)
        if state.samples:
            state.output_path.write_bytes(
                orjson.dumps(
                    state.samples,
                    default=_json_default,
                    option=orjson.OPT_INDENT_2,
                )
            )
        if state.error is not None:
            raise state.error

    def convert(
        self, ctx: base.ProfilerContext, state: _JtopState | None = None
    ) -> dict[str, base.TableOutput]:
        """Converts captured jtop JSON samples via ``JtopAdapter``."""
        json_files = sorted(ctx.raw_dir.rglob("*.json"))
        if not json_files:
            raise FileNotFoundError(
                f"jtop captured no telemetry samples in {ctx.raw_dir}"
            )
        return dict(
            base.ingest_with_adapter("jtop", json_files, ctx.tables_dir)
        )
