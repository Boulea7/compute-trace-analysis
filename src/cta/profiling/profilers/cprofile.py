"""Python stdlib ``cProfile`` wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import cProfile
import pathlib
import pstats
from typing import Any

import polars as pl

from cta import plugins
from cta import table_schemas
from cta.profiling import _cprofile_runner
from cta.profiling import _inproc_runner
from cta.profiling import base


def _format_func_key(
    filename: str, lineno: int, funcname: str
) -> tuple[str, str]:
    """Formats a cProfile ``(filename, lineno, funcname)`` into name/module."""
    if filename == "~" and lineno == 0:
        return funcname, "builtins"
    short_file = pathlib.Path(filename).name if filename else ""
    display = f"{short_file}:{lineno}:{funcname}" if short_file else funcname
    return display, filename


def parse_pstats_file(path: pathlib.Path, *, rank: int = 0) -> pl.DataFrame:
    """Converts a ``.pstats`` file into a ``CPU_FUNCTIONS`` DataFrame.

    Args:
        path: Path to a binary file produced by ``cProfile.Profile.dump_stats``
            or ``python -m cProfile -o``.
        rank: Rank index written into the ``rank`` column.

    Returns:
        A Polars DataFrame conforming to ``table_schemas.CPU_FUNCTIONS``,
        sorted by ``self_ns`` descending.
    """
    stats_obj = pstats.Stats(str(path))
    raw_stats: dict[Any, Any] = getattr(stats_obj, "stats", {})
    rows: list[dict[str, Any]] = []
    for (filename, lineno, funcname), values in raw_stats.items():
        _, total_calls, total_time_s, cum_time_s, _ = values
        name, module = _format_func_key(
            str(filename), int(lineno), str(funcname)
        )
        rows.append(
            {
                "name": name,
                "module": module,
                "calls": int(total_calls),
                "self_ns": int(round(float(total_time_s) * 1e9)),
                "cum_ns": int(round(float(cum_time_s) * 1e9)),
                "samples": 0,
                "stack": "",
                "rank": int(rank),
            }
        )
    if not rows:
        return pl.DataFrame(schema=table_schemas.CPU_FUNCTIONS)
    return table_schemas.conform(
        pl.DataFrame(rows), table_schemas.CPU_FUNCTIONS
    ).sort(["self_ns", "cum_ns", "name"], descending=[True, True, False])


@plugins.register_profiler("cprofile")
class CProfileProfiler:
    """Wraps Python's stdlib ``cProfile`` and emits ``cpu_functions``.

    Works both in-process (``with cta.profile("cprofile"):``) and via CLI
    (``cta profile cprofile -- python script.py``).

    Options (``--opt key=value``):
        builtins: Profile built-in C functions (default ``True``).
    """

    name = "cprofile"
    version = "1.0"
    modes = ("inprocess", "subprocess")
    description = "Python stdlib deterministic CPU function profiler (cProfile)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Builds the command running the target under the cProfile runner.

        Raises:
            ValueError: ``--arg`` flags were given; cProfile takes none.
        """
        if ctx.profiler_args:
            raise ValueError(
                "The 'cprofile' profiler takes no --arg flags; see "
                "'--opt builtins=false'."
            )
        python_exe, flags, target_args = _inproc_runner.split_python_target(
            command
        )
        return [
            python_exe,
            *flags,
            str(pathlib.Path(_cprofile_runner.__file__)),
            str(ctx.raw_dir / "profile.pstats"),
            "1" if ctx.options.get("builtins", True) else "0",
            *target_args,
        ]

    def start(self, ctx: base.ProfilerContext) -> cProfile.Profile:
        """Starts an in-process ``cProfile.Profile`` instance."""
        profiler = cProfile.Profile(
            builtins=bool(ctx.options.get("builtins", True))
        )
        profiler.enable()
        return profiler

    def stop(self, state: cProfile.Profile, ctx: base.ProfilerContext) -> None:
        """Stops ``cProfile`` and dumps raw stats into ``ctx.raw_dir``."""
        state.disable()
        state.dump_stats(str(ctx.raw_dir / "profile.pstats"))

    def convert(
        self,
        ctx: base.ProfilerContext,
        state: cProfile.Profile | None = None,
    ) -> dict[str, base.TableOutput]:
        """Converts captured ``.pstats`` files to ``cpu_functions``."""
        pstats_files = sorted(ctx.raw_dir.rglob("*.pstats"))
        if not pstats_files:
            raise FileNotFoundError(
                f"cprofile produced no .pstats files in {ctx.raw_dir}"
            )
        frames = [
            parse_pstats_file(path, rank=rank)
            for rank, path in enumerate(pstats_files)
        ]
        non_empty = [frame for frame in frames if frame.height]
        cpu_df = (
            pl.concat(non_empty)
            if non_empty
            else pl.DataFrame(schema=table_schemas.CPU_FUNCTIONS)
        )
        return {"cpu_functions": cpu_df}
