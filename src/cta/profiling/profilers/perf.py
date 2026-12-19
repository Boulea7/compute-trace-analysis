"""Linux ``perf`` sampling CPU wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import os
import re
import shutil
import subprocess

import polars as pl

from cta import plugins
from cta import table_schemas
from cta.profiling import base

_CONVERTER_TIMEOUT_S = float(os.environ.get("CTA_CONVERTER_TIMEOUT_S", "3600"))
# Matches standard `perf script` header lines:
#   python3 12345 [001] 1234.567890:   10101010 cycles:u: [optional flat frame]
_HEADER_RE = re.compile(
    r"^\s*(?P<comm>.+?)\s+(?P<tid>\d+(?:/\d+)?)\s+"
    r"(?:\[\d+\]\s+)?(?P<ts>\d+\.\d+):\s+"
    r"(?:(?P<period>\d+)\s+)?(?P<event>\S+?):(?:\s+(?P<rest>.*))?$"
)
# Matches indented call-stack lines:
#   7f8a12345678 symbol_name+0x12 (/usr/lib/libfoo.so)
_FRAME_RE = re.compile(
    r"^\s*[0-9a-fA-F]+\s+(?P<sym>.+?)\s+\((?P<dso>[^)]*)\)\s*$"
)
_OFFSET_RE = re.compile(r"\+0x[0-9a-fA-F]+$")
_NS_EVENTS = ("task-clock", "cpu-clock", "duration_time")


def _find_perf(ctx: base.ProfilerContext) -> str:
    """Returns the ``perf`` executable path or raises ``RuntimeError``."""
    exe = (
        ctx.options.get("executable")
        or shutil.which("perf")
        or os.environ.get("PERF_PATH")
    )
    if not exe:
        raise RuntimeError(
            "Cannot run 'perf' profiler: 'perf' executable not found on PATH "
            "(set PERF_PATH or pass --opt executable=/path/to/perf)."
        )
    return str(exe)


def _parse_frame(text: str) -> tuple[str, str] | None:
    """Extracts ``(symbol, dso)`` from a ``perf script`` frame line."""
    match = _FRAME_RE.match(text)
    if match is None:
        return None
    sym = _OFFSET_RE.sub("", match.group("sym").strip())
    dso = match.group("dso").strip()
    return sym or "[unknown]", dso


def _sample_duration_ns(event: str, period: int | None, freq_hz: float) -> int:
    """Estimates nanoseconds represented by one perf sample."""
    lower_event = event.lower()
    if period and any(token in lower_event for token in _NS_EVENTS):
        return int(period)
    return int(round(1e9 / max(freq_hz, 1.0)))


def parse_perf_script(
    text: str, *, freq_hz: float = 99.0, rank: int = 0
) -> pl.DataFrame:
    """Parses ``perf script`` output into a ``CPU_FUNCTIONS`` DataFrame.

    Self samples and self time are attributed to the leaf (innermost) frame of
    each sample; cumulative time is attributed to every distinct frame in the
    sample's call chain. The hottest observed folded stack (``outer > ... >
    inner``) is kept per leaf function.

    Args:
        text: Text output of ``perf script``.
        freq_hz: Sampling frequency in Hz used to estimate time for non-clock
            hardware counter events (such as ``cycles``).
        rank: Rank index written into the ``rank`` column.

    Returns:
        A Polars DataFrame conforming to ``table_schemas.CPU_FUNCTIONS``,
        sorted by ``self_ns`` descending.
    """
    # (name, module) -> [self_ns, cum_ns, samples]
    totals: dict[tuple[str, str], list[int]] = {}
    # (name, module) -> {folded_stack: count}
    stacks_by_key: dict[tuple[str, str], dict[str, int]] = {}

    current_dur_ns = 0
    current_frames: list[tuple[str, str]] = []

    def _flush() -> None:
        if not current_frames:
            return
        leaf = current_frames[0]
        entry = totals.setdefault(leaf, [0, 0, 0])
        entry[0] += current_dur_ns
        entry[2] += 1
        folded = " > ".join(sym for sym, _ in reversed(current_frames))
        stack_counts = stacks_by_key.setdefault(leaf, {})
        stack_counts[folded] = stack_counts.get(folded, 0) + 1

        seen: set[tuple[str, str]] = set()
        for frame in current_frames:
            if frame in seen:
                continue
            seen.add(frame)
            frame_entry = totals.setdefault(frame, [0, 0, 0])
            frame_entry[1] += current_dur_ns

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            _flush()
            current_frames = []
            continue
        # Call-chain lines start with a tab; headers never do.
        header = None if raw_line[0] == "\t" else _HEADER_RE.match(raw_line)
        if header is None:
            if raw_line[0].isspace():
                parsed = _parse_frame(raw_line)
                if parsed is not None:
                    current_frames.append(parsed)
            continue
        _flush()
        current_frames = []
        period_str = header.group("period")
        period = int(period_str) if period_str else None
        current_dur_ns = _sample_duration_ns(
            header.group("event"), period, freq_hz
        )
        rest = (header.group("rest") or "").strip()
        if rest:
            parsed = _parse_frame(rest)
            if parsed is not None:
                current_frames.append(parsed)
    _flush()

    if not totals:
        return pl.DataFrame(schema=table_schemas.CPU_FUNCTIONS)

    rows = []
    for (name, module), (self_ns, cum_ns, samples) in totals.items():
        stack_counts = stacks_by_key.get((name, module))
        top_stack = (
            max(stack_counts.items(), key=lambda item: item[1])[0]
            if stack_counts
            else ""
        )
        rows.append(
            {
                "name": name,
                "module": module,
                "calls": 0,
                "self_ns": self_ns,
                "cum_ns": max(cum_ns, self_ns),
                "samples": samples,
                "stack": top_stack,
                "rank": int(rank),
            }
        )
    return table_schemas.conform(
        pl.DataFrame(rows), table_schemas.CPU_FUNCTIONS
    ).sort(["self_ns", "cum_ns", "name"], descending=[True, True, False])


@plugins.register_profiler("perf")
class PerfProfiler:
    """Wraps Linux ``perf record`` + ``perf script`` into ``cpu_functions``.

    Options (``--opt key=value``):
        freq: Sampling frequency in Hz (default ``99``).
        event: Optional perf event name passed via ``-e`` (e.g. ``"cycles"``).
        call_graph: Optional call-graph unwinding mode (e.g. ``"dwarf"``,
            ``"fp"``).
        executable: Explicit path to the ``perf`` binary.
    """

    name = "perf"
    version = "1.0"
    modes = ("subprocess",)
    description = "Linux perf sampling CPU profiler (perf record + script)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Builds the ``perf record`` command wrapping ``command``."""
        perf_exe = _find_perf(ctx)
        freq = int(ctx.options.get("freq", 99))
        out_path = ctx.raw_dir / "perf.data"
        cmd = [perf_exe, "record", "-F", str(freq), "-g", "-o", str(out_path)]
        call_graph = ctx.options.get("call_graph")
        if call_graph is not None:
            cmd.extend(["--call-graph", str(call_graph)])
        event = ctx.options.get("event")
        if event is not None:
            cmd.extend(["-e", str(event)])
        cmd.extend(ctx.profiler_args)
        cmd.append("--")
        cmd.extend(command)
        return cmd

    def convert(self, ctx: base.ProfilerContext) -> dict[str, base.TableOutput]:
        """Converts ``perf.data`` (or pre-dumped ``perf.script``) to CTA."""
        freq_hz = float(ctx.options.get("freq", 99))
        script_files = sorted(ctx.raw_dir.rglob("*.script"))
        if script_files:
            frames = [
                parse_perf_script(
                    path.read_text(encoding="utf-8", errors="ignore"),
                    freq_hz=freq_hz,
                    rank=rank,
                )
                for rank, path in enumerate(script_files)
            ]
        else:
            data_files = sorted(ctx.raw_dir.rglob("*.data"))
            if not data_files:
                raise FileNotFoundError(
                    f"perf produced no perf.data or .script files in "
                    f"{ctx.raw_dir}"
                )
            perf_exe = _find_perf(ctx)
            frames = []
            for rank, data_path in enumerate(data_files):
                completed = subprocess.run(
                    [perf_exe, "script", "-i", str(data_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=_CONVERTER_TIMEOUT_S,
                )
                if ctx.keep_raw:
                    (data_path.with_suffix(".script")).write_text(
                        completed.stdout, encoding="utf-8"
                    )
                frames.append(
                    parse_perf_script(
                        completed.stdout, freq_hz=freq_hz, rank=rank
                    )
                )
        non_empty = [frame for frame in frames if frame.height]
        cpu_df = (
            pl.concat(non_empty)
            if non_empty
            else pl.DataFrame(schema=table_schemas.CPU_FUNCTIONS)
        )
        return {"cpu_functions": cpu_df}
