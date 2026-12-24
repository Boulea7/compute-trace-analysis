"""NVIDIA Nsight Systems (.nsys-rep and .sqlite) trace adapter.

A ``.nsys-rep`` report is read through its SQLite export. GPU activities are
attributed to the NVTX step and scope ranges of the thread that launched them,
matched through the CUDA runtime call's correlation id.
"""

from __future__ import annotations

import ast
import contextlib
import math
import os
import pathlib
import shutil
import sqlite3
import subprocess
from typing import Any, NamedTuple
import warnings

import numpy as np
import polars as pl

from cta import models
from cta import plugins
from cta import table_schemas
from cta.adapters import common
from cta.adapters import runtime_calls
from cta.adapters.nsys import _parser
from cta.adapters.nsys import network_ops
from cta.analysis import alignment
from cta.analysis import intervals
from cta.analysis import network

# Step ranges of one report, before duration and rank are added.
_STEP_RANGES_SCHEMA = {
    "step": pl.Int32,
    "start_ns": pl.Int64,
    "end_ns": pl.Int64,
}

# "iter" must start a word ("writer_0"); "step" need not ("timestep_4").
_STEP_PATTERN = (
    r"(?i)(?:step"
    r"|(?:^|[\W\d_])(?:iter|iteration|inference)"
    r"|(?-i:I(?:ter|teration|nference))"
    r")[#_\s:-]*(\d+)"
)
_MAX_STEP = np.iinfo(np.int32).max
# Tables of which any one marks an SQLite file as an Nsight Systems export.
_NSYS_MARKER_TABLES = frozenset(
    {
        "StringIds",
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "NVTX_EVENTS",
        "GPU_METRICS",
        "GENERIC_EVENT",
    }
)


_CONVERTER_TIMEOUT_S = float(os.environ.get("CTA_CONVERTER_TIMEOUT_S", "3600"))


def _resolve_sqlite(path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Returns the SQLite export to read for a report or SQLite file.

    A ``.sqlite`` path is returned as is. For a report, a sibling ``.sqlite``
    at least as new as the report is reused; otherwise the report is exported
    into ``out_dir`` with ``nsys export`` (``nsys`` on PATH, or ``NSYS_PATH``
    or ``NSYS``). Without ``nsys``, an older sibling is used.

    Args:
        path: A ``.nsys-rep`` report or a ``.sqlite`` export.
        out_dir: The directory a fresh export is written to.

    Returns:
        The path of the SQLite export.

    Raises:
        RuntimeError: ``nsys`` is unavailable and no sibling export exists.
    """
    if path.suffix.lower() == ".sqlite":
        return path
    sibling_path = path.with_suffix(".sqlite")
    if (
        sibling_path.exists()
        and sibling_path.stat().st_mtime_ns >= path.stat().st_mtime_ns
    ):
        return sibling_path
    nsys_executable = (
        shutil.which("nsys")
        or os.environ.get("NSYS_PATH")
        or os.environ.get("NSYS")
    )
    export_path = out_dir / f"{path.stem}.sqlite"
    if nsys_executable:
        subprocess.run(
            [
                nsys_executable,
                "export",
                "-t",
                "sqlite",
                "--force-overwrite=true",
                "-o",
                str(export_path),
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_CONVERTER_TIMEOUT_S,
        )
        return export_path
    if sibling_path.exists():
        return sibling_path
    raise RuntimeError(
        f"Cannot export '{path.name}': 'nsys' CLI not found on PATH and no "
        f"exported '{sibling_path.name}' exists."
    )


def _list_tables(conn: sqlite3.Connection) -> set[str]:
    """Returns the names of all tables in the database."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Returns the column names of a table."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def _step_pattern_of_texts(
    texts: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Returns, per distinct NVTX text, whether it names a step and its number.

    The pattern is matched with Polars, so the cost does not grow with a
    Python call per text.

    Args:
        texts: The distinct texts.

    Returns:
        A boolean array (the text names a step) and an int64 array of its
        number (-1 where there is none). A number too large for the Int32
        step columns does not name a step.
    """
    digits = pl.Series(texts, dtype=pl.String).str.extract(_STEP_PATTERN, 1)
    is_step = digits.is_not_null().to_numpy()
    number = digits.cast(pl.Int64, strict=False).fill_null(-1).to_numpy().copy()
    # Digits the cast rejects (non-ASCII ones) are read by Python.
    for code in np.flatnonzero(is_step & (number < 0)).tolist():
        text = digits[code]
        number[code] = int(text) if len(text) < 19 else _MAX_STEP + 1
    is_step = is_step & (number <= _MAX_STEP)
    return is_step, np.where(is_step, number, -1)


def _ranges_by_thread(
    starts: np.ndarray, ends: np.ndarray, threads: np.ndarray
) -> dict[int, intervals.ThreadRanges]:
    """Builds the nested ranges of every thread; a range's id is its index."""
    if len(starts) == 0:
        return {}
    by_thread = np.argsort(threads, kind="stable")
    thread_ids, first = np.unique(threads[by_thread], return_index=True)
    return {
        int(thread_id): intervals.build_thread_ranges_arrays(
            starts[members], ends[members], members
        )
        for thread_id, members in zip(
            thread_ids.tolist(), np.split(by_thread, first[1:]), strict=True
        )
    }


def _label_events(
    columns: dict[str, Any], order: np.ndarray
) -> tuple[np.ndarray, pl.Series | None, np.ndarray | None, pl.DataFrame]:
    """Finds the step and NVTX scope of every GPU activity of one report.

    Named NVTX ranges matching a step pattern (``ProfilerStep#N``, ``step``,
    ``iter``, ...) are steps, and all other named ranges are scopes. Without
    any step marker, ExecutionContext/enqueue ranges (TensorRT) are the
    steps, numbered in order. Each activity gets the innermost range on its
    launching thread at launch time (see intervals.assign_ranges).

    Args:
        columns: The report as read by ``native.read_nsys``.
        order: The order of the activities, as indices into the columns.

    Returns:
        The step of each activity (-1 if none), its scope as a String series
        and its scope path (both None when the report has no NVTX ranges at
        all), and the step ranges of the report sorted by start. With no
        activities or no NVTX ranges there are no step ranges.
    """
    empty_steps = pl.DataFrame(schema=_STEP_RANGES_SCHEMA)
    count = len(order)
    if count == 0 or len(columns["nvtx_start"]) == 0:
        return np.full(count, -1, dtype=np.int32), None, None, empty_steps

    texts: list[str] = columns["nvtx_texts"]
    code = columns["nvtx_text"]
    named = np.array([bool(text) for text in texts], dtype=bool)[code]
    code = code[named]
    start = columns["nvtx_start"][named]
    end = columns["nvtx_end"][named]
    thread = columns["nvtx_thread"][named]

    text_is_step, text_number = _step_pattern_of_texts(texts)
    is_step = text_is_step[code]
    number = text_number[code]
    # Without explicit step markers, repeated ExecutionContext/enqueue ranges
    # (TensorRT) delimit the steps.
    if not is_step.any():
        text_is_step = np.array(
            [
                (
                    "executioncontext" in text.lower()
                    or "enqueue" in text.lower()
                )
                for text in texts
            ],
            dtype=bool,
        )
        is_step = text_is_step[code]

    step_start, step_end, step_thread = (
        start[is_step],
        end[is_step],
        thread[is_step],
    )
    step_count = len(step_start)
    # A step without a number in its text takes its place among the steps.
    step_ids = np.where(
        number[is_step] >= 0, number[is_step], np.arange(step_count)
    )
    scope_start, scope_end, scope_thread = (
        start[~is_step],
        end[~is_step],
        thread[~is_step],
    )
    scope_code = code[~is_step]

    launch_ns = columns["gpu_launch_ns"][order]
    launch_thread_ids = columns["gpu_launch_thread"][order]
    gpu_start_ns = columns["gpu_start"][order]
    # Launch time, or the GPU start time where the launch is unknown.
    issue_ns = intervals.launch_or_start(launch_ns, gpu_start_ns)

    step_ranges = _ranges_by_thread(step_start, step_end, step_thread)
    scope_ranges = _ranges_by_thread(scope_start, scope_end, scope_thread)
    step_range_ids = intervals.assign_ranges(
        step_ranges,
        step_start,
        issue_ns,
        launch_thread_ids,
        gpu_start_ns,
    )
    scope_range_ids = intervals.assign_ranges(
        scope_ranges,
        scope_start,
        issue_ns,
        launch_thread_ids,
        gpu_start_ns,
    )

    # Range id -1 (no enclosing range) indexes the trailing -1 / "".
    event_steps = np.append(step_ids, -1).astype(np.int32)[step_range_ids]
    scope_texts = pl.Series([*texts, ""], dtype=pl.String)
    event_scopes = scope_texts.gather(
        np.append(scope_code, len(texts))[scope_range_ids]
    )
    event_scope_paths = intervals.range_paths(
        scope_ranges,
        scope_range_ids,
        intervals.CodedNames(texts, scope_code),
    )
    steps = (
        pl.DataFrame(
            {
                "step": step_ids.astype(np.int32),
                "start_ns": step_start,
                "end_ns": step_end,
            },
            schema=empty_steps.schema,
        )
        # One row per range; ids may repeat across devices/loops.
        .unique(subset=["step", "start_ns", "end_ns"], maintain_order=True)
        .sort("start_ns", maintain_order=True)
    )
    return event_steps, event_scopes, event_scope_paths, steps


def _text_gpu_metrics(
    conn: sqlite3.Connection, tables: set[str]
) -> pl.DataFrame:
    """Returns the GPU metric samples an export keeps as dict-strings.

    Reads the legacy ``GPU_METRICS`` table of dict-strings, or
    ``GENERIC_EVENTS``/``GENERIC_EVENT`` dict-strings. The modern table form
    is read by the SQLite parser.
    Dict-strings that do not parse and values that are not finite numbers
    are skipped; a legacy sample without a timestamp gets its row index.

    Args:
        conn: The open export.
        tables: The names of the export's tables.

    Returns:
        A frame with table_schemas.GPU_METRICS and ``rank`` 0.
    """
    samples: list[dict[str, object]] = []

    def add_metric_dict(raw: object, timestamp_ns: int) -> None:
        """Adds one sample per entry of a dict-string, if it parses."""
        try:
            parsed = ast.literal_eval(str(raw))
        except (
            ValueError,
            TypeError,
            SyntaxError,
            MemoryError,
            RecursionError,
        ):
            return
        if isinstance(parsed, dict):
            for metric_name, raw_value in parsed.items():
                try:
                    value = float(raw_value)
                except (ValueError, TypeError, OverflowError):
                    continue
                if not math.isfinite(value):
                    continue
                samples.append(
                    {
                        "metric_name": str(metric_name),
                        "timestamp_ns": timestamp_ns,
                        "value": value,
                        "rank": 0,
                    }
                )

    if "GPU_METRICS" in tables:
        metric_columns = _table_columns(conn, "GPU_METRICS")
        if "value" in metric_columns or "data" in metric_columns:
            value_column = "value" if "value" in metric_columns else "data"
            timestamp_expr = (
                "rawTimestamp" if "rawTimestamp" in metric_columns else "0"
            )
            rows = conn.execute(
                f"SELECT {value_column}, {timestamp_expr} FROM GPU_METRICS"
            ).fetchall()
            for row_index, (raw_value, timestamp) in enumerate(rows):
                add_metric_dict(raw_value, int(timestamp or row_index))
    elif "GENERIC_EVENTS" in tables or "GENERIC_EVENT" in tables:
        generic_table = (
            "GENERIC_EVENTS" if "GENERIC_EVENTS" in tables else "GENERIC_EVENT"
        )
        generic_columns = _table_columns(conn, generic_table)
        if "data" in generic_columns or "value" in generic_columns:
            value_column = "data" if "data" in generic_columns else "value"
            rows = conn.execute(
                f"SELECT {value_column} FROM {generic_table}"
            ).fetchall()
            for row_index, (raw_value,) in enumerate(rows):
                add_metric_dict(raw_value, row_index)
    if samples:
        return pl.DataFrame(samples, schema=table_schemas.GPU_METRICS)
    return pl.DataFrame(schema=table_schemas.GPU_METRICS)


def _summary_frame(summary: dict[str, Any], schema: pl.Schema) -> pl.DataFrame:
    """Builds a total-duration and call-count table per API name."""
    return pl.DataFrame(
        {
            "name": pl.Series(summary["names"], dtype=pl.String),
            "duration_ns": summary["duration_ns"],
            "calls": summary["calls"],
        },
        schema=schema,
    )


def _gpu_events_frame(
    columns: dict[str, Any], order: np.ndarray
) -> pl.DataFrame:
    """Builds the GPU activities, in the given order, with demangled names."""
    codes = columns["gpu_name"][order]
    # Demangling and classifying are per name, so they run on the distinct
    # names and are spread over the activities afterwards.
    used_codes, name_rows = np.unique(codes, return_inverse=True)
    names: list[str] = columns["names"]
    distinct = alignment.enrich_ops_df(
        pl.DataFrame(
            {
                "name": pl.Series(
                    [names[code] for code in used_codes.tolist()],
                    dtype=pl.String,
                )
            }
        ),
        "name",
    )
    return pl.DataFrame(
        {
            "name": distinct["name"].gather(name_rows),
            "category": pl.Series(
                columns["gpu_category"][order]
            ).replace_strict(
                table_schemas.GPU_CATEGORIES, return_dtype=pl.String
            ),
            "start_ns": columns["gpu_start"][order],
            "end_ns": columns["gpu_end"][order],
            "bytes": columns["gpu_bytes"][order],
            "stream": columns["gpu_stream"][order],
            "device": columns["gpu_device"][order],
        }
    ).with_columns(
        distinct["demangled_name"].gather(name_rows),
        distinct["canonical_name"].gather(name_rows),
        distinct["op_family"].gather(name_rows),
    )


class _Rank(NamedTuple):
    """One rank of a report.

    Attributes:
        process: Its process id, or None if the whole report is one rank.
        devices: The CUDA devices whose activities are this process's when
            they name no process.
        gpus: The ids of its GPUs, or none if the export does not say.
    """

    process: int | None
    devices: list[int]
    gpus: list[int]


def _table_gpu_metrics(
    columns: dict[str, Any], ranks: list[_Rank]
) -> pl.DataFrame:
    """Builds the GPU metric samples extracted by the SQLite parser.

    A sample belongs to the rank that drives its GPU, and the samples of a
    GPU that no rank drives are left out. If the export does not say which
    GPU a sample or a rank has, the sample goes to the report's first rank.
    """
    names: list[str] = columns["metric_names"]
    is_known = any(rank.gpus for rank in ranks)
    # Indexed by GPU id, which is one byte; -1 (unknown) is the last entry.
    rank_of_gpu = np.full(257, -1 if is_known else 0, dtype=np.int32)
    rank_of_gpu[-1] = 0
    for index, rank in enumerate(ranks):
        rank_of_gpu[rank.gpus] = index
    samples = pl.DataFrame(
        {
            "metric_name": pl.Series(names, dtype=pl.String).gather(
                columns["metric_name"]
            ),
            "timestamp_ns": columns["metric_timestamp"],
            "value": columns["metric_value"],
            "rank": rank_of_gpu[columns["metric_gpu"]],
        },
        schema=table_schemas.GPU_METRICS,
    )
    return samples.filter(pl.col("rank") >= 0)


# Per-activity and per-call columns, by the thread column that owns them.
_GPU_COLUMNS = (
    "gpu_name",
    "gpu_category",
    "gpu_start",
    "gpu_end",
    "gpu_bytes",
    "gpu_stream",
    "gpu_device",
    "gpu_launch_ns",
    "gpu_launch_thread",
    "gpu_process",
)
_NVTX_COLUMNS = ("nvtx_text", "nvtx_start", "nvtx_end", "nvtx_thread")
_CALL_COLUMNS = ("name", "start", "end", "thread", "correlation")


def _process_of(threads: np.ndarray) -> np.ndarray:
    """Returns the process id in each nsys ``globalTid`` (-1 stays -1)."""
    return np.where(threads < 0, -1, (threads >> 24) & 0xFFFFFF)


def _gpu_processes(columns: dict[str, Any]) -> np.ndarray:
    """Returns each GPU activity's process id, else its launch thread's."""
    owner = columns["gpu_process"]
    launched = _process_of(columns["gpu_launch_thread"])
    return np.where(owner >= 0, owner, launched)


def _ranks(columns: dict[str, Any]) -> list[_Rank]:
    """Returns the ranks of a report, of which there is at least one.

    ``nsys profile -- torchrun`` puts every rank in one report, which holds no
    rank numbers. Processes that each drive their own GPUs are taken to be
    ranks, numbered by their lowest CUDA device, then by that GPU's place in
    the machine and then by their process id. A single process, or processes
    sharing a GPU, are one rank.
    """
    process = _gpu_processes(columns)
    devices = {
        int(pid): sorted(set(columns["gpu_device"][process == pid].tolist()))
        for pid in np.unique(process[process >= 0])
    }
    known: dict[tuple[int, int], tuple[int, int]] = columns["device_gpus"]
    pairs = [(pid, device) for pid in devices for device in devices[pid]]
    is_known = all(pair in known for pair in pairs)
    # Without the GPUs, equal device numbers are taken to be the same GPU.
    used = [known[pair][0] if is_known else pair[1] for pair in pairs]
    if len(devices) < 2 or len(used) != len(set(used)):
        return [_Rank(None, [], sorted(set(used)) if is_known else [])]

    def place(pid: int) -> tuple[int, int, int]:
        """Returns the sort key of a process."""
        first = devices[pid][0]
        return first, known[pid, first][1] if is_known else first, pid

    ranks: list[_Rank] = []
    claimed: set[int] = set()
    for pid in sorted(devices, key=place):
        own = devices[pid]
        gpus = [known[pid, device][0] for device in own] if is_known else []
        ranks.append(_Rank(pid, [d for d in own if d not in claimed], gpus))
        claimed.update(own)
    return ranks


def _first_ranks(places: list[int], sizes: list[int]) -> list[int]:
    """Returns the rank that each report's own numbering starts from.

    A report's ranks follow those of the reports before it. A place without a
    report counts as many ranks as the largest one, so reports of one rank
    each keep their place as their rank.

    Args:
        places: Each report's number among the reports, from its file name or
            its position; equal numbers get the same ranks.
        sizes: The number of ranks in each report.

    Returns:
        The first rank of each report.
    """
    largest = max(sizes, default=1)
    size_at: dict[int, int] = {}
    for place, size in zip(places, sizes, strict=True):
        size_at[place] = max(size, size_at.get(place, 1))
    return [
        place * largest
        - sum(largest - size for at, size in size_at.items() if at < place)
        for place in places
    ]


def _of_rank(columns: dict[str, Any], rank: _Rank) -> dict[str, Any]:
    """Returns the columns of one rank's activities, ranges and calls."""
    process, devices, _ = rank
    if process is None:
        return columns
    owner = _gpu_processes(columns)
    # An activity that names no process belongs to its device's.
    gpu = (owner == process) | (
        (owner < 0) & np.isin(columns["gpu_device"], devices)
    )
    nvtx = _process_of(columns["nvtx_thread"]) == process
    calls = columns["runtime_calls"]
    called = _process_of(calls["thread"]) == process
    return {
        **columns,
        **{key: columns[key][gpu] for key in _GPU_COLUMNS},
        **{key: columns[key][nvtx] for key in _NVTX_COLUMNS},
        "runtime_calls": {
            "names": calls["names"],
            **{key: calls[key][called] for key in _CALL_COLUMNS},
        },
    }


def _ingest_report(
    db_path: pathlib.Path,
) -> tuple[dict[str, pl.DataFrame], int]:
    """Reads the tables of one SQLite export, with its ranks counted from 0.

    A RuntimeWarning is issued when a report with GPU activities has no NVTX
    step markers; its whole trace then becomes step 0.

    Args:
        db_path: The SQLite export, opened read-only.

    Returns:
        The ``kernels``, ``steps``, ``runtime``, ``osrt``, ``gpu_metrics``,
        ``network_ops`` and ``runtime_calls`` frames, by table name, and the
        number of ranks in the report (see ``_ranks``).
    """
    columns = _parser.read_nsys(str(db_path))
    ranks = _ranks(columns)
    with contextlib.closing(_parser.open_read_only(str(db_path))) as conn:
        tables = _list_tables(conn)
        runtime = _summary_frame(columns["runtime"], table_schemas.RUNTIME)
        osrt = _summary_frame(columns["osrt"], table_schemas.OSRT)
        gpu_metrics = (
            _table_gpu_metrics(columns, ranks)
            if columns["has_metrics"]
            else _text_gpu_metrics(conn, tables)
        )

    parts = [
        _ingest_process(
            db_path, tables, _of_rank(columns, rank), index, rank.process
        )
        for index, rank in enumerate(ranks)
    ]
    per_process = {
        key: parts[0][key]
        if len(parts) == 1
        else pl.concat([part[key] for part in parts], how="vertical_relaxed")
        for key in parts[0]
    }
    frames = {
        **per_process,
        "runtime": runtime,
        "osrt": osrt,
        "gpu_metrics": gpu_metrics,
    }
    return frames, len(parts)


def _ingest_process(
    db_path: pathlib.Path,
    tables: set[str],
    columns: dict[str, Any],
    rank: int,
    process: int | None,
) -> dict[str, pl.DataFrame]:
    """Builds the tables that belong to one rank of a report.

    Args:
        db_path: The SQLite export.
        tables: The names of the export's tables.
        columns: The rank's columns (all of them for a one-rank report).
        rank: The rank written to every row.
        process: The rank's process id, or None for a one-rank report.

    Returns:
        The ``kernels``, ``steps``, ``network_ops`` and ``runtime_calls``
        frames.
    """
    # Activities in start order (ties keep their table order).
    order = np.argsort(columns["gpu_start"], kind="stable")
    event_steps, event_scopes, event_scope_paths, steps = _label_events(
        columns, order
    )
    if len(order):
        events = _gpu_events_frame(columns, order).with_columns(
            pl.Series("step", event_steps, dtype=pl.Int32),
            (pl.col("end_ns") - pl.col("start_ns")).alias("duration_ns"),
            pl.lit(rank).alias("rank"),
        )
        if event_scopes is None:
            events = events.with_columns(pl.lit("").alias("scope"))
        else:
            events = events.with_columns(
                event_scopes.alias("scope"),
                pl.Series("scope_path", event_scope_paths, dtype=pl.String),
            )
        kernels = table_schemas.conform(events, table_schemas.KERNELS)
    else:
        kernels = pl.DataFrame(schema=table_schemas.KERNELS)

    has_steps = steps.height > 0
    if not has_steps and kernels.height:
        warnings.warn(
            f"{db_path.name}: no NVTX step markers (e.g. 'ProfilerStep#N'); "
            "the whole trace is treated as one step, "
            "so --warmup-steps/--max-steps have no effect.",
            RuntimeWarning,
            stacklevel=2,
        )
        steps = pl.DataFrame(
            {
                "step": [0],
                "start_ns": [int(kernels["start_ns"].to_numpy().min())],
                "end_ns": [int(kernels["end_ns"].to_numpy().max())],
            },
            schema=_STEP_RANGES_SCHEMA,
        )
        kernels = kernels.with_columns(pl.lit(0, dtype=pl.Int32).alias("step"))
    # None puts every call of an unmarked trace in step 0.
    call_steps = steps if has_steps or kernels.is_empty() else None
    steps = table_schemas.conform(
        steps.with_columns(
            (pl.col("end_ns") - pl.col("start_ns")).alias("duration_ns"),
            pl.lit(rank).alias("rank"),
        ),
        table_schemas.STEPS,
    )
    with contextlib.closing(_parser.open_read_only(str(db_path))) as host_conn:
        host_ops = network_ops.host_network_ops(
            host_conn, tables, rank, call_steps, process
        )
    calls = columns["runtime_calls"]
    return {
        "runtime_calls": runtime_calls.runtime_calls_frame(
            calls["names"],
            calls["name"],
            calls["start"],
            calls["end"],
            calls["thread"],
            calls["correlation"],
            rank,
            call_steps,
        ),
        "kernels": kernels,
        "steps": steps,
        "network_ops": pl.concat(
            [
                network.ops_from_kernels(
                    kernels, launch_ns=columns["gpu_launch_ns"][order]
                ),
                host_ops,
            ]
        ),
    }


@plugins.register_adapter("nsys", version="2.11")
class NsysAdapter:
    """Reads Nsight Systems reports and SQLite exports, one per rank.

    Attributes:
        format_name: The registered format name, ``"nsys"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "nsys"
    version = "2.11"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file is an Nsight Systems report or export.

        Args:
            path: The candidate file.

        Returns:
            True for a ``.nsys-rep`` report, or a ``.sqlite`` database with
            at least one table typical of an Nsight Systems export.
        """
        suffix = path.suffix.lower()
        if suffix == ".nsys-rep":
            return True
        if suffix == ".sqlite":
            try:
                with contextlib.closing(
                    _parser.open_read_only(str(path))
                ) as conn:
                    tables = _list_tables(conn)
                return bool(tables & _NSYS_MARKER_TABLES)
            except (sqlite3.Error, RuntimeError):
                return False
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Ingests every report of the artifact (one or more ranks each).

        Rows carry ``rank`` and ``device``. A report's ranks follow those of
        the reports before it. Kernels and steps are sorted by
        rank and start time; runtime and OS runtime summaries are summed by
        name over all reports.

        Args:
            artifact: The artifact whose reports or exports are read.
            out_dir: The directory exports and Parquet tables are written to.

        Returns:
            The paths of the ``kernels``, ``steps``, ``runtime``, ``osrt``,
            ``gpu_metrics`` and ``network_ops`` Parquet tables, by table name.

        Raises:
            RuntimeError: A report has neither ``nsys`` nor an SQLite export.
        """
        positions = common.fallback_positions(artifact.paths)
        paths = sorted(artifact.paths)
        reports = [
            _ingest_report(_resolve_sqlite(path, out_dir)) for path in paths
        ]
        first_ranks = _first_ranks(
            [common.infer_rank(path, positions[path]) for path in paths],
            [size for _, size in reports],
        )
        per_report = [
            {
                key: frame.with_columns(pl.col("rank") + first_rank)
                if "rank" in frame.columns
                else frame
                for key, frame in frames.items()
            }
            for (frames, _), first_rank in zip(
                reports, first_ranks, strict=True
            )
        ]

        def concat_reports(key: str, schema: pl.Schema) -> pl.DataFrame:
            """Concatenates one table over all reports (empty ones skipped)."""
            frames = [
                report[key] for report in per_report if report[key].height
            ]
            return pl.concat(frames) if frames else pl.DataFrame(schema=schema)

        def merge_summaries(key: str, schema: pl.Schema) -> pl.DataFrame:
            """Sums one runtime summary table by name over all reports."""
            summaries = concat_reports(key, schema)
            if summaries.is_empty():
                return summaries
            return (
                summaries.group_by("name")
                .agg(pl.col("duration_ns").sum(), pl.col("calls").sum())
                .cast(schema)
            )

        merged_tables = {
            "kernels": concat_reports("kernels", table_schemas.KERNELS).sort(
                ["rank", "start_ns"]
            ),
            "network_ops": concat_reports(
                "network_ops", table_schemas.NETWORK_OPS
            ).sort(["rank", "start_ns"]),
            "steps": concat_reports("steps", table_schemas.STEPS).sort(
                ["rank", "start_ns"]
            ),
            "runtime": merge_summaries("runtime", table_schemas.RUNTIME),
            "osrt": merge_summaries("osrt", table_schemas.OSRT),
            "gpu_metrics": concat_reports(
                "gpu_metrics", table_schemas.GPU_METRICS
            ),
            "runtime_calls": concat_reports(
                "runtime_calls", table_schemas.RUNTIME_CALLS
            ).sort(["rank", "start_ns"]),
        }
        return common.write_tables(out_dir, merged_tables)
