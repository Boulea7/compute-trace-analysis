"""PyTorch Profiler / Kineto Chrome Trace (.json and .json.gz) adapter.

Every file of an artifact is one rank's trace with its own clock. GPU kernels,
memcpys and memsets are attributed to the CPU op and ``ProfilerStep#N`` range
that launched them, matched through the CUDA runtime call's correlation id.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import numpy as np
import polars as pl

from cta import models
from cta import plugins
from cta import table_schemas
from cta.adapters import common
from cta.adapters import runtime_calls
from cta.adapters.kineto import _parser
from cta.analysis import alignment
from cta.analysis import intervals
from cta.analysis import network

_XPROF_HEAD_RE = re.compile(r'\{\s*"displayTimeUnit"\s*:\s*"ns"')


@plugins.register_adapter("kineto", version="2.11")
class KinetoAdapter:
    """Reads PyTorch Profiler (Kineto) Chrome traces, one file per rank.

    Attributes:
        format_name: The registered format name, ``"kineto"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "kineto"
    version = "2.11"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file looks like a Kineto Chrome trace.

        Args:
            path: The candidate file.

        Returns:
            True for a ``.json`` or ``.json.gz`` file whose head contains
            ``"traceEvents"``. JAX/XProf traces (``displayTimeUnit`` "ns")
            are rejected: they belong to the jax adapter.
        """
        lower_name = path.name.lower()
        if not (
            lower_name.endswith(".json") or lower_name.endswith(".json.gz")
        ):
            return False
        head = common.peek_text(path)
        if _XPROF_HEAD_RE.match(head.lstrip()):
            return False
        return '"traceEvents"' in head

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Ingests every shard of the artifact (one trace per rank).

        Each shard keeps its own clock and rank. CUDA runtime totals are
        summed over all shards.

        Args:
            artifact: The artifact whose trace files are read.
            out_dir: The directory the Parquet tables are written to.

        Returns:
            The paths of the ``kernels``, ``steps``, ``runtime`` and
            ``network_ops`` Parquet tables, by table name.
        """
        kernel_frames: list[pl.DataFrame] = []
        step_frames: list[pl.DataFrame] = []
        op_frames: list[pl.DataFrame] = []
        call_frames: list[pl.DataFrame] = []
        # Runtime API name -> [total duration in ns, number of calls].
        runtime_totals: dict[str, list[int]] = {}

        positions = common.fallback_positions(artifact.paths)
        for path in sorted(artifact.paths):
            columns = _parser.read_kineto(str(path))
            rank = _shard_rank(columns, path, positions[path])
            shard_kernels, shard_steps, shard_ops, shard_calls = _ingest_shard(
                columns, rank, runtime_totals
            )
            call_frames.append(shard_calls)
            if shard_kernels.height:
                kernel_frames.append(shard_kernels)
            if shard_steps.height:
                step_frames.append(shard_steps)
            op_frames.append(shard_ops)

        kernels = _concat_sorted(kernel_frames, table_schemas.KERNELS)
        steps = _concat_sorted(step_frames, table_schemas.STEPS)
        network_ops = _concat_sorted(op_frames, table_schemas.NETWORK_OPS)
        calls = _concat_sorted(call_frames, table_schemas.RUNTIME_CALLS)
        runtime_rows = [
            {"name": name, "duration_ns": duration_ns, "calls": calls}
            for name, (duration_ns, calls) in runtime_totals.items()
        ]
        runtime = pl.DataFrame(runtime_rows, schema=table_schemas.RUNTIME)

        return common.write_tables(
            out_dir,
            {
                "kernels": kernels,
                "steps": steps,
                "runtime": runtime,
                "network_ops": network_ops,
                "runtime_calls": calls,
            },
        )


def _concat_sorted(
    frames: list[pl.DataFrame], schema: pl.Schema
) -> pl.DataFrame:
    """Concatenates non-empty shard frames, sorting only if out of order."""
    non_empty = [frame for frame in frames if frame.height]
    if not non_empty:
        return pl.DataFrame(schema=schema)
    if len(non_empty) == 1:
        only = non_empty[0]
        if only["start_ns"].is_sorted():
            return only
        return only.sort("rank", "start_ns")
    return pl.concat(non_empty).sort("rank", "start_ns")


def _shard_rank(columns: dict[str, Any], path: pathlib.Path, index: int) -> int:
    """Returns the rank of a shard.

    The rank is the trace's own ``distributedInfo.rank``, else a rank in the
    file name, else the shard's position from ``common.fallback_positions``.
    """
    if columns["rank"] is not None:
        return int(columns["rank"])
    return common.infer_rank(path, index)


def _steps_frame(
    step_ids: Any, start_ns: Any, end_ns: Any, rank: int
) -> pl.DataFrame:
    """Builds the steps table of one rank."""
    frame = pl.DataFrame(
        {"step": step_ids, "start_ns": start_ns, "end_ns": end_ns}
    ).with_columns(
        (pl.col("end_ns") - pl.col("start_ns")).alias("duration_ns"),
        pl.lit(rank).alias("rank"),
    )
    return table_schemas.conform(frame, table_schemas.STEPS)


def _marked_steps(columns: dict[str, Any], rank: int) -> pl.DataFrame:
    """Returns a shard's ``ProfilerStep#N`` ranges in start order."""
    if not len(columns["step_id"]):
        return pl.DataFrame(schema=table_schemas.STEPS)
    order = np.argsort(columns["step_start"], kind="stable")
    return _steps_frame(
        columns["step_id"][order].astype(np.int32),
        columns["step_start"][order],
        columns["step_end"][order],
        rank,
    )


def _ingest_shard(
    columns: dict[str, Any], rank: int, runtime_totals: dict[str, list[int]]
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Builds the kernels, steps, network-ops and runtime-call tables of a rank.

    All timestamps of a shard share one clock. CUDA runtime call durations
    and counts are added to ``runtime_totals`` as a side effect.

    Args:
        columns: The shard as read by ``native.read_kineto``.
        rank: The rank written to every row.
        runtime_totals: Runtime API name -> [total duration in ns, calls];
            updated in place.

    Returns:
        The kernels and steps tables, conformed to the nsys schemas, the
        network-ops table and the runtime-call table.
    """
    names: list[str] = columns["names"]
    for code, duration_ns, calls in zip(
        columns["runtime_name"].tolist(),
        columns["runtime_duration"].tolist(),
        columns["runtime_calls"].tolist(),
        strict=True,
    ):
        totals = runtime_totals.setdefault(names[code], [0, 0])
        totals[0] += duration_ns
        totals[1] += calls

    if not len(columns["gpu_name"]):
        # A CPU-only trace still has its ProfilerStep markers.
        return (
            pl.DataFrame(schema=table_schemas.KERNELS),
            _marked_steps(columns, rank),
            pl.DataFrame(schema=table_schemas.NETWORK_OPS),
            pl.DataFrame(schema=table_schemas.RUNTIME_CALLS),
        )

    # Sort by GPU start time; the launch arrays are permuted alongside so
    # they stay aligned with the sorted rows.
    order = np.argsort(columns["gpu_start"], kind="stable")
    codes = columns["gpu_name"][order]
    gpu_start_ns = columns["gpu_start"][order]
    gpu_end_ns = columns["gpu_end"][order]
    launch_ns = columns["gpu_launch_ns"][order]
    launch_thread = columns["gpu_launch_thread"][order]
    row_count = len(codes)

    # Demangling and classifying are per name, so they run on the distinct
    # kernel names and are spread over the rows afterwards.
    used_codes, name_rows = np.unique(codes, return_inverse=True)
    distinct = pl.DataFrame(
        {"name": pl.Series([names[code] for code in used_codes.tolist()])}
    )
    distinct = alignment.enrich_ops_df(distinct, "name")
    kernels = pl.DataFrame(
        {
            "name": distinct["name"].gather(name_rows),
            "scope": pl.repeat("", row_count, dtype=pl.String, eager=True),
            "category": pl.Series(
                columns["gpu_category"][order]
            ).replace_strict(
                table_schemas.GPU_CATEGORIES, return_dtype=pl.String
            ),
            "start_ns": gpu_start_ns,
            "end_ns": gpu_end_ns,
            "duration_ns": gpu_end_ns - gpu_start_ns,
            "bytes": columns["gpu_bytes"][order],
            "stream": columns["gpu_stream"][order],
            "device": columns["gpu_device"][order],
            "rank": np.full(row_count, rank, dtype=np.int64),
        }
    ).with_columns(
        distinct["demangled_name"].gather(name_rows),
        distinct["canonical_name"].gather(name_rows),
        distinct["op_family"].gather(name_rows),
    )

    # Scope = the innermost CPU op that encloses the launch *on the launching
    # thread* (a finished sibling that started later does not hide the
    # enclosing op). Kernels without a known launch get no scope.
    op_count = len(columns["op_name"])
    if op_count:
        op_thread = columns["op_thread"]
        by_thread = np.argsort(op_thread, kind="stable")
        thread_ids, first = np.unique(op_thread[by_thread], return_index=True)
        ranges_by_thread = {}
        for thread_id, members in zip(
            thread_ids.tolist(), np.split(by_thread, first[1:]), strict=True
        ):
            ranges_by_thread[thread_id] = intervals.build_thread_ranges_arrays(
                columns["op_start"][members],
                columns["op_end"][members],
                members,
            )
        op_ids = intervals.assign_ranges(
            ranges_by_thread,
            columns["op_start"],
            launch_ns,
            launch_thread,
            gpu_start_ns,
        )
        # Range id -1 (no enclosing op) indexes the trailing "".
        names_with_blank = np.array([*names, ""], dtype=object)
        op_codes = np.append(columns["op_name"], -1)
        has_launch = launch_thread >= 0
        scopes = np.where(has_launch, names_with_blank[op_codes[op_ids]], "")
        scope_paths = np.where(
            has_launch,
            intervals.range_paths(
                ranges_by_thread,
                op_ids,
                intervals.CodedNames(names, columns["op_name"]),
            ),
            "",
        )
        kernels = kernels.with_columns(
            pl.Series("scope", scopes, dtype=pl.String),
            pl.Series("scope_path", scope_paths, dtype=pl.String),
        )

    # Launches are asynchronous: a kernel belongs to the step whose CPU range
    # issued it, not the one it runs in.
    issue_ns = intervals.launch_or_start(launch_ns, gpu_start_ns)
    if len(columns["step_id"]):
        steps = _marked_steps(columns, rank)
        step_ids = steps["step"].to_numpy()
        step_start_ns = steps["start_ns"].to_numpy()
        step_end_ns = steps["end_ns"].to_numpy()
        # Latest step starting at or before each issue time (-1 if none).
        step_pos = np.searchsorted(step_start_ns, issue_ns, side="right") - 1
        safe_pos = np.maximum(0, step_pos)
        is_in_step = (step_pos >= 0) & (issue_ns <= step_end_ns[safe_pos])
        kernel_steps = np.where(is_in_step, step_ids[safe_pos], -1).astype(
            np.int32
        )
    else:
        # No ProfilerStep markers: the whole trace is step 0.
        kernel_steps = np.zeros(row_count, dtype=np.int32)
        trace_start_ns = int(gpu_start_ns.min())
        trace_end_ns = int(gpu_end_ns.max())
        steps = _steps_frame([0], [trace_start_ns], [trace_end_ns], rank)
    kernels = table_schemas.conform(
        kernels.with_columns(pl.Series("step", kernel_steps, dtype=pl.Int32)),
        table_schemas.KERNELS,
    )
    calls = runtime_calls.runtime_calls_frame(
        names,
        columns["rcall_name"],
        columns["rcall_start"],
        columns["rcall_end"],
        columns["rcall_thread"],
        columns["rcall_correlation"],
        rank,
        steps,
    )
    return kernels, steps, _network_ops(columns, kernels, order), calls


def _network_ops(
    columns: dict[str, Any], kernels: pl.DataFrame, order: np.ndarray
) -> pl.DataFrame:
    """Builds the network-ops table of one rank from its kernels.

    Args:
        columns: The shard as read by ``native.read_kineto``.
        kernels: The shard's kernels table, sorted by start time.
        order: The permutation that sorted the shard's GPU rows.

    Returns:
        The NCCL calls with the collective metadata PyTorch attached.
    """
    names = np.array(columns["names"], dtype=object)
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    rows = position[columns["comm_row"]]
    launch_ns = columns["gpu_launch_ns"][order]
    coalesced_rows, records = _coalesced_kernels(
        columns, kernels, rows, launch_ns, columns["gpu_launch_thread"][order]
    )

    def take(key: str) -> np.ndarray:
        return np.concatenate(
            [columns[f"comm_{key}"], columns[f"op_comm_{key}"][records]]
        )

    collective = pl.DataFrame(
        {
            "row": np.concatenate([rows, coalesced_rows]),
            "collective": pl.Series(names[take("op")], dtype=pl.String),
            "dtype": pl.Series(names[take("dtype")], dtype=pl.String),
            "group": pl.Series(names[take("group")], dtype=pl.String),
            "in_elems": take("in"),
            "out_elems": take("out"),
            "group_size": take("size"),
        }
    )
    return network.ops_from_kernels(kernels, collective, launch_ns)


def _coalesced_kernels(
    columns: dict[str, Any],
    kernels: pl.DataFrame,
    covered: np.ndarray,
    launch_ns: np.ndarray,
    launch_thread: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs coalesced collective records with the NCCL kernel they launched.

    PyTorch's legacy NCCL group launches a coalesced call's kernel inside a
    later ``nccl:coalesced`` range, after the ``record_param_comms`` op that
    holds its arguments has ended, so the kernel carries none of them.

    Args:
        columns: The shard as read by ``native.read_kineto``.
        kernels: The shard's kernels table, sorted by start time.
        covered: Kernel rows that already have collective arguments.
        launch_ns: Launch time per kernel row, -1 where unknown.
        launch_thread: Launching thread per kernel row, -1 where unknown.

    Returns:
        Kernel rows and, for each, the index of its ``op_comm_*`` record.
    """
    names = columns["names"]
    records = np.flatnonzero(
        [names[code].endswith("_coalesced") for code in columns["op_comm_op"]]
    )
    range_codes = [
        i for i, name in enumerate(names) if name == "nccl:coalesced"
    ]
    ranges = np.flatnonzero(np.isin(columns["op_name"], range_codes))
    if not len(records) or not len(ranges):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    free = np.ones(kernels.height, dtype=bool)
    free[covered] = False
    free &= (kernels["category"] == "comm").to_numpy() & (launch_thread >= 0)
    kernel_rows: list[int] = []
    record_ids: list[int] = []
    record_ops = columns["op_comm_row"][records]
    op_start, op_end = columns["op_start"], columns["op_end"]
    op_thread = columns["op_thread"]
    for thread in np.unique(op_thread[ranges]).tolist():
        spans = ranges[op_thread[ranges] == thread]
        spans = spans[np.argsort(op_start[spans], kind="stable")]
        mine = np.flatnonzero(op_thread[record_ops] == thread)
        mine = mine[np.argsort(op_start[record_ops[mine]], kind="stable")]
        starts = op_start[record_ops[mine]]
        candidates = np.flatnonzero(free & (launch_thread == thread))
        candidates = candidates[
            np.argsort(launch_ns[candidates], kind="stable")
        ]
        previous_end = np.iinfo(np.int64).min
        for span in spans.tolist():
            begin, end = op_start[span], op_end[span]
            latest = np.searchsorted(starts, begin, side="right") - 1
            first = np.searchsorted(launch_ns[candidates], begin, side="left")
            if (
                latest >= 0
                and starts[latest] >= previous_end
                and first < len(candidates)
                and launch_ns[candidates[first]] <= end
            ):
                kernel_rows.append(int(candidates[first]))
                record_ids.append(int(records[mine[latest]]))
            previous_end = end
    return np.asarray(kernel_rows, np.int64), np.asarray(record_ids, np.int64)
