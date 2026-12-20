"""PyTorch Kineto Chrome trace parser."""

from __future__ import annotations

from concurrent import futures
import os
import time
from typing import Any

import numpy as np
import orjson

from cta.adapters import _json_events
from cta.adapters import _json_split
from cta.adapters import _stream


def _parse_rank(info_bytes: bytes) -> int | None:
    """Extracts integer ``distributedInfo.rank`` if present."""
    if not info_bytes:
        return None
    try:
        obj = orjson.loads(info_bytes)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    rank = obj.get("rank")
    if isinstance(rank, int) and not isinstance(rank, bool):
        return rank
    return None


def _cat(parts: list[np.ndarray], dtype: Any) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=dtype)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _merge_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Merges chunk-local arrays in file order with deterministic dicts."""
    name_map: dict[str, int] = {}
    names: list[str] = []
    thread_map: dict[
        tuple[tuple[int, int | str], tuple[int, int | str]], int
    ] = {}

    g_name_p: list[np.ndarray] = []
    g_cat_p: list[np.ndarray] = []
    g_start_p: list[np.ndarray] = []
    g_end_p: list[np.ndarray] = []
    g_bytes_p: list[np.ndarray] = []
    g_stream_p: list[np.ndarray] = []
    g_device_p: list[np.ndarray] = []
    g_corr_p: list[np.ndarray] = []

    c_row_p: list[np.ndarray] = []
    c_op_p: list[np.ndarray] = []
    c_dtype_p: list[np.ndarray] = []
    c_group_p: list[np.ndarray] = []
    c_in_p: list[np.ndarray] = []
    c_out_p: list[np.ndarray] = []
    c_size_p: list[np.ndarray] = []
    c_kind_p: list[np.ndarray] = []

    o_start_p: list[np.ndarray] = []
    o_end_p: list[np.ndarray] = []
    o_name_p: list[np.ndarray] = []
    o_thread_p: list[np.ndarray] = []

    s_id_p: list[np.ndarray] = []
    s_start_p: list[np.ndarray] = []
    s_end_p: list[np.ndarray] = []

    rt_name: list[int] = []
    rt_dur: list[int] = []
    rt_calls: list[int] = []
    rt_slot: dict[int, int] = {}

    rc_name_p: list[np.ndarray] = []
    rc_start_p: list[np.ndarray] = []
    rc_end_p: list[np.ndarray] = []
    rc_thread_p: list[np.ndarray] = []
    rc_corr_p: list[np.ndarray] = []

    l_corr_p: list[np.ndarray] = []
    l_start_p: list[np.ndarray] = []
    l_thread_p: list[np.ndarray] = []
    row_base = 0
    op_base = 0

    for ch in chunks:
        local_names: list[str] = ch["names"]
        n_remap = np.empty(len(local_names), dtype=np.int32)
        for i, text in enumerate(local_names):
            code = name_map.get(text)
            if code is None:
                code = len(names)
                name_map[text] = code
                names.append(text)
            n_remap[i] = code

        local_threads = ch["threads"]
        t_remap = np.empty(len(local_threads), dtype=np.int64)
        for i, tkey in enumerate(local_threads):
            tid = thread_map.get(tkey)
            if tid is None:
                tid = len(thread_map)
                thread_map[tkey] = tid
            t_remap[i] = tid

        if len(ch["c_row"]):
            kind = ch["c_kind"]
            c_kind_p.append(kind)
            c_row_p.append(ch["c_row"] + np.where(kind == 0, row_base, op_base))
            c_op_p.append(n_remap[ch["c_op"]])
            c_dtype_p.append(n_remap[ch["c_dtype"]])
            c_group_p.append(n_remap[ch["c_group"]])
            c_in_p.append(ch["c_in"])
            c_out_p.append(ch["c_out"])
            c_size_p.append(ch["c_size"])

        n_gpu = len(ch["g_name"])
        if n_gpu:
            g_name_p.append(n_remap[ch["g_name"]])
            g_cat_p.append(ch["g_cat"])
            g_start_p.append(ch["g_start"])
            g_end_p.append(ch["g_end"])
            g_bytes_p.append(ch["g_bytes"])
            g_stream_p.append(ch["g_stream"])
            g_device_p.append(ch["g_device"])
            g_corr_p.append(ch["g_corr"])
            row_base += n_gpu

        if len(ch["o_name"]):
            o_start_p.append(ch["o_start"])
            o_end_p.append(ch["o_end"])
            o_name_p.append(n_remap[ch["o_name"]])
            o_thread_p.append(t_remap[ch["o_thread"]])
            op_base += len(ch["o_name"])

        if len(ch["s_id"]):
            s_id_p.append(ch["s_id"])
            s_start_p.append(ch["s_start"])
            s_end_p.append(ch["s_end"])

        if len(ch["r_name"]):
            for rn, rd, rc in zip(
                ch["r_name"].tolist(),
                ch["r_dur"].tolist(),
                ch["r_calls"].tolist(),
                strict=True,
            ):
                gcode = int(n_remap[rn])
                slot = rt_slot.get(gcode)
                if slot is None:
                    slot = len(rt_name)
                    rt_slot[gcode] = slot
                    rt_name.append(gcode)
                    rt_dur.append(0)
                    rt_calls.append(0)
                rt_dur[slot] += rd
                rt_calls[slot] += rc

        if len(ch["rc_name"]):
            rc_name_p.append(n_remap[ch["rc_name"]])
            rc_start_p.append(ch["rc_start"])
            rc_end_p.append(ch["rc_end"])
            rc_thread_p.append(t_remap[ch["rc_thread"]])
            rc_corr_p.append(ch["rc_corr"])

        if len(ch["l_corr"]):
            l_corr_p.append(ch["l_corr"])
            l_start_p.append(ch["l_start"])
            l_thread_p.append(t_remap[ch["l_thread"]])

    gpu_corr = _cat(g_corr_p, np.int64)
    on_op = _cat(c_kind_p, np.int8) == 1
    comm = {
        "row": _cat(c_row_p, np.int64),
        "op": _cat(c_op_p, np.int32),
        "dtype": _cat(c_dtype_p, np.int32),
        "group": _cat(c_group_p, np.int32),
        "in": _cat(c_in_p, np.int64),
        "out": _cat(c_out_p, np.int64),
        "size": _cat(c_size_p, np.int64),
    }
    gpu_launch_ns, gpu_launch_thread = _json_events.resolve_kineto_launches(
        _cat(l_corr_p, np.int64),
        _cat(l_start_p, np.int64),
        _cat(l_thread_p, np.int64),
        gpu_corr,
    )

    return {
        "names": names,
        "gpu_name": _cat(g_name_p, np.int32),
        "gpu_category": _cat(g_cat_p, np.int8),
        "gpu_start": _cat(g_start_p, np.int64),
        "gpu_end": _cat(g_end_p, np.int64),
        "gpu_bytes": _cat(g_bytes_p, np.int64),
        "gpu_stream": _cat(g_stream_p, np.int64),
        "gpu_device": _cat(g_device_p, np.int64),
        "gpu_launch_ns": gpu_launch_ns,
        "gpu_launch_thread": gpu_launch_thread,
        **{f"comm_{k}": v[~on_op] for k, v in comm.items()},
        **{f"op_comm_{k}": v[on_op] for k, v in comm.items()},
        "op_start": _cat(o_start_p, np.int64),
        "op_end": _cat(o_end_p, np.int64),
        "op_name": _cat(o_name_p, np.int32),
        "op_thread": _cat(o_thread_p, np.int64),
        "step_id": _cat(s_id_p, np.int64),
        "step_start": _cat(s_start_p, np.int64),
        "step_end": _cat(s_end_p, np.int64),
        "runtime_name": np.asarray(rt_name, dtype=np.int32),
        "runtime_duration": np.asarray(rt_dur, dtype=np.int64),
        "runtime_calls": np.asarray(rt_calls, dtype=np.int64),
        "rcall_name": _cat(rc_name_p, np.int32),
        "rcall_start": _cat(rc_start_p, np.int64),
        "rcall_end": _cat(rc_end_p, np.int64),
        "rcall_thread": _cat(rc_thread_p, np.int64),
        "rcall_correlation": _cat(rc_corr_p, np.int64),
    }


def read_kineto(
    path: str,
    threads: int = 0,
    chunk_bytes: int = 32 << 20,
    block_bytes: int = 8 << 20,
) -> dict[str, Any]:
    """Reads a Kineto trace (.json or .json.gz) into dictionary-coded columns.

    Args:
        path: Path to the trace file.
        threads: Parser worker threads (0 = all usable CPUs).
        chunk_bytes: Target byte size per event chunk (>= 64).
        block_bytes: Streaming read block size (>= 1).

    Returns:
        Dictionary of NumPy columns, ``names``, ``rank``, and ``timing``.

    Raises:
        ValueError: On malformed JSON or invalid arguments.
        RuntimeError: On missing files or truncated gzip streams.
    """
    if threads < 0:
        raise ValueError("threads must be >= 0")
    if block_bytes < 1:
        raise ValueError("block_bytes must be at least 1")
    if chunk_bytes < 64:
        raise ValueError("chunk_bytes must be at least 64")
    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads

    splitter = _json_split.JsonSplitter(
        chunk_bytes, capture_distributed_info=True
    )
    read_s = 0.0
    split_s = 0.0
    wait_s = 0.0
    pending_futs: list[futures.Future[dict[str, Any]]] = []
    parsed_chunks: list[dict[str, Any]] = []
    parse_chunk = _json_events.parse_kineto_chunk

    pool = (
        futures.ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    )
    try:
        block_iter = _stream.iter_blocks(path, min(block_bytes, 1 << 30))
        while True:
            t0 = time.perf_counter()
            try:
                block = next(block_iter)
            except StopIteration:
                read_s += time.perf_counter() - t0
                break
            t1 = time.perf_counter()
            read_s += t1 - t0
            emitted = splitter.feed(block)
            t2 = time.perf_counter()
            split_s += t2 - t1
            for chunk in emitted:
                if pool is not None:
                    t_sub = time.perf_counter()
                    pending_futs.append(pool.submit(parse_chunk, chunk))
                    wait_s += time.perf_counter() - t_sub
                else:
                    parsed_chunks.append(parse_chunk(chunk))
        splitter.finish()
        t_finish = time.perf_counter()
        if pool is not None:
            parsed_chunks = [fut.result() for fut in pending_futs]
        columns = _merge_chunks(parsed_chunks)
        finish_s = time.perf_counter() - t_finish
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    columns["rank"] = _parse_rank(splitter.info_bytes())
    columns["timing"] = {
        "read": read_s,
        "split": max(0.0, split_s),
        "submit_wait": wait_s,
        "finish": finish_s,
    }
    return columns
