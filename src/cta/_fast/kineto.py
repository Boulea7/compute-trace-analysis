"""High-performance PyTorch Kineto Chrome trace reader.

Combines a ``nogil`` Cython streaming JSON splitter (for strict punctuation
checking and chunking independent of read block size) with Rust-backed
``orjson`` parsing across worker threads and vectorized NumPy column merging.
"""

from __future__ import annotations

from concurrent import futures
import json
import math
import os
import re
import time
from typing import Any

import numpy as np
import orjson

from cta._fast import _json_split
from cta._fast import _stream

_STEP_RE = re.compile(r"profilerstep#\s*(\d+)", re.IGNORECASE)
_CPU_OP_CATS = frozenset({"cpu_op", "operator", "user_annotation"})
_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "runtime"})
_GPU_CATS = frozenset(
    {"kernel", "gpu_memcpy", "gpu_memset", "memcpy", "memset"}
)
_I64_MAX = (1 << 63) - 1
_I64_MIN = -(1 << 63)


def _loads_json(data: bytes) -> Any:
    """Parses JSON bytes using ``orjson``, falling back for >64-bit ints."""
    try:
        return orjson.loads(data)
    except orjson.JSONDecodeError as exc:
        if "Integer exceeds 64 bits" in str(exc):
            try:
                return json.loads(data)
            except ValueError as py_exc:
                raise ValueError(f"invalid JSON: {py_exc}") from py_exc
        raise ValueError(f"invalid JSON: {exc}") from exc


def _text_as_int(text: str) -> int:
    """Parses a signed decimal integer from a short string, else 0."""
    if not text or len(text) >= 40:
        return 0
    try:
        val = int(text, 10)
    except ValueError:
        return 0
    return val if _I64_MIN <= val <= _I64_MAX else 0


def _read_time(val: Any) -> float:
    """Validates a ``ts`` or ``dur`` field in microseconds."""
    if isinstance(val, bool):
        raise ValueError("ts and dur must be numbers")
    if isinstance(val, (int, float)):
        us = float(val)
    elif isinstance(val, str):
        if not val:
            raise ValueError("ts and dur must be numbers")
        try:
            us = float(val)
        except ValueError as exc:
            raise ValueError("ts and dur must be numbers") from exc
    else:
        raise ValueError("ts and dur must be numbers")
    if not (math.isfinite(us) and abs(us) < 4.0e15):
        raise ValueError("ts and dur must be finite and below 4e15 us")
    return us


def _read_int(val: Any) -> tuple[int, bool]:
    """Converts an arg value to ``(int64, is_exact_integer)``."""
    if isinstance(val, bool) or val is None:
        return 0, False
    if isinstance(val, int):
        if _I64_MIN <= val <= _I64_MAX:
            return val, True
        return 0, False
    if isinstance(val, float):
        if math.isfinite(val) and abs(val) < 9.2e18:
            return int(val), False
        return 0, False
    if isinstance(val, str):
        return _text_as_int(val), False
    return 0, False


def _normalize_tag(val: Any) -> tuple[int, int | str]:
    """Normalizes a ``pid`` or ``tid`` into a canonical hashable tag."""
    if val is None or isinstance(val, bool):
        return 0, 0
    if isinstance(val, int):
        return 1, val
    if isinstance(val, float):
        if math.isfinite(val) and val == math.floor(val) and abs(val) < 9.2e18:
            return 1, int(val)
        return 2, f"{val:.17g}"
    if isinstance(val, str):
        return 2, val
    return 0, 0


def _tag_as_int(tag: tuple[int, int | str]) -> int:
    """Converts a normalized tag to an integer fallback for stream/device."""
    kind, val = tag
    if kind == 1:
        return int(val)
    if kind == 2:
        return _text_as_int(str(val))
    return 0


def _parse_chunk(chunk_bytes: bytes) -> dict[str, Any]:
    """Parses one JSON array chunk into chunk-local column lists."""
    events = _loads_json(chunk_bytes)
    if not isinstance(events, list):
        raise ValueError("invalid JSON: expected array of trace events")

    name_map: dict[str, int] = {}
    names: list[str] = []
    nccl_flags: list[bool] = []
    thread_map: dict[
        tuple[tuple[int, int | str], tuple[int, int | str]], int
    ] = {}
    threads: list[tuple[tuple[int, int | str], tuple[int, int | str]]] = []

    g_name: list[int] = []
    g_cat: list[int] = []
    g_start: list[int] = []
    g_end: list[int] = []
    g_bytes: list[int] = []
    g_stream: list[int] = []
    g_device: list[int] = []
    g_corr: list[int] = []

    c_row: list[int] = []
    c_op: list[int] = []
    c_dtype: list[int] = []
    c_group: list[int] = []
    c_in: list[int] = []
    c_out: list[int] = []
    c_size: list[int] = []

    o_start: list[int] = []
    o_end: list[int] = []
    o_name: list[int] = []
    o_thread: list[int] = []

    s_id: list[int] = []
    s_start: list[int] = []
    s_end: list[int] = []

    r_name: list[int] = []
    r_dur: list[int] = []
    r_calls: list[int] = []
    r_slot: dict[int, int] = {}

    l_corr: list[int] = []
    l_start: list[int] = []
    l_thread: list[int] = []

    rc_name: list[int] = []
    rc_start: list[int] = []
    rc_end: list[int] = []
    rc_thread: list[int] = []
    rc_corr: list[int] = []

    step_search = _STEP_RE.search
    cpu_cats = _CPU_OP_CATS
    rt_cats = _RUNTIME_CATS
    gpu_cats = _GPU_CATS

    def intern_name(text: str) -> int:
        code = name_map.get(text)
        if code is None:
            code = len(names)
            name_map[text] = code
            names.append(text)
            nccl_flags.append("nccl" in text.lower())
        return code

    def intern_thread(
        pid_tag: tuple[int, int | str], tid_tag: tuple[int, int | str]
    ) -> int:
        key = (pid_tag, tid_tag)
        tid = thread_map.get(key)
        if tid is None:
            tid = len(threads)
            thread_map[key] = tid
            threads.append(key)
        return tid

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ts_val = _read_time(ev["ts"]) if "ts" in ev else 0.0
        dur_val = _read_time(ev["dur"]) if "dur" in ev else 0.0
        if ev.get("ph") != "X":
            continue
        start = round(ts_val * 1000.0)
        duration = round(dur_val * 1000.0)
        if duration <= 0:
            continue
        end = start + duration

        raw_cat = ev.get("cat")
        cat = raw_cat.lower() if isinstance(raw_cat, str) else ""
        raw_name = ev.get("name")
        name = raw_name if isinstance(raw_name, str) else ""

        pid_tag = _normalize_tag(ev.get("pid"))
        tid_tag = _normalize_tag(ev.get("tid"))

        args = ev.get("args")
        has_corr = False
        corr = 0
        has_stream = False
        stream = 0
        has_bytes = False
        nbytes = 0
        has_device = False
        device = 0
        has_coll = False
        coll = ""
        coll_dtype = ""
        coll_group = ""
        coll_in = 0
        coll_out = 0
        coll_size = 0

        if isinstance(args, dict):
            if "correlation" in args:
                has_corr = True
                corr, _ = _read_int(args["correlation"])
            if "stream" in args:
                has_stream = True
                stream, _ = _read_int(args["stream"])
            if "bytes" in args:
                has_bytes = True
                nbytes, _ = _read_int(args["bytes"])
            if "device" in args:
                d_val, is_exact_int = _read_int(args["device"])
                if is_exact_int:
                    has_device = True
                    device = d_val
            raw_coll = args.get("Collective name")
            if isinstance(raw_coll, str):
                has_coll = True
                coll = raw_coll
                if "In msg nelems" in args:
                    coll_in, _ = _read_int(args["In msg nelems"])
                if "Out msg nelems" in args:
                    coll_out, _ = _read_int(args["Out msg nelems"])
                if "Group size" in args:
                    coll_size, _ = _read_int(args["Group size"])
                raw_dt = args.get("dtype")
                if isinstance(raw_dt, str):
                    coll_dtype = raw_dt
                raw_pg = args.get("Process Group Name")
                if isinstance(raw_pg, str):
                    coll_group = raw_pg

        step_match = step_search(name)
        if step_match is not None:
            if cat != "gpu_user_annotation":
                digits = step_match.group(1)
                step_val = 0
                for ch in digits:
                    if step_val < 100000000000000000:
                        step_val = step_val * 10 + (ord(ch) - 48)
                s_id.append(step_val)
                s_start.append(start)
                s_end.append(end)
        elif cat in cpu_cats:
            o_start.append(start)
            o_end.append(end)
            o_name.append(intern_name(name))
            o_thread.append(intern_thread(pid_tag, tid_tag))
        elif cat in rt_cats:
            code = intern_name(name)
            slot = r_slot.get(code)
            if slot is None:
                slot = len(r_name)
                r_slot[code] = slot
                r_name.append(code)
                r_dur.append(0)
                r_calls.append(0)
            r_dur[slot] += duration
            r_calls[slot] += 1
            th_code = intern_thread(pid_tag, tid_tag)
            rc_name.append(code)
            rc_start.append(start)
            rc_end.append(end)
            rc_thread.append(th_code)
            rc_corr.append(corr if has_corr else -1)
            if has_corr:
                l_corr.append(corr)
                l_start.append(start)
                l_thread.append(th_code)

        if cat in gpu_cats:
            code = intern_name(name)
            if "memcpy" in cat or "memset" in cat:
                gcat = 2
            elif nccl_flags[code]:
                gcat = 1
            else:
                gcat = 0
            g_name.append(code)
            g_cat.append(gcat)
            g_start.append(start)
            g_end.append(end)
            g_bytes.append(nbytes if has_bytes else 0)
            g_stream.append(stream if has_stream else _tag_as_int(tid_tag))
            g_device.append(device if has_device else _tag_as_int(pid_tag))
            g_corr.append(corr if has_corr else -1)
            if has_coll:
                c_row.append(len(g_name) - 1)
                c_op.append(intern_name(coll))
                c_dtype.append(intern_name(coll_dtype))
                c_group.append(intern_name(coll_group))
                c_in.append(coll_in)
                c_out.append(coll_out)
                c_size.append(coll_size)

    return {
        "names": names,
        "threads": threads,
        "g_name": np.asarray(g_name, dtype=np.int32),
        "g_cat": np.asarray(g_cat, dtype=np.int8),
        "g_start": np.asarray(g_start, dtype=np.int64),
        "g_end": np.asarray(g_end, dtype=np.int64),
        "g_bytes": np.asarray(g_bytes, dtype=np.int64),
        "g_stream": np.asarray(g_stream, dtype=np.int64),
        "g_device": np.asarray(g_device, dtype=np.int64),
        "g_corr": np.asarray(g_corr, dtype=np.int64),
        "c_row": np.asarray(c_row, dtype=np.int64),
        "c_op": np.asarray(c_op, dtype=np.int32),
        "c_dtype": np.asarray(c_dtype, dtype=np.int32),
        "c_group": np.asarray(c_group, dtype=np.int32),
        "c_in": np.asarray(c_in, dtype=np.int64),
        "c_out": np.asarray(c_out, dtype=np.int64),
        "c_size": np.asarray(c_size, dtype=np.int64),
        "o_start": np.asarray(o_start, dtype=np.int64),
        "o_end": np.asarray(o_end, dtype=np.int64),
        "o_name": np.asarray(o_name, dtype=np.int32),
        "o_thread": np.asarray(o_thread, dtype=np.int32),
        "s_id": np.asarray(s_id, dtype=np.int64),
        "s_start": np.asarray(s_start, dtype=np.int64),
        "s_end": np.asarray(s_end, dtype=np.int64),
        "r_name": r_name,
        "r_dur": r_dur,
        "r_calls": r_calls,
        "l_corr": l_corr,
        "l_start": l_start,
        "l_thread": l_thread,
        "rc_name": np.asarray(rc_name, dtype=np.int32),
        "rc_start": np.asarray(rc_start, dtype=np.int64),
        "rc_end": np.asarray(rc_end, dtype=np.int64),
        "rc_thread": np.asarray(rc_thread, dtype=np.int32),
        "rc_corr": np.asarray(rc_corr, dtype=np.int64),
    }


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

    launches: dict[int, tuple[float, int]] = {}
    row_base = 0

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
            c_row_p.append(ch["c_row"] + row_base)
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

        if len(ch["s_id"]):
            s_id_p.append(ch["s_id"])
            s_start_p.append(ch["s_start"])
            s_end_p.append(ch["s_end"])

        for rn, rd, rc in zip(
            ch["r_name"], ch["r_dur"], ch["r_calls"], strict=True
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

        # Later launch overwrites earlier one for the same correlation id.
        for lc, ls, lt in zip(
            ch["l_corr"], ch["l_start"], ch["l_thread"], strict=True
        ):
            launches[lc] = (float(ls), int(t_remap[lt]))

    gpu_corr = _cat(g_corr_p, np.int64)
    n_total_gpu = len(gpu_corr)
    gpu_launch_ns = np.full(n_total_gpu, np.nan, dtype=np.float64)
    gpu_launch_thread = np.full(n_total_gpu, -1, dtype=np.int64)
    if n_total_gpu and launches:
        get_launch = launches.get
        ns_list: list[float] = []
        th_list: list[int] = []
        for cid in gpu_corr.tolist():
            hit = get_launch(cid)
            if hit is None:
                ns_list.append(math.nan)
                th_list.append(-1)
            else:
                ns_list.append(hit[0])
                th_list.append(hit[1])
        gpu_launch_ns = np.asarray(ns_list, dtype=np.float64)
        gpu_launch_thread = np.asarray(th_list, dtype=np.int64)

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
        "comm_row": _cat(c_row_p, np.int64),
        "comm_op": _cat(c_op_p, np.int32),
        "comm_dtype": _cat(c_dtype_p, np.int32),
        "comm_group": _cat(c_group_p, np.int32),
        "comm_in": _cat(c_in_p, np.int64),
        "comm_out": _cat(c_out_p, np.int64),
        "comm_size": _cat(c_size_p, np.int64),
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
                    pending_futs.append(pool.submit(_parse_chunk, chunk))
                    wait_s += time.perf_counter() - t_sub
                else:
                    parsed_chunks.append(_parse_chunk(chunk))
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
