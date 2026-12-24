"""Nsight Systems SQLite trace parser."""

from __future__ import annotations

import array
from concurrent import futures
import os
import sqlite3
from typing import Any
from urllib import request as url_request

import numpy as np

_FETCH_CHUNK = 65536
_MEMCPY_NAMES: dict[int, str] = {
    1: "Memcpy_H2D",
    2: "Memcpy_D2H",
    8: "Memcpy_D2D",
    9: "Memcpy_H2H",
    10: "Memcpy_P2P",
}


def open_read_only(path: str) -> sqlite3.Connection:
    """Opens a SQLite database read-only with tuned cache pragmas.

    Args:
        path: The database file. Any character is allowed in it.

    Returns:
        The open connection, which the caller closes.

    Raises:
        RuntimeError: The file does not exist or is not a SQLite database.
    """
    if not os.path.exists(path):
        raise RuntimeError(f"cannot open {path}")
    uri = f"file:{url_request.pathname2url(os.path.abspath(path))}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA cache_size = -32000")
        except sqlite3.Error:
            conn.close()
            raise
        return conn
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"cannot open sqlite database {path}: {exc}"
        ) from exc


def _list_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _load_string_ids(
    conn: sqlite3.Connection, tables: set[str]
) -> dict[Any, str | None] | None:
    if "StringIds" not in tables:
        return None
    out: dict[Any, str | None] = {}
    cur = conn.execute("SELECT id, value FROM StringIds")
    while True:
        batch = cur.fetchmany(_FETCH_CHUNK)
        if not batch:
            break
        for sid, val in batch:
            out[sid] = None if val is None else str(val)
    return out


def _columns_of(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def _col_or(columns: set[str], name: str, fallback: str) -> str:
    return f"t.{name}" if name in columns else fallback


def _intern(table: dict[str, int], items: list[str], value: str) -> int:
    code = table.get(value)
    if code is None:
        code = len(items)
        table[value] = code
        items.append(value)
    return code


def _arr_to_np(buf: array.array[Any], dtype: Any) -> np.ndarray:
    if not len(buf):
        return np.empty(0, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype).copy()


def _read_events(
    path: str,
    tables: set[str],
    string_ids: dict[Any, str | None] | None,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int | None],
    np.ndarray,
]:
    """Reads GPU kernels, memcpys and memsets in table order."""
    name_map: dict[str, int] = {}
    names: list[str] = []
    name_codes = array.array("i")
    categories = array.array("b")
    starts = array.array("q")
    ends = array.array("q")
    byte_counts = array.array("q")
    streams = array.array("q")
    devices = array.array("q")
    correlations: list[int | None] = []
    processes = array.array("q")

    conn = open_read_only(path)
    try:
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = (
                "demangledName" if "demangledName" in cols else "shortName"
            )
            sql = (
                f"SELECT t.{name_col}, t.start, t.end, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')}, "
                f"{_col_or(cols, 'globalPid', 'NULL')} "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL t WHERE t.end > t.start"
            )
            id_to_code_cat: dict[Any, tuple[int, int]] = {}
            cur = conn.execute(sql)
            while True:
                batch = cur.fetchmany(_FETCH_CHUNK)
                if not batch:
                    break
                for raw_id, start, end, dev, stream, corr, owner in batch:
                    hit = id_to_code_cat.get(raw_id)
                    if hit is None:
                        resolved = (
                            string_ids.get(raw_id)
                            if string_ids is not None
                            else None
                        )
                        if resolved is not None:
                            text = resolved
                        elif raw_id is None:
                            text = "None"
                        else:
                            text = str(raw_id)
                        code = name_map.get(text)
                        if code is None:
                            code = len(names)
                            name_map[text] = code
                            names.append(text)
                        cat = 1 if "nccl" in text.lower() else 0
                        hit = (code, cat)
                        id_to_code_cat[raw_id] = hit
                    name_codes.append(hit[0])
                    categories.append(hit[1])
                    starts.append(int(start or 0))
                    ends.append(int(end or 0))
                    byte_counts.append(0)
                    streams.append(int(stream or 0))
                    devices.append(int(dev or 0))
                    correlations.append(None if corr is None else int(corr))
                    processes.append(_process_id(owner))

        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
            sql = (
                f"SELECT {_col_or(cols, 'copyKind', '0')}, t.start, t.end, "
                f"{_col_or(cols, 'bytes', '0')}, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')}, "
                f"{_col_or(cols, 'globalPid', 'NULL')} "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY t WHERE t.end > t.start"
            )
            cur = conn.execute(sql)
            while True:
                batch = cur.fetchmany(_FETCH_CHUNK)
                if not batch:
                    break
                for kind, start, end, nbytes, dev, stream, corr, owner in batch:
                    label = _MEMCPY_NAMES.get(int(kind or 0), "Memcpy_Other")
                    name_codes.append(_intern(name_map, names, label))
                    categories.append(2)
                    starts.append(int(start or 0))
                    ends.append(int(end or 0))
                    byte_counts.append(int(nbytes or 0))
                    streams.append(int(stream or 0))
                    devices.append(int(dev or 0))
                    correlations.append(None if corr is None else int(corr))
                    processes.append(_process_id(owner))

        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_MEMSET")
            sql = (
                "SELECT t.start, t.end, "
                f"{_col_or(cols, 'bytes', '0')}, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')}, "
                f"{_col_or(cols, 'globalPid', 'NULL')} "
                "FROM CUPTI_ACTIVITY_KIND_MEMSET t WHERE t.end > t.start"
            )
            memset_code: int | None = None
            cur = conn.execute(sql)
            while True:
                batch = cur.fetchmany(_FETCH_CHUNK)
                if not batch:
                    break
                for start, end, nbytes, dev, stream, corr, owner in batch:
                    if memset_code is None:
                        memset_code = _intern(name_map, names, "Memset")
                    name_codes.append(memset_code)
                    categories.append(2)
                    starts.append(int(start or 0))
                    ends.append(int(end or 0))
                    byte_counts.append(int(nbytes or 0))
                    streams.append(int(stream or 0))
                    devices.append(int(dev or 0))
                    correlations.append(None if corr is None else int(corr))
                    processes.append(_process_id(owner))
    finally:
        conn.close()

    return (
        names,
        _arr_to_np(name_codes, np.int32),
        _arr_to_np(categories, np.int8),
        _arr_to_np(starts, np.int64),
        _arr_to_np(ends, np.int64),
        _arr_to_np(byte_counts, np.int64),
        _arr_to_np(streams, np.int64),
        _arr_to_np(devices, np.int64),
        correlations,
        _arr_to_np(processes, np.int64),
    )


def _process_id(global_id: int | None) -> int:
    """Returns the process id in a ``globalPid``/``globalTid``, -1 if none."""
    return -1 if global_id is None else (global_id >> 24) & 0xFFFFFF


def _read_launches(
    path: str, tables: set[str]
) -> dict[tuple[int, int], tuple[int, int]]:
    """Reads first-seen launch ``(start_ns, globalTid)`` per activity.

    CUDA numbers correlation ids per process, so the key is
    ``(process id, correlationId)``. The first launch of an id is also kept
    under process -1, for exports whose activities name no process.
    """
    launches: dict[tuple[int, int], tuple[int, int]] = {}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return launches
    conn = open_read_only(path)
    try:
        cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if "correlationId" not in cols or "globalTid" not in cols:
            return launches
        sql = (
            "SELECT correlationId, globalTid, start "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IS NOT NULL"
        )
        cur = conn.execute(sql)
        while True:
            batch = cur.fetchmany(_FETCH_CHUNK)
            if not batch:
                break
            for corr, tid, start in batch:
                cid = int(corr)
                launch = (
                    -1 if start is None else int(start),
                    -1 if tid is None else int(tid),
                )
                launches.setdefault((_process_id(tid), cid), launch)
                launches.setdefault((-1, cid), launch)
    finally:
        conn.close()
    return launches


def _read_runtime_calls(
    path: str,
    tables: set[str],
    string_ids: dict[Any, str | None] | None,
) -> dict[str, Any]:
    """Reads every positive-duration CUDA runtime call."""
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return {
            "names": [],
            "name": np.empty(0, dtype=np.int32),
            "start": np.empty(0, dtype=np.int64),
            "end": np.empty(0, dtype=np.int64),
            "thread": np.empty(0, dtype=np.int64),
            "correlation": np.empty(0, dtype=np.int64),
        }
    conn = open_read_only(path)
    name_map: dict[str, int] = {}
    names: list[str] = []
    name_codes = array.array("i")
    starts = array.array("q")
    ends = array.array("q")
    threads = array.array("q")
    correlations = array.array("q")
    try:
        cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
        has_names = string_ids is not None and "nameId" in cols
        name_expr = "r.nameId" if has_names else "NULL"
        thread_expr = "r.globalTid" if "globalTid" in cols else "-1"
        corr_expr = "r.correlationId" if "correlationId" in cols else "-1"
        sql = (
            f"SELECT {name_expr}, r.start, r.end, {thread_expr}, {corr_expr} "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME r WHERE r.end > r.start"
        )
        id_to_code: dict[Any, int] = {}
        cur = conn.execute(sql)
        while True:
            batch = cur.fetchmany(_FETCH_CHUNK)
            if not batch:
                break
            for raw_id, start, end, tid, corr in batch:
                code = id_to_code.get(raw_id)
                if code is None:
                    resolved = (
                        string_ids.get(raw_id)
                        if has_names and string_ids is not None
                        else None
                    )
                    text = "unknown" if resolved is None else resolved
                    code = _intern(name_map, names, text)
                    id_to_code[raw_id] = code
                name_codes.append(code)
                starts.append(int(start or 0))
                ends.append(int(end or 0))
                threads.append(-1 if tid is None else int(tid))
                correlations.append(-1 if corr is None else int(corr))
    finally:
        conn.close()
    return {
        "names": names,
        "name": _arr_to_np(name_codes, np.int32),
        "start": _arr_to_np(starts, np.int64),
        "end": _arr_to_np(ends, np.int64),
        "thread": _arr_to_np(threads, np.int64),
        "correlation": _arr_to_np(correlations, np.int64),
    }


def _read_nvtx(
    path: str,
    tables: set[str],
    string_ids: dict[Any, str | None] | None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads closed NVTX ranges."""
    if "NVTX_EVENTS" not in tables:
        return (
            [],
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    conn = open_read_only(path)
    text_map: dict[str, int] = {}
    texts: list[str] = []
    codes = array.array("i")
    starts = array.array("q")
    ends = array.array("q")
    threads = array.array("q")
    try:
        cols = _columns_of(conn, "NVTX_EVENTS")
        thread_expr = "n.globalTid" if "globalTid" in cols else "0"
        where = "WHERE n.end IS NOT NULL AND n.end > n.start"
        if "eventType" in cols:
            where += " AND n.eventType IN (59, 60)"
        has_text_id = "textId" in cols and string_ids is not None
        has_text = "text" in cols
        if not has_text_id and not has_text:
            return (
                [],
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        text_col = "n.text" if has_text else "NULL"
        tid_col = "n.textId" if has_text_id else "NULL"
        sql = (
            f"SELECT {text_col}, {tid_col}, n.start, n.end, {thread_expr} "
            f"FROM NVTX_EVENTS n {where}"
        )
        cur = conn.execute(sql)
        while True:
            batch = cur.fetchmany(_FETCH_CHUNK)
            if not batch:
                break
            for raw_text, raw_tid, start, end, tid in batch:
                if raw_text is not None:
                    text = str(raw_text)
                elif has_text_id and string_ids is not None:
                    resolved = string_ids.get(raw_tid)
                    text = "" if resolved is None else resolved
                else:
                    text = ""
                codes.append(_intern(text_map, texts, text))
                starts.append(int(start or 0))
                ends.append(int(end or 0))
                threads.append(0 if tid is None else int(tid))
    finally:
        conn.close()
    return (
        texts,
        _arr_to_np(codes, np.int32),
        _arr_to_np(starts, np.int64),
        _arr_to_np(ends, np.int64),
        _arr_to_np(threads, np.int64),
    )


def _read_metrics(
    path: str, tables: set[str]
) -> tuple[bool, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads structured GPU_METRICS joined with TARGET_INFO_GPU_METRICS."""
    if "GPU_METRICS" not in tables or "TARGET_INFO_GPU_METRICS" not in tables:
        return (
            False,
            [],
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int16),
        )
    conn = open_read_only(path)
    name_map: dict[str, int] = {}
    names: list[str] = []
    codes = array.array("i")
    timestamps = array.array("q")
    values = array.array("d")
    gpus = array.array("h")
    try:
        cols = _columns_of(conn, "GPU_METRICS")
        if "metricId" not in cols:
            return (
                False,
                [],
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int16),
            )
        ts_col = "timestamp" if "timestamp" in cols else "rawTimestamp"
        on = "g.metricId = t.metricId"
        if "typeId" in cols and "typeId" in _columns_of(
            conn, "TARGET_INFO_GPU_METRICS"
        ):
            on += " AND g.typeId = t.typeId"
        # The low byte of the type is the GPU id (TARGET_INFO_GPU.id).
        gpu_expr = "g.typeId & 255" if "typeId" in cols else "-1"
        sql = (
            f"SELECT t.metricName, g.{ts_col}, g.value, {gpu_expr} "
            f"FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS t ON {on}"
        )
        cur = conn.execute(sql)
        while True:
            batch = cur.fetchmany(_FETCH_CHUNK)
            if not batch:
                break
            for metric_name, ts, val, gpu in batch:
                text = "None" if metric_name is None else str(metric_name)
                codes.append(_intern(name_map, names, text))
                timestamps.append(0 if ts is None else int(ts))
                values.append(0.0 if val is None else float(val))
                gpus.append(-1 if gpu is None else gpu)
    finally:
        conn.close()
    return (
        True,
        names,
        _arr_to_np(codes, np.int32),
        _arr_to_np(timestamps, np.int64),
        _arr_to_np(values, np.float64),
        _arr_to_np(gpus, np.int16),
    )


def _read_device_gpus(
    conn: sqlite3.Connection, tables: set[str]
) -> dict[tuple[int, int], tuple[int, int]]:
    """Reads which GPU each process's CUDA devices are.

    CUDA numbers the devices a process can see, so with a
    ``CUDA_VISIBLE_DEVICES`` per process each one's GPU is device 0.

    Returns:
        ``(process id, CUDA device)`` mapped to the GPU's id, as GPU metrics
        use it, and its CUDA number on the whole machine (its id if unknown).
        Empty for exports that do not say.
    """
    if "TARGET_INFO_CUDA_DEVICE" not in tables:
        return {}
    numbers = (
        dict(conn.execute("SELECT id, cuDevice FROM TARGET_INFO_GPU"))
        if "cuDevice" in _columns_of(conn, "TARGET_INFO_GPU")
        else {}
    )
    gpus: dict[tuple[int, int], tuple[int, int]] = {}
    for process, device, gpu in conn.execute(
        "SELECT pid, cudaId, gpuId FROM TARGET_INFO_CUDA_DEVICE "
        "WHERE gpuId IS NOT NULL"
    ):
        number = numbers.get(gpu)
        gpus[process, device] = (gpu, gpu if number is None else number)
    return gpus


def _read_summary(path: str, tables: set[str], table: str) -> dict[str, Any]:
    """Reads total duration and call counts grouped by API name."""
    if table not in tables or "StringIds" not in tables:
        return {
            "names": [],
            "duration_ns": np.empty(0, dtype=np.int64),
            "calls": np.empty(0, dtype=np.int64),
        }
    conn = open_read_only(path)
    names: list[str] = []
    durations: list[int] = []
    calls: list[int] = []
    try:
        sql = (
            "SELECT COALESCE(s.value, 'unknown'), SUM(r.end - r.start), "
            f"COUNT(*) FROM {table} r LEFT JOIN StringIds s "
            "ON r.nameId = s.id WHERE r.end > r.start GROUP BY 1"
        )
        for name, dur, count in conn.execute(sql):
            names.append("" if name is None else str(name))
            durations.append(int(dur or 0))
            calls.append(int(count or 0))
    finally:
        conn.close()
    return {
        "names": names,
        "duration_ns": np.asarray(durations, dtype=np.int64),
        "calls": np.asarray(calls, dtype=np.int64),
    }


def read_nsys(path: str) -> dict[str, Any]:
    """Reads an Nsight Systems SQLite export into dictionary-coded columns."""
    conn = open_read_only(path)
    try:
        tables = _list_tables(conn)
        string_ids = _load_string_ids(conn, tables)
        device_gpus = _read_device_gpus(conn, tables)
    except sqlite3.Error as exc:
        raise RuntimeError(f"sqlite query failed on {path}: {exc}") from exc
    finally:
        conn.close()

    try:
        with futures.ThreadPoolExecutor(max_workers=6) as pool:
            f_launches = pool.submit(_read_launches, path, tables)
            f_nvtx = pool.submit(_read_nvtx, path, tables, string_ids)
            f_metrics = pool.submit(_read_metrics, path, tables)
            f_runtime = pool.submit(
                _read_summary, path, tables, "CUPTI_ACTIVITY_KIND_RUNTIME"
            )
            f_osrt = pool.submit(_read_summary, path, tables, "OSRT_API")
            f_calls = pool.submit(_read_runtime_calls, path, tables, string_ids)
            events = _read_events(path, tables, string_ids)

            launches = f_launches.result()
            nvtx = f_nvtx.result()
            metrics = f_metrics.result()
            runtime = f_runtime.result()
            osrt = f_osrt.result()
            runtime_calls = f_calls.result()
    except sqlite3.Error as exc:
        raise RuntimeError(f"sqlite query failed on {path}: {exc}") from exc

    (
        names,
        gpu_name,
        gpu_category,
        gpu_start,
        gpu_end,
        gpu_bytes,
        gpu_stream,
        gpu_device,
        correlations,
        gpu_process,
    ) = events

    n = len(gpu_name)
    gpu_launch_ns = np.full(n, -1, dtype=np.int64)
    gpu_launch_thread = np.full(n, -1, dtype=np.int64)
    if launches and n:
        launch_ns_buf = array.array("q")
        launch_th_buf = array.array("q")
        get_launch = launches.get
        for owner, corr in zip(gpu_process.tolist(), correlations, strict=True):
            hit = None if corr is None else get_launch((owner, corr))
            if hit is None:
                launch_ns_buf.append(-1)
                launch_th_buf.append(-1)
            else:
                launch_ns_buf.append(hit[0])
                launch_th_buf.append(hit[1])
        gpu_launch_ns = _arr_to_np(launch_ns_buf, np.int64)
        gpu_launch_thread = _arr_to_np(launch_th_buf, np.int64)

    return {
        "names": names,
        "gpu_name": gpu_name,
        "gpu_category": gpu_category,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "gpu_bytes": gpu_bytes,
        "gpu_stream": gpu_stream,
        "gpu_device": gpu_device,
        "gpu_process": gpu_process,
        "gpu_launch_ns": gpu_launch_ns,
        "gpu_launch_thread": gpu_launch_thread,
        "nvtx_texts": nvtx[0],
        "nvtx_text": nvtx[1],
        "nvtx_start": nvtx[2],
        "nvtx_end": nvtx[3],
        "nvtx_thread": nvtx[4],
        "has_metrics": metrics[0],
        "metric_names": metrics[1],
        "metric_name": metrics[2],
        "metric_timestamp": metrics[3],
        "metric_value": metrics[4],
        "metric_gpu": metrics[5],
        "device_gpus": device_gpus,
        "runtime": runtime,
        "osrt": osrt,
        "runtime_calls": runtime_calls,
    }
