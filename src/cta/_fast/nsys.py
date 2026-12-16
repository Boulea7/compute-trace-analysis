"""High-performance Nsight Systems SQLite reader.

Queries independent SQLite tables concurrently across read-only connections
using a thread pool (``sqlite3`` releases the GIL while stepping C SQLite
statements) and builds dictionary-coded NumPy columns.
"""

from __future__ import annotations

from concurrent import futures
import math
import os
import sqlite3
from typing import Any
from urllib import request as url_request

import numpy as np

_MEMCPY_NAMES: dict[int, str] = {
    1: "Memcpy_H2D",
    2: "Memcpy_D2H",
    8: "Memcpy_D2D",
    9: "Memcpy_H2H",
    10: "Memcpy_P2P",
}


def _open_ro(path: str) -> sqlite3.Connection:
    """Opens a SQLite database read-only, matching CTA error conventions."""
    if not os.path.exists(path):
        raise RuntimeError(f"cannot open {path}")
    uri = f"file:{url_request.pathname2url(os.path.abspath(path))}?mode=ro"
    try:
        return sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"cannot open sqlite database {path}: {exc}"
        ) from exc


def _list_tables(conn: sqlite3.Connection) -> set[str]:
    """Returns all table names present in the database."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _columns_of(conn: sqlite3.Connection, table: str) -> set[str]:
    """Returns column names of a SQLite table."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def _col_or(columns: set[str], name: str, fallback: str) -> str:
    """Returns ``t.<name>`` when the column exists, else a SQL fallback."""
    return f"t.{name}" if name in columns else fallback


def _intern(table: dict[str, int], items: list[str], value: str) -> int:
    """Returns the integer dictionary code for ``value``, inserting if new."""
    code = table.get(value)
    if code is None:
        code = len(items)
        table[value] = code
        items.append(value)
    return code


def _read_events(
    path: str, tables: set[str]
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
]:
    """Reads GPU kernels, memcpys and memsets in table order."""
    name_map: dict[str, int] = {}
    names: list[str] = []
    name_codes: list[int] = []
    categories: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    byte_counts: list[int] = []
    streams: list[int] = []
    devices: list[int] = []
    correlations: list[int | None] = []

    has_string_ids = "StringIds" in tables
    conn = _open_ro(path)
    try:
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = (
                "demangledName" if "demangledName" in cols else "shortName"
            )
            name_expr = (
                f"COALESCE(s.value, CAST(t.{name_col} AS TEXT))"
                if has_string_ids
                else f"CAST(t.{name_col} AS TEXT)"
            )
            join = (
                f"LEFT JOIN StringIds s ON t.{name_col} = s.id"
                if has_string_ids
                else ""
            )
            sql = (
                f"SELECT {name_expr}, t.start, t.end, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')} "
                f"FROM CUPTI_ACTIVITY_KIND_KERNEL t {join} "
                "WHERE t.end > t.start"
            )
            nccl_cache: dict[int, int] = {}
            for raw_name, start, end, dev, stream, corr in conn.execute(sql):
                text = "None" if raw_name is None else str(raw_name)
                code = name_map.get(text)
                if code is None:
                    code = len(names)
                    name_map[text] = code
                    names.append(text)
                    nccl_cache[code] = 1 if "nccl" in text.lower() else 0
                name_codes.append(code)
                categories.append(nccl_cache[code])
                starts.append(int(start or 0))
                ends.append(int(end or 0))
                byte_counts.append(0)
                streams.append(int(stream or 0))
                devices.append(int(dev or 0))
                correlations.append(None if corr is None else int(corr))

        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
            sql = (
                f"SELECT {_col_or(cols, 'copyKind', '0')}, t.start, t.end, "
                f"{_col_or(cols, 'bytes', '0')}, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')} "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY t WHERE t.end > t.start"
            )
            for kind, start, end, nbytes, dev, stream, corr in conn.execute(
                sql
            ):
                label = _MEMCPY_NAMES.get(int(kind or 0), "Memcpy_Other")
                name_codes.append(_intern(name_map, names, label))
                categories.append(2)
                starts.append(int(start or 0))
                ends.append(int(end or 0))
                byte_counts.append(int(nbytes or 0))
                streams.append(int(stream or 0))
                devices.append(int(dev or 0))
                correlations.append(None if corr is None else int(corr))

        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_MEMSET")
            sql = (
                "SELECT t.start, t.end, "
                f"{_col_or(cols, 'bytes', '0')}, "
                f"{_col_or(cols, 'deviceId', '0')}, "
                f"{_col_or(cols, 'streamId', '0')}, "
                f"{_col_or(cols, 'correlationId', '-1')} "
                "FROM CUPTI_ACTIVITY_KIND_MEMSET t WHERE t.end > t.start"
            )
            memset_code: int | None = None
            for start, end, nbytes, dev, stream, corr in conn.execute(sql):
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
    finally:
        conn.close()

    return (
        names,
        np.asarray(name_codes, dtype=np.int32),
        np.asarray(categories, dtype=np.int8),
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(byte_counts, dtype=np.int64),
        np.asarray(streams, dtype=np.int64),
        np.asarray(devices, dtype=np.int64),
        correlations,
    )


def _read_launches(path: str, tables: set[str]) -> dict[int, tuple[float, int]]:
    """Reads first-seen launch ``(start_ns, globalTid)`` per correlationId."""
    launches: dict[int, tuple[float, int]] = {}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return launches
    conn = _open_ro(path)
    try:
        cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if "correlationId" not in cols or "globalTid" not in cols:
            return launches
        sql = (
            "SELECT correlationId, globalTid, start "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IS NOT NULL"
        )
        for corr, tid, start in conn.execute(sql):
            cid = int(corr)
            if cid not in launches:
                launches[cid] = (
                    math.nan if start is None else float(start),
                    -1 if tid is None else int(tid),
                )
    finally:
        conn.close()
    return launches


def _read_runtime_calls(path: str, tables: set[str]) -> dict[str, Any]:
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
    conn = _open_ro(path)
    name_map: dict[str, int] = {}
    names: list[str] = []
    name_codes: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    threads: list[int] = []
    correlations: list[int] = []
    try:
        cols = _columns_of(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
        has_names = "StringIds" in tables and "nameId" in cols
        name_expr = "COALESCE(s.value, 'unknown')" if has_names else "'unknown'"
        join = "LEFT JOIN StringIds s ON r.nameId = s.id" if has_names else ""
        thread_expr = "r.globalTid" if "globalTid" in cols else "-1"
        corr_expr = "r.correlationId" if "correlationId" in cols else "-1"
        sql = (
            f"SELECT {name_expr}, r.start, r.end, {thread_expr}, {corr_expr} "
            f"FROM CUPTI_ACTIVITY_KIND_RUNTIME r {join} WHERE r.end > r.start"
        )
        for name, start, end, tid, corr in conn.execute(sql):
            text = "" if name is None else str(name)
            name_codes.append(_intern(name_map, names, text))
            starts.append(int(start or 0))
            ends.append(int(end or 0))
            threads.append(-1 if tid is None else int(tid))
            correlations.append(-1 if corr is None else int(corr))
    finally:
        conn.close()
    return {
        "names": names,
        "name": np.asarray(name_codes, dtype=np.int32),
        "start": np.asarray(starts, dtype=np.int64),
        "end": np.asarray(ends, dtype=np.int64),
        "thread": np.asarray(threads, dtype=np.int64),
        "correlation": np.asarray(correlations, dtype=np.int64),
    }


def _read_nvtx(
    path: str, tables: set[str]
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
    conn = _open_ro(path)
    text_map: dict[str, int] = {}
    texts: list[str] = []
    codes: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    threads: list[int] = []
    try:
        cols = _columns_of(conn, "NVTX_EVENTS")
        thread_expr = "n.globalTid" if "globalTid" in cols else "0"
        where = "WHERE n.end IS NOT NULL AND n.end > n.start"
        if "eventType" in cols:
            where += " AND n.eventType IN (59, 60)"
        if "textId" in cols and "StringIds" in tables:
            text_expr = (
                "COALESCE(n.text, s.value, '')"
                if "text" in cols
                else "COALESCE(s.value, '')"
            )
            sql = (
                f"SELECT {text_expr}, n.start, n.end, {thread_expr} "
                "FROM NVTX_EVENTS n LEFT JOIN StringIds s "
                f"ON n.textId = s.id {where}"
            )
        elif "text" in cols:
            sql = (
                f"SELECT COALESCE(n.text, ''), n.start, n.end, {thread_expr} "
                f"FROM NVTX_EVENTS n {where}"
            )
        else:
            return (
                [],
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        for text_val, start, end, tid in conn.execute(sql):
            text = "" if text_val is None else str(text_val)
            codes.append(_intern(text_map, texts, text))
            starts.append(int(start or 0))
            ends.append(int(end or 0))
            threads.append(0 if tid is None else int(tid))
    finally:
        conn.close()
    return (
        texts,
        np.asarray(codes, dtype=np.int32),
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(threads, dtype=np.int64),
    )


def _read_metrics(
    path: str, tables: set[str]
) -> tuple[bool, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Reads structured GPU_METRICS joined with TARGET_INFO_GPU_METRICS."""
    if "GPU_METRICS" not in tables or "TARGET_INFO_GPU_METRICS" not in tables:
        return (
            False,
            [],
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    conn = _open_ro(path)
    name_map: dict[str, int] = {}
    names: list[str] = []
    codes: list[int] = []
    timestamps: list[int] = []
    values: list[float] = []
    try:
        cols = _columns_of(conn, "GPU_METRICS")
        if "metricId" not in cols:
            return (
                False,
                [],
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        ts_col = "timestamp" if "timestamp" in cols else "rawTimestamp"
        sql = (
            f"SELECT t.metricName, g.{ts_col}, g.value "
            "FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS t "
            "ON g.metricId = t.metricId"
        )
        for metric_name, ts, val in conn.execute(sql):
            text = "None" if metric_name is None else str(metric_name)
            codes.append(_intern(name_map, names, text))
            timestamps.append(0 if ts is None else int(ts))
            values.append(0.0 if val is None else float(val))
    finally:
        conn.close()
    return (
        True,
        names,
        np.asarray(codes, dtype=np.int32),
        np.asarray(timestamps, dtype=np.int64),
        np.asarray(values, dtype=np.float64),
    )


def _read_summary(path: str, tables: set[str], table: str) -> dict[str, Any]:
    """Reads total duration and call counts grouped by API name."""
    if table not in tables or "StringIds" not in tables:
        return {
            "names": [],
            "duration_ns": np.empty(0, dtype=np.int64),
            "calls": np.empty(0, dtype=np.int64),
        }
    conn = _open_ro(path)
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
    """Reads an Nsight Systems SQLite export into dictionary-coded columns.

    Args:
        path: Path to the SQLite database file.

    Returns:
        Dictionary matching CTA's Nsight Systems column layout.

    Raises:
        RuntimeError: If the file cannot be opened or is not a valid SQLite
            database.
    """
    conn = _open_ro(path)
    try:
        tables = _list_tables(conn)
    except sqlite3.Error as exc:
        raise RuntimeError(f"sqlite query failed on {path}: {exc}") from exc
    finally:
        conn.close()

    try:
        with futures.ThreadPoolExecutor(max_workers=6) as pool:
            f_launches = pool.submit(_read_launches, path, tables)
            f_nvtx = pool.submit(_read_nvtx, path, tables)
            f_metrics = pool.submit(_read_metrics, path, tables)
            f_runtime = pool.submit(
                _read_summary, path, tables, "CUPTI_ACTIVITY_KIND_RUNTIME"
            )
            f_osrt = pool.submit(_read_summary, path, tables, "OSRT_API")
            f_calls = pool.submit(_read_runtime_calls, path, tables)
            events = _read_events(path, tables)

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
    ) = events

    n = len(gpu_name)
    gpu_launch_ns = np.full(n, np.nan, dtype=np.float64)
    gpu_launch_thread = np.full(n, -1, dtype=np.int64)
    if launches and n:
        launch_ns_list: list[float] = []
        launch_th_list: list[int] = []
        get_launch = launches.get
        for corr in correlations:
            hit = None if corr is None else get_launch(corr)
            if hit is None:
                launch_ns_list.append(math.nan)
                launch_th_list.append(-1)
            else:
                launch_ns_list.append(hit[0])
                launch_th_list.append(hit[1])
        gpu_launch_ns = np.asarray(launch_ns_list, dtype=np.float64)
        gpu_launch_thread = np.asarray(launch_th_list, dtype=np.int64)

    return {
        "names": names,
        "gpu_name": gpu_name,
        "gpu_category": gpu_category,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "gpu_bytes": gpu_bytes,
        "gpu_stream": gpu_stream,
        "gpu_device": gpu_device,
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
        "runtime": runtime,
        "osrt": osrt,
        "runtime_calls": runtime_calls,
    }
