"""High-performance JAX/XProf reader for Chrome JSON, XPlane, and Perfetto.

Supports ``.trace.json[.gz]``, ``perfetto_trace.json.gz``, ``.xplane.pb[.gz]``,
and ``.pftrace[.gz]`` / ``.perfetto-trace[.gz]`` using our Cython streaming
JSON and protobuf wire decoders plus Rust-backed ``orjson`` and thread pools.
"""

from __future__ import annotations

from concurrent import futures
import dataclasses
import json
import math
import os
import re
import time
from typing import Any

import numpy as np
import orjson

from cta._fast import _jax_proto
from cta._fast import _json_split
from cta._fast import _stream

_EXECUTE_PREFIX = "CommonPjRtLoadedExecutable::Execute ("
_STREAM_MOD = 1 << 31
_I64_MAX = (1 << 63) - 1
_I64_MIN = -(1 << 63)

_DEVICE_ORD_RE = re.compile(r"/device:(?:[A-Za-z]+):(\d+)")
_COMM_RE = re.compile(
    r"all[-_]?reduce|all[-_]?gather|reduce[-_]?scatter|all[-_]?to[-_]?all"
    r"|collective[-_]?permute|nccl|^(?:send|recv)[-.\d]",
    re.IGNORECASE,
)
_COPY_RE = re.compile(
    r"memcpy|memset|copy[-_]?(?:start|done)|infeed|outfeed",
    re.IGNORECASE,
)
_BYTES_RE = re.compile(r"(?:size|num_bytes):(\d+)")

_INTERESTING_ARGS = frozenset(
    {
        "name",
        "correlation_id",
        "step_num",
        "hlo_op",
        "hlo_module",
        "module",
        "tf_op",
        "memcpy_details",
        "Memset_details",
        "device_ordinal",
    }
)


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


def _parse_nonneg_digits(text: str) -> int | None:
    if not text or not text.isascii() or not text.isdigit():
        return None
    val = int(text, 10)
    return val if val <= _I64_MAX else None


def _parse_signed_digits(text: str) -> int | None:
    if not text or not text.isascii():
        return None
    body = text[1:] if text[0] == "-" else text
    if not body or not body.isdigit():
        return None
    val = int(text, 10)
    return val if _I64_MIN <= val <= _I64_MAX else None


def _parse_device_ordinal(process_name: str) -> int | None:
    match = _DEVICE_ORD_RE.search(process_name)
    if match is None:
        return None
    return _parse_nonneg_digits(match.group(1))


def _select_device_line_prefix(line_names: list[str]) -> str:
    has_xla_ops = False
    for name in line_names:
        if name.startswith("Stream #"):
            return "Stream #"
        if name == "XLA Ops":
            has_xla_ops = True
    return "XLA Ops" if has_xla_ops else ""


def _classify_op(name: str, hlo_op_raw: str) -> int:
    hlo_op = hlo_op_raw or name
    if _COMM_RE.search(name) or _COMM_RE.search(hlo_op):
        return 1
    if _COPY_RE.search(name):
        return 2
    return 0


def _parse_transfer_bytes(details: str) -> int:
    if not details:
        return 0
    match = _BYTES_RE.search(details)
    if match is None:
        return 0
    val = _parse_nonneg_digits(match.group(1))
    return 0 if val is None else val


def _compute_scope(arg_name: str, tf_op: str, module: str) -> tuple[str, str]:
    for text in (arg_name, tf_op):
        if "/" in text or text.startswith("jit("):
            parts = [seg for seg in text.split("/") if seg]
            if not parts:
                return "", ""
            return parts[-1], " > ".join(parts)
    if module.startswith(("jit_", "pjit_", "pmap_")):
        prefix, rest = module.split("_", 1)
        scoped = f"{prefix}({rest})"
        return scoped, scoped
    if module:
        return module, module
    return "", ""


class _JaxEventBuilder:
    """Unified column builder shared by JSON, XPlane, and Perfetto readers."""

    __slots__ = (
        "fmt",
        "name_map",
        "names",
        "launches",
        "op_name",
        "op_scope",
        "op_scope_path",
        "op_hlo_op",
        "op_hlo_module",
        "op_category",
        "op_start",
        "op_end",
        "op_bytes",
        "op_stream",
        "op_device",
        "op_correlation",
        "step_id",
        "step_start",
        "step_end",
        "exec_module",
        "exec_start",
        "exec_end",
        "rcall_name",
        "rcall_start",
        "rcall_end",
        "rcall_thread",
        "rcall_correlation",
    )

    def __init__(self, fmt: str) -> None:
        self.fmt = fmt
        self.name_map: dict[str, int] = {}
        self.names: list[str] = []
        self.launches: dict[int, float] = {}
        self.op_name: list[int] = []
        self.op_scope: list[int] = []
        self.op_scope_path: list[int] = []
        self.op_hlo_op: list[int] = []
        self.op_hlo_module: list[int] = []
        self.op_category: list[int] = []
        self.op_start: list[int] = []
        self.op_end: list[int] = []
        self.op_bytes: list[int] = []
        self.op_stream: list[int] = []
        self.op_device: list[int] = []
        self.op_correlation: list[int] = []
        self.step_id: list[int] = []
        self.step_start: list[int] = []
        self.step_end: list[int] = []
        self.exec_module: list[int] = []
        self.exec_start: list[int] = []
        self.exec_end: list[int] = []
        self.rcall_name: list[int] = []
        self.rcall_start: list[int] = []
        self.rcall_end: list[int] = []
        self.rcall_thread: list[int] = []
        self.rcall_correlation: list[int] = []

    def _intern(self, text: str) -> int:
        code = self.name_map.get(text)
        if code is None:
            code = len(self.names)
            self.name_map[text] = code
            self.names.append(text)
        return code

    def add_step(self, step_num: int, start_ns: int, end_ns: int) -> None:
        self.step_id.append(step_num)
        self.step_start.append(start_ns)
        self.step_end.append(end_ns)

    def add_execution(self, module: str, start_ns: int, end_ns: int) -> None:
        self.exec_module.append(self._intern(module))
        self.exec_start.append(start_ns)
        self.exec_end.append(end_ns)

    def add_api_call(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        thread_id: int,
        correlation_id: int,
    ) -> None:
        if correlation_id not in self.launches:
            self.launches[correlation_id] = float(start_ns)
        self.rcall_name.append(self._intern(name))
        self.rcall_start.append(start_ns)
        self.rcall_end.append(end_ns)
        self.rcall_thread.append(thread_id)
        self.rcall_correlation.append(correlation_id)

    def add_op(
        self,
        name: str,
        arg_name: str,
        tf_op: str,
        hlo_op_raw: str,
        module: str,
        transfer_details: str,
        start_ns: int,
        end_ns: int,
        stream: int,
        device: int,
        correlation_id: int,
    ) -> None:
        scope, scope_path = _compute_scope(arg_name, tf_op, module)
        self.op_name.append(self._intern(name))
        self.op_scope.append(self._intern(scope))
        self.op_scope_path.append(self._intern(scope_path))
        self.op_hlo_op.append(self._intern(hlo_op_raw))
        self.op_hlo_module.append(self._intern(module))
        self.op_category.append(_classify_op(name, hlo_op_raw))
        self.op_start.append(start_ns)
        self.op_end.append(end_ns)
        self.op_bytes.append(_parse_transfer_bytes(transfer_details))
        self.op_stream.append(stream)
        self.op_device.append(device)
        self.op_correlation.append(correlation_id)

    def finish(self, timing: dict[str, float]) -> dict[str, Any]:
        get_launch = self.launches.get
        op_launch_ns = np.asarray(
            [
                get_launch(cid, math.nan) if cid >= 0 else math.nan
                for cid in self.op_correlation
            ],
            dtype=np.float64,
        )
        return {
            "format": self.fmt,
            "names": self.names,
            "op_name": np.asarray(self.op_name, dtype=np.int32),
            "op_scope": np.asarray(self.op_scope, dtype=np.int32),
            "op_scope_path": np.asarray(self.op_scope_path, dtype=np.int32),
            "op_hlo_op": np.asarray(self.op_hlo_op, dtype=np.int32),
            "op_hlo_module": np.asarray(self.op_hlo_module, dtype=np.int32),
            "op_category": np.asarray(self.op_category, dtype=np.int8),
            "op_start": np.asarray(self.op_start, dtype=np.int64),
            "op_end": np.asarray(self.op_end, dtype=np.int64),
            "op_bytes": np.asarray(self.op_bytes, dtype=np.int64),
            "op_stream": np.asarray(self.op_stream, dtype=np.int64),
            "op_device": np.asarray(self.op_device, dtype=np.int64),
            "op_correlation": np.asarray(self.op_correlation, dtype=np.int64),
            "op_launch_ns": op_launch_ns,
            "step_id": np.asarray(self.step_id, dtype=np.int64),
            "step_start": np.asarray(self.step_start, dtype=np.int64),
            "step_end": np.asarray(self.step_end, dtype=np.int64),
            "exec_module": np.asarray(self.exec_module, dtype=np.int32),
            "exec_start": np.asarray(self.exec_start, dtype=np.int64),
            "exec_end": np.asarray(self.exec_end, dtype=np.int64),
            "rcall_name": np.asarray(self.rcall_name, dtype=np.int32),
            "rcall_start": np.asarray(self.rcall_start, dtype=np.int64),
            "rcall_end": np.asarray(self.rcall_end, dtype=np.int64),
            "rcall_thread": np.asarray(self.rcall_thread, dtype=np.int64),
            "rcall_correlation": np.asarray(
                self.rcall_correlation, dtype=np.int64
            ),
            "timing": timing,
        }


# ---------------------------------------------------------------------------
# Format detection.


def _detect_format_by_content(path: str) -> str:
    head = b""
    for block in _stream.iter_blocks(path, 512):
        head = block
        break
    if not head:
        return "xplane"
    stripped = head.lstrip(b" \t\r\n")
    if stripped and stripped[0] in (0x7B, 0x5B):  # '{', '['
        return "json"
    if len(head) >= 2 and head[0] == 0x0A:
        p = 1
        shift = 0
        while p < len(head) and shift < 64:
            b = head[p]
            p += 1
            if (b & 0x80) == 0:
                break
            shift += 7
        if p < len(head):
            if head[p] in (0x08, 0x12, 0x1A, 0x22, 0x32):
                return "xplane"
            return "pftrace"
    raise ValueError(f"cannot determine JAX trace format for {path}")


def _resolve_format(path: str, requested: str) -> str:
    if requested in ("json", "xplane", "pftrace"):
        return requested
    if requested != "auto":
        raise ValueError(
            f"unknown JAX format '{requested}'; "
            "use auto, json, xplane or pftrace"
        )
    low = path.lower()
    if low.endswith((".xplane.pb", ".xplane.pb.gz")):
        return "xplane"
    if low.endswith(
        (".pftrace", ".pftrace.gz", ".perfetto-trace", ".perfetto-trace.gz")
    ):
        return "pftrace"
    if low.endswith((".json", ".json.gz")):
        return "json"
    return _detect_format_by_content(path)


# ---------------------------------------------------------------------------
# 1. Chrome-trace JSON reader.


def _read_time(val: Any) -> float:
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


def _scalar_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, bool):
        return "True" if val else ""
    if isinstance(val, int):
        return "" if val == 0 else str(val)
    if isinstance(val, float):
        return "" if val == 0.0 else f"{val:.17g}"
    return ""


def _read_nonneg_arg(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 0 <= val <= _I64_MAX else None
    if isinstance(val, str):
        return _parse_nonneg_digits(val)
    return None


def _read_signed_arg(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if _I64_MIN <= val <= _I64_MAX else None
    if isinstance(val, str):
        return _parse_signed_digits(val)
    return None


def _normalize_tag(val: Any) -> tuple[int, int | str]:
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
    kind, val = tag
    if kind == 1:
        return int(val)
    if kind == 2:
        parsed = _parse_signed_digits(str(val))
        return 0 if parsed is None else parsed
    return 0


def _parse_json_chunk(
    chunk_bytes: bytes,
) -> tuple[list[tuple[bool, Any, Any, str]], list[tuple[Any, ...]]]:
    events = _loads_json(chunk_bytes)
    if not isinstance(events, list):
        raise ValueError("invalid JSON: expected array of trace events")
    metas: list[tuple[bool, Any, Any, str]] = []
    parsed: list[tuple[Any, ...]] = []

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ts_val = _read_time(ev["ts"]) if "ts" in ev else 0.0
        dur_val = _read_time(ev["dur"]) if "dur" in ev else 0.0
        ph = ev.get("ph")
        if ph == "M":
            name = ev.get("name")
            if name == "process_name":
                args = ev.get("args")
                aname = (
                    _scalar_text(args.get("name"))
                    if isinstance(args, dict)
                    else ""
                )
                metas.append(
                    (False, _normalize_tag(ev.get("pid")), None, aname)
                )
            elif name == "thread_name":
                args = ev.get("args")
                aname = (
                    _scalar_text(args.get("name"))
                    if isinstance(args, dict)
                    else ""
                )
                metas.append(
                    (
                        True,
                        _normalize_tag(ev.get("pid")),
                        _normalize_tag(ev.get("tid")),
                        aname,
                    )
                )
            continue
        if ph != "X":
            continue
        dur_ns = round(dur_val * 1000.0)
        if dur_ns <= 0:
            continue
        start_ns = round(ts_val * 1000.0)
        end_ns = start_ns + dur_ns
        raw_name = ev.get("name")
        ename = (
            raw_name if isinstance(raw_name, str) else _scalar_text(raw_name)
        )
        pid_tag = _normalize_tag(ev.get("pid"))
        tid_tag = _normalize_tag(ev.get("tid"))

        args = ev.get("args")
        extra: tuple[Any, ...] | None = None
        if isinstance(args, dict) and args:
            has_step_num = False
            step_num = 0
            has_hlo_op = False
            corr_id = -1
            dev_ord = 0
            arg_name = ""
            tf_op = ""
            hlo_op = ""
            hlo_module = ""
            module = ""
            memcpy_det = ""
            memset_det = ""
            interesting = False

            if "name" in args:
                arg_name = _scalar_text(args["name"])
                if arg_name:
                    interesting = True
            if "correlation_id" in args:
                cid = _read_nonneg_arg(args["correlation_id"])
                if cid is not None:
                    corr_id = cid
                    interesting = True
            if "step_num" in args:
                sn = _read_signed_arg(args["step_num"])
                if sn is not None:
                    has_step_num = True
                    step_num = sn
                    interesting = True
            if "hlo_op" in args:
                has_hlo_op = True
                hlo_op = _scalar_text(args["hlo_op"])
                interesting = True
            if "hlo_module" in args:
                hlo_module = _scalar_text(args["hlo_module"])
                if hlo_module:
                    interesting = True
            if "module" in args:
                module = _scalar_text(args["module"])
                if module:
                    interesting = True
            if "tf_op" in args:
                tf_op = _scalar_text(args["tf_op"])
                if tf_op:
                    interesting = True
            if "memcpy_details" in args:
                memcpy_det = _scalar_text(args["memcpy_details"])
                if memcpy_det:
                    interesting = True
            if "Memset_details" in args:
                memset_det = _scalar_text(args["Memset_details"])
                if memset_det:
                    interesting = True
            if "device_ordinal" in args:
                ord_val = _read_nonneg_arg(args["device_ordinal"])
                if ord_val is not None:
                    dev_ord = ord_val
                    interesting = True

            if interesting:
                extra = (
                    has_step_num,
                    step_num,
                    has_hlo_op,
                    corr_id,
                    dev_ord,
                    arg_name,
                    tf_op,
                    hlo_op,
                    hlo_module,
                    module,
                    memcpy_det,
                    memset_det,
                )
        parsed.append((ename, pid_tag, tid_tag, start_ns, end_ns, extra))
    return metas, parsed


def _read_jax_json(
    path: str, threads: int, chunk_bytes: int, block_bytes: int
) -> dict[str, Any]:
    splitter = _json_split.JsonSplitter(
        chunk_bytes, capture_distributed_info=False
    )
    read_s = 0.0
    split_s = 0.0
    wait_s = 0.0
    pending: list[futures.Future[Any]] = []
    chunks: list[
        tuple[list[tuple[bool, Any, Any, str]], list[tuple[Any, ...]]]
    ] = []

    pool = (
        futures.ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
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
                    pending.append(pool.submit(_parse_json_chunk, chunk))
                    wait_s += time.perf_counter() - t_sub
                else:
                    chunks.append(_parse_json_chunk(chunk))
        splitter.finish()
        t_finish = time.perf_counter()
        if pool is not None:
            chunks = [fut.result() for fut in pending]
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    # Pass 1: resolve process_name & thread_name metadata across all chunks.
    process_names: dict[Any, str] = {}
    thread_names: dict[tuple[Any, Any], str] = {}
    pid_threads: dict[Any, list[tuple[Any, Any]]] = {}
    for metas, _ in chunks:
        for is_thread, pid_tag, tid_tag, mname in metas:
            if not is_thread:
                process_names[pid_tag] = mname
            else:
                pt = (pid_tag, tid_tag)
                if pt not in thread_names:
                    pid_threads.setdefault(pid_tag, []).append(pt)
                thread_names[pt] = mname

    devices_by_pid: dict[Any, int] = {}
    line_prefix_by_pid: dict[Any, str] = {}
    for pid_tag, pname in process_names.items():
        ord_val = _parse_device_ordinal(pname)
        if ord_val is not None:
            devices_by_pid[pid_tag] = ord_val
            lnames = [thread_names[pt] for pt in pid_threads.get(pid_tag, ())]
            line_prefix_by_pid[pid_tag] = _select_device_line_prefix(lnames)

    # Pass 2: emit events in exact trace order.
    builder = _JaxEventBuilder("json")
    host_thread_ids: dict[tuple[Any, Any], int] = {}
    # Cache per (pid_tag, tid_tag) -> (is_device, line_allowed, dev_ord, stream)
    thread_cache: dict[tuple[Any, Any], tuple[bool, bool, int, int]] = {}

    for _, events in chunks:
        for ename, pid_tag, tid_tag, start_ns, end_ns, extra in events:
            pt = (pid_tag, tid_tag)
            resolved = thread_cache.get(pt)
            if resolved is None:
                stream = _tag_as_int(tid_tag) % _STREAM_MOD
                dev_ord = devices_by_pid.get(pid_tag)
                if dev_ord is not None:
                    prefix = line_prefix_by_pid[pid_tag]
                    allowed = (
                        True
                        if not prefix
                        else thread_names.get(pt, "").startswith(prefix)
                    )
                    resolved = (True, allowed, dev_ord, stream)
                else:
                    resolved = (False, True, 0, stream)
                thread_cache[pt] = resolved
            is_device, line_allowed, dev_ord, stream = resolved

            if not is_device and extra is None:
                continue
            if extra is not None:
                (
                    has_step_num,
                    step_num,
                    has_hlo_op,
                    corr_id,
                    ev_dev_ord,
                    arg_name,
                    tf_op,
                    hlo_op,
                    hlo_module,
                    module,
                    memcpy_det,
                    memset_det,
                ) = extra
            else:
                has_step_num = False
                step_num = 0
                has_hlo_op = False
                corr_id = -1
                ev_dev_ord = 0
                arg_name = ""
                tf_op = ""
                hlo_op = ""
                hlo_module = ""
                module = ""
                memcpy_det = ""
                memset_det = ""

            if has_step_num and not is_device:
                builder.add_step(step_num, start_ns, end_ns)
                continue
            if not is_device and ename.startswith(_EXECUTE_PREFIX) and arg_name:
                builder.add_execution(arg_name, start_ns, end_ns)
            if not is_device and not has_hlo_op:
                if corr_id >= 0:
                    htid = host_thread_ids.get(pt)
                    if htid is None:
                        htid = len(host_thread_ids)
                        host_thread_ids[pt] = htid
                    builder.add_api_call(ename, start_ns, end_ns, htid, corr_id)
                continue
            if is_device and not line_allowed:
                continue
            mod = hlo_module or module
            details = memcpy_det or memset_det
            device = dev_ord if is_device else ev_dev_ord
            builder.add_op(
                ename,
                arg_name,
                tf_op,
                hlo_op,
                mod,
                details,
                start_ns,
                end_ns,
                stream,
                device,
                corr_id,
            )

    finish_s = time.perf_counter() - t_finish
    return builder.finish(
        {
            "read": read_s,
            "split": max(0.0, split_s),
            "submit_wait": wait_s,
            "finish": finish_s,
        }
    )


# ---------------------------------------------------------------------------
# 2. XPlane protobuf reader.


def _stat_as_string(kind: int, val: Any, stat_meta: dict[int, str]) -> str:
    if kind in (4, 5):  # str / bytes
        return str(val)
    if kind == 6:  # ref_value
        return stat_meta.get(int(val), "")
    if kind in (2, 3):  # uint64 / int64
        iv = int(val)
        return "" if iv == 0 else str(iv)
    if kind == 1:  # double
        dv = float(val)
        return "" if dv == 0.0 else f"{dv:.17g}"
    return ""


def _stat_as_nonneg(
    kind: int, val: Any, stat_meta: dict[int, str]
) -> int | None:
    if kind == 3:
        iv = int(val)
        return iv if iv >= 0 else None
    if kind == 2:
        uv = int(val)
        return uv if uv <= _I64_MAX else None
    if kind in (4, 5):
        return _parse_nonneg_digits(str(val))
    if kind == 6:
        ref_text = stat_meta.get(int(val))
        return None if ref_text is None else _parse_nonneg_digits(ref_text)
    return None


def _stat_as_signed(
    kind: int, val: Any, stat_meta: dict[int, str]
) -> int | None:
    if kind == 3:
        return int(val)
    if kind == 2:
        uv = int(val)
        return uv if uv <= _I64_MAX else None
    if kind in (4, 5):
        return _parse_signed_digits(str(val))
    if kind == 6:
        ref_text = stat_meta.get(int(val))
        return None if ref_text is None else _parse_signed_digits(ref_text)
    return None


def _parse_xplane_payload(
    payload: bytes,
) -> tuple[
    list[tuple[int, int, int]],
    list[tuple[str, int, int]],
    list[tuple[str, int, int, int, int]],
    list[tuple[Any, ...]],
]:
    plane_name, lines, event_meta, stat_meta = _jax_proto.decode_xplane(payload)
    if not lines:
        return [], [], [], []
    dev_ord = _parse_device_ordinal(plane_name)
    is_device = dev_ord is not None
    device_ordinal = 0 if dev_ord is None else dev_ord

    line_prefix = ""
    if is_device:
        line_prefix = _select_device_line_prefix(
            [disp if disp else name for _, name, disp, _, _ in lines]
        )

    key_map: dict[int, str] = {
        mid: mname
        for mid, mname in stat_meta.items()
        if mname in _INTERESTING_ARGS
    }

    steps: list[tuple[int, int, int]] = []
    execs: list[tuple[str, int, int]] = []
    calls: list[tuple[str, int, int, int, int]] = []
    ops: list[tuple[Any, ...]] = []

    for line_id, lname, ldisp, line_ts_ns, events in lines:
        eff_lname = ldisp if ldisp else lname
        if is_device and line_prefix and not eff_lname.startswith(line_prefix):
            continue
        stream = line_id % _STREAM_MOD

        for is_occ, meta_id, offset_ns, dur_ns, ev_stats in events:
            if is_occ or dur_ns <= 0:
                continue
            start_ns = line_ts_ns + offset_ns
            end_ns = start_ns + dur_ns

            meta = event_meta.get(meta_id)
            has_step_num = False
            step_num = 0
            has_hlo_op = False
            corr_id = -1
            ev_dev_ord = 0
            arg_name = ""
            tf_op = ""
            hlo_op = ""
            hlo_module = ""
            module = ""
            memcpy_det = ""
            memset_det = ""

            stat_sources = (
                (meta[2], ev_stats)
                if meta is not None and meta[2]
                else (ev_stats,)
            )
            for stat_list in stat_sources:
                for smid, skind, sval in stat_list:
                    key = key_map.get(smid)
                    if key is None:
                        continue
                    if key == "step_num":
                        sn = _stat_as_signed(skind, sval, stat_meta)
                        if sn is not None:
                            has_step_num = True
                            step_num = sn
                    elif key == "correlation_id":
                        cid = _stat_as_nonneg(skind, sval, stat_meta)
                        if cid is not None:
                            corr_id = cid
                    elif key == "device_ordinal":
                        ov = _stat_as_nonneg(skind, sval, stat_meta)
                        if ov is not None:
                            ev_dev_ord = ov
                    elif key == "hlo_op":
                        has_hlo_op = True
                        hlo_op = _stat_as_string(skind, sval, stat_meta)
                    elif key == "hlo_module":
                        hlo_module = _stat_as_string(skind, sval, stat_meta)
                    elif key == "module":
                        module = _stat_as_string(skind, sval, stat_meta)
                    elif key == "name":
                        arg_name = _stat_as_string(skind, sval, stat_meta)
                    elif key == "tf_op":
                        tf_op = _stat_as_string(skind, sval, stat_meta)
                    elif key == "memcpy_details":
                        memcpy_det = _stat_as_string(skind, sval, stat_meta)
                    elif key == "Memset_details":
                        memset_det = _stat_as_string(skind, sval, stat_meta)

            if has_step_num and not is_device:
                steps.append((step_num, start_ns, end_ns))
                continue

            ename = (
                (meta[1] if meta[1] else meta[0]) if meta is not None else ""
            )
            if not is_device and ename.startswith(_EXECUTE_PREFIX) and arg_name:
                execs.append((arg_name, start_ns, end_ns))

            if not is_device and not has_hlo_op:
                if corr_id >= 0:
                    calls.append((ename, start_ns, end_ns, line_id, corr_id))
                continue

            mod = hlo_module or module
            details = memcpy_det or memset_det
            dev = device_ordinal if is_device else ev_dev_ord
            ops.append(
                (
                    ename,
                    arg_name,
                    tf_op,
                    hlo_op,
                    mod,
                    details,
                    start_ns,
                    end_ns,
                    stream,
                    dev,
                    corr_id,
                )
            )
    return steps, execs, calls, ops


def _read_jax_xplane(path: str, threads: int) -> dict[str, Any]:
    splitter = _jax_proto.ProtoFrameSplitter(1)
    read_s = 0.0
    split_s = 0.0
    wait_s = 0.0
    pending: list[futures.Future[Any]] = []
    planes: list[Any] = []

    pool = (
        futures.ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
    )
    try:
        block_iter = _stream.iter_blocks(path, 1 << 20)
        while True:
            t0 = time.perf_counter()
            try:
                block = next(block_iter)
            except StopIteration:
                read_s += time.perf_counter() - t0
                break
            t1 = time.perf_counter()
            read_s += t1 - t0
            frames = splitter.feed(block)
            t2 = time.perf_counter()
            split_s += t2 - t1
            for payload in frames:
                if pool is not None:
                    t_sub = time.perf_counter()
                    pending.append(pool.submit(_parse_xplane_payload, payload))
                    wait_s += time.perf_counter() - t_sub
                else:
                    planes.append(_parse_xplane_payload(payload))
        splitter.finish()
        t_finish = time.perf_counter()
        if pool is not None:
            planes = [fut.result() for fut in pending]
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    builder = _JaxEventBuilder("xplane")
    next_thread_id = 0
    for steps, execs, calls, ops in planes:
        line_thread_map: dict[int, int] = {}
        for step_num, start_ns, end_ns in steps:
            builder.add_step(step_num, start_ns, end_ns)
        for module, start_ns, end_ns in execs:
            builder.add_execution(module, start_ns, end_ns)
        for ename, start_ns, end_ns, line_id, corr_id in calls:
            tid = line_thread_map.get(line_id)
            if tid is None:
                tid = next_thread_id
                next_thread_id += 1
                line_thread_map[line_id] = tid
            builder.add_api_call(ename, start_ns, end_ns, tid, corr_id)
        for op in ops:
            builder.add_op(*op)

    finish_s = time.perf_counter() - t_finish
    return builder.finish(
        {
            "read": read_s,
            "split": max(0.0, split_s),
            "submit_wait": wait_s,
            "finish": finish_s,
        }
    )


# ---------------------------------------------------------------------------
# 3. Binary Perfetto (.pftrace) protobuf reader.


@dataclasses.dataclass(slots=True)
class _SliceArgs:
    has_step_num: bool = False
    has_hlo_op: bool = False
    step_num: int = 0
    correlation_id: int = -1
    device_ordinal: int = 0
    arg_name: str = ""
    tf_op: str = ""
    hlo_op: str = ""
    hlo_module: str = ""
    module: str = ""
    memcpy_details: str = ""
    memset_details: str = ""


def _merge_slice_args(dst: _SliceArgs, src: _SliceArgs) -> None:
    if not dst.has_step_num and src.has_step_num:
        dst.has_step_num = True
        dst.step_num = src.step_num
    if not dst.has_hlo_op and src.has_hlo_op:
        dst.has_hlo_op = True
        dst.hlo_op = src.hlo_op
    if dst.correlation_id < 0 and src.correlation_id >= 0:
        dst.correlation_id = src.correlation_id
    if dst.device_ordinal == 0 and src.device_ordinal != 0:
        dst.device_ordinal = src.device_ordinal
    if not dst.arg_name:
        dst.arg_name = src.arg_name
    if not dst.tf_op:
        dst.tf_op = src.tf_op
    if not dst.hlo_module:
        dst.hlo_module = src.hlo_module
    if not dst.module:
        dst.module = src.module
    if not dst.memcpy_details:
        dst.memcpy_details = src.memcpy_details
    if not dst.memset_details:
        dst.memset_details = src.memset_details


def _apply_kv_str(key: str, val: str, out: _SliceArgs) -> None:
    if key == "name":
        out.arg_name = val
    elif key == "tf_op":
        out.tf_op = val
    elif key == "hlo_op":
        out.has_hlo_op = True
        out.hlo_op = val
    elif key == "hlo_module":
        out.hlo_module = val
    elif key == "module":
        out.module = val
    elif key == "memcpy_details":
        out.memcpy_details = val
    elif key == "Memset_details":
        out.memset_details = val
    elif key == "correlation_id":
        cid = _parse_nonneg_digits(val)
        if cid is not None:
            out.correlation_id = cid
    elif key == "step_num":
        sn = _parse_signed_digits(val)
        if sn is not None:
            out.has_step_num = True
            out.step_num = sn
    elif key == "device_ordinal":
        ov = _parse_nonneg_digits(val)
        if ov is not None:
            out.device_ordinal = ov


def _apply_kv_int(key: str, val: int, out: _SliceArgs) -> None:
    if key == "correlation_id":
        if val >= 0:
            out.correlation_id = val
    elif key == "step_num":
        out.has_step_num = True
        out.step_num = val
    elif key == "device_ordinal":
        if val >= 0:
            out.device_ordinal = val
    elif key == "hlo_op":
        out.has_hlo_op = True
        out.hlo_op = "" if val == 0 else str(val)
    elif val != 0:
        _apply_kv_str(key, str(val), out)


@dataclasses.dataclass(slots=True)
class _SeqState:
    event_names: dict[int, str] = dataclasses.field(default_factory=dict)
    annotation_names: dict[int, str] = dataclasses.field(default_factory=dict)
    annotation_strings: dict[int, str] = dataclasses.field(default_factory=dict)
    default_track_uuid: int = 0
    last_timestamp_ns: int = 0

    def clear_incremental(self) -> None:
        self.event_names.clear()
        self.annotation_names.clear()
        self.annotation_strings.clear()
        self.default_track_uuid = 0
        self.last_timestamp_ns = 0


@dataclasses.dataclass(slots=True)
class _TrackInfo:
    parent_uuid: int = 0
    has_parent: bool = False
    name: str = ""
    has_process: bool = False
    process_name: str = ""
    pid: int = 0
    has_pid: bool = False
    has_thread: bool = False
    thread_name: str = ""
    tid: int = 0
    has_tid: bool = False


def _apply_debug_ann(
    ann: tuple[Any, ...], seq: _SeqState, out: _SliceArgs, depth: int = 0
) -> None:
    if depth > 8:
        return
    name_obj, iid_obj, vkind, val_obj, entries = ann
    if entries:
        for entry in entries:
            _apply_debug_ann(entry, seq, out, depth + 1)
        return
    key = (
        name_obj
        if name_obj is not None
        else (
            seq.annotation_names.get(iid_obj, "") if iid_obj is not None else ""
        )
    )
    if key not in _INTERESTING_ARGS:
        return
    if vkind in (5, 6):  # str / legacy_json
        _apply_kv_str(key, str(val_obj), out)
    elif vkind == 7:  # string_value_iid
        s = seq.annotation_strings.get(int(val_obj))
        if s is not None:
            _apply_kv_str(key, s, out)
    elif vkind == 3:  # int
        _apply_kv_int(key, int(val_obj), out)
    elif vkind == 2:  # uint
        uv = int(val_obj)
        if uv <= _I64_MAX:
            _apply_kv_int(key, uv, out)
    elif vkind == 4:  # double
        dv = float(val_obj)
        if dv != 0.0:
            _apply_kv_str(key, f"{dv:.17g}", out)
    elif vkind == 1:  # bool
        if val_obj:
            _apply_kv_str(key, "True", out)
    elif key == "hlo_op":
        out.has_hlo_op = True


def _apply_chrome_arg(
    arg: tuple[Any, ...], string_table: list[str], out: _SliceArgs
) -> None:
    name_obj, idx_obj, vkind, val_obj = arg
    if name_obj is not None:
        key = name_obj
    elif idx_obj is not None and 1 <= idx_obj <= len(string_table):
        key = string_table[idx_obj - 1]
    else:
        return
    if key not in _INTERESTING_ARGS:
        return
    if vkind in (5, 6):
        _apply_kv_str(key, str(val_obj), out)
    elif vkind == 3:
        _apply_kv_int(key, int(val_obj), out)
    elif vkind == 2:
        uv = int(val_obj)
        if uv <= _I64_MAX:
            _apply_kv_int(key, uv, out)
    elif vkind == 4:
        dv = float(val_obj)
        if dv != 0.0:
            _apply_kv_str(key, f"{dv:.17g}", out)
    elif vkind == 1:
        if val_obj:
            _apply_kv_str(key, "True", out)
    elif key == "hlo_op":
        out.has_hlo_op = True


def _read_jax_pftrace(path: str) -> dict[str, Any]:
    splitter = _jax_proto.ProtoFrameSplitter(1)
    descriptors: dict[int, _TrackInfo] = {}
    sequences: dict[int, _SeqState] = {}
    open_slices: dict[int, list[tuple[str, int, _SliceArgs]]] = {}
    buffered: list[tuple[bool, int, int, int, str, int, int, _SliceArgs]] = []
    chrome_metas: list[tuple[bool, int, int, str]] = []

    read_s = 0.0
    parse_s = 0.0
    block_iter = _stream.iter_blocks(path, 1 << 20)
    while True:
        t0 = time.perf_counter()
        try:
            block = next(block_iter)
        except StopIteration:
            read_s += time.perf_counter() - t0
            break
        t1 = time.perf_counter()
        read_s += t1 - t0
        frames = splitter.feed(block)
        for payload in frames:
            tp0 = time.perf_counter()
            pkt = _jax_proto.decode_perfetto_packet(payload)
            seq_id = int(pkt.get("seq_id", 0))
            seq = sequences.get(seq_id)
            if seq is None:
                seq = _SeqState()
                sequences[seq_id] = seq
            if pkt.get("seq_flags", 0) & 1:
                seq.clear_incremental()
            if "default_track_uuid" in pkt:
                seq.default_track_uuid = int(pkt["default_track_uuid"])
            if "intern_ev_names" in pkt:
                for iid, nm in pkt["intern_ev_names"]:
                    seq.event_names[iid] = nm
                for iid, nm in pkt["intern_ann_names"]:
                    seq.annotation_names[iid] = nm
                for iid, nm in pkt["intern_ann_strs"]:
                    seq.annotation_strings[iid] = nm

            dkind = pkt.get("data_kind")
            if dkind == "td":
                td = pkt["data"]
                if "uuid" in td:
                    uuid = int(td["uuid"])
                    info = descriptors.get(uuid)
                    if info is None:
                        info = _TrackInfo()
                        descriptors[uuid] = info
                    if "parent_uuid" in td:
                        info.parent_uuid = int(td["parent_uuid"])
                        info.has_parent = True
                    if "name" in td:
                        info.name = td["name"]
                    elif "static_name" in td:
                        info.name = td["static_name"]
                    if td.get("has_process"):
                        info.has_process = True
                    if td.get("has_thread"):
                        info.has_thread = True
                    if "pid" in td:
                        info.pid = int(td["pid"])
                        info.has_pid = True
                    if "tid" in td:
                        info.tid = int(td["tid"])
                        info.has_tid = True
                    if "process_name" in td:
                        info.process_name = td["process_name"]
                    if "thread_name" in td:
                        info.thread_name = td["thread_name"]
            elif dkind == "te":
                te = pkt["data"]
                ts_ns = seq.last_timestamp_ns
                if "timestamp" in pkt:
                    ts_ns = int(pkt["timestamp"])
                    if ts_ns > _I64_MAX:
                        ts_ns -= 1 << 64
                elif "ts_abs_us" in te:
                    ts_ns = int(te["ts_abs_us"]) * 1000
                elif "ts_delta_us" in te:
                    ts_ns = (
                        seq.last_timestamp_ns + int(te["ts_delta_us"]) * 1000
                    )
                seq.last_timestamp_ns = ts_ns

                track_uuid = int(te.get("track_uuid", seq.default_track_uuid))
                ename = ""
                if "name" in te:
                    ename = te["name"]
                elif "name_iid" in te:
                    ename = seq.event_names.get(int(te["name_iid"]), "")
                elif "legacy" in te and "name_iid" in te["legacy"]:
                    ename = seq.event_names.get(
                        int(te["legacy"]["name_iid"]), ""
                    )

                sargs = _SliceArgs()
                for ann in te["anns"]:
                    _apply_debug_ann(ann, seq, sargs)

                ev_type = int(te.get("type", 0))
                if ev_type == 1:  # TYPE_SLICE_BEGIN
                    open_slices.setdefault(track_uuid, []).append(
                        (ename, ts_ns, sargs)
                    )
                elif ev_type == 2:  # TYPE_SLICE_END
                    stack = open_slices.get(track_uuid)
                    if stack:
                        open_name, open_start, open_args = stack.pop()
                        _merge_slice_args(open_args, sargs)
                        if ts_ns > open_start:
                            buffered.append(
                                (
                                    False,
                                    track_uuid,
                                    0,
                                    0,
                                    open_name,
                                    open_start,
                                    ts_ns,
                                    open_args,
                                )
                            )
                elif ev_type == 0 and "legacy" in te:
                    leg = te["legacy"]
                    if (
                        leg.get("phase") == 88  # 'X'
                        and leg.get("duration_us", 0) > 0
                    ):
                        end_ns = ts_ns + int(leg["duration_us"]) * 1000
                        buffered.append(
                            (
                                False,
                                track_uuid,
                                0,
                                0,
                                ename,
                                ts_ns,
                                end_ns,
                                sargs,
                            )
                        )
            elif dkind == "ce":
                ce_events, string_table = pkt["data"]
                for phase, pid, tid, nm, nm_idx, ts, dur, cargs in ce_events:
                    if nm is not None:
                        ename = nm
                    elif nm_idx is not None and 1 <= nm_idx <= len(
                        string_table
                    ):
                        ename = string_table[nm_idx - 1]
                    else:
                        ename = ""
                    sargs = _SliceArgs()
                    for carg in cargs:
                        _apply_chrome_arg(carg, string_table, sargs)
                    if phase == 77:  # 'M'
                        if ename == "process_name":
                            chrome_metas.append((False, pid, 0, sargs.arg_name))
                        elif ename == "thread_name":
                            chrome_metas.append(
                                (True, pid, tid, sargs.arg_name)
                            )
                    elif phase == 88:  # 'X'
                        dur_ns = dur * 1000
                        if dur_ns > 0:
                            start_ns = ts * 1000
                            buffered.append(
                                (
                                    True,
                                    0,
                                    pid,
                                    tid,
                                    ename,
                                    start_ns,
                                    start_ns + dur_ns,
                                    sargs,
                                )
                            )
            parse_s += time.perf_counter() - tp0
    splitter.finish()

    t_finish = time.perf_counter()

    # Resolve TrackDescriptor hierarchy.
    resolved_tracks: dict[int, tuple[bool, int, int, str, int]] = {}
    device_proc_lines: dict[int, list[str]] = {}
    for uuid, info in descriptors.items():
        line_name = info.thread_name or info.name
        stream = (
            info.tid % _STREAM_MOD
            if info.has_tid
            else (uuid if uuid <= _I64_MAX else uuid - (1 << 64)) % _STREAM_MOD
        )
        cur = uuid
        proc_uuid = uuid
        is_dev = False
        dev_ord = 0
        for _ in range(32):
            node = descriptors.get(cur)
            if node is None:
                break
            candidate = node.process_name or node.name
            parsed_ord = _parse_device_ordinal(candidate)
            if parsed_ord is not None:
                is_dev = True
                dev_ord = parsed_ord
                proc_uuid = cur
                break
            if (
                node.has_process
                or not node.has_parent
                or node.parent_uuid == cur
            ):
                proc_uuid = cur
                break
            cur = node.parent_uuid
        resolved_tracks[uuid] = (is_dev, dev_ord, proc_uuid, line_name, stream)

    for uuid, (is_dev, _, proc_uuid, line_name, _) in resolved_tracks.items():
        if is_dev and uuid != proc_uuid and line_name:
            device_proc_lines.setdefault(proc_uuid, []).append(line_name)
    track_prefix_by_proc = {
        pu: _select_device_line_prefix(lnames)
        for pu, lnames in device_proc_lines.items()
    }

    # Resolve legacy ChromeEventBundle metadata.
    chrome_proc_names: dict[int, str] = {}
    chrome_thread_names: dict[tuple[int, int], str] = {}
    chrome_pid_threads: dict[int, list[tuple[int, int]]] = {}
    for is_th, pid, tid, mname in chrome_metas:
        if not is_th:
            chrome_proc_names[pid] = mname
        else:
            pt = (pid, tid)
            if pt not in chrome_thread_names:
                chrome_pid_threads.setdefault(pid, []).append(pt)
            chrome_thread_names[pt] = mname

    chrome_devices: dict[int, int] = {}
    chrome_prefixes: dict[int, str] = {}
    for pid, pname in chrome_proc_names.items():
        ord_val = _parse_device_ordinal(pname)
        if ord_val is not None:
            chrome_devices[pid] = ord_val
            chrome_prefixes[pid] = _select_device_line_prefix(
                [
                    chrome_thread_names[pt]
                    for pt in chrome_pid_threads.get(pid, ())
                ]
            )

    builder = _JaxEventBuilder("pftrace")
    host_thread_ids: dict[tuple[int, int, int], int] = {}

    for (
        is_chrome,
        track_uuid,
        cpid,
        ctid,
        ename,
        start_ns,
        end_ns,
        ev_args,
    ) in buffered:
        is_on_device = False
        device_ord = ev_args.device_ordinal
        line_allowed = True
        if not is_chrome:
            hkey = (0, track_uuid, 0)
            signed_uuid = (
                track_uuid if track_uuid <= _I64_MAX else track_uuid - (1 << 64)
            )
            stream = signed_uuid % _STREAM_MOD
            rt = resolved_tracks.get(track_uuid)
            if rt is not None:
                is_on_device, r_ord, proc_key, line_name, stream = rt
                if is_on_device:
                    device_ord = r_ord
                    prefix = track_prefix_by_proc.get(proc_key, "")
                    if prefix:
                        line_allowed = line_name.startswith(prefix)
        else:
            hkey = (1, cpid, ctid)
            stream = ctid % _STREAM_MOD
            c_ord = chrome_devices.get(cpid)
            if c_ord is not None:
                is_on_device = True
                device_ord = c_ord
                prefix = chrome_prefixes[cpid]
                if prefix:
                    tname = chrome_thread_names.get((cpid, ctid), "")
                    line_allowed = tname.startswith(prefix)

        if ev_args.has_step_num and not is_on_device:
            builder.add_step(ev_args.step_num, start_ns, end_ns)
            continue
        if (
            not is_on_device
            and ename.startswith(_EXECUTE_PREFIX)
            and ev_args.arg_name
        ):
            builder.add_execution(ev_args.arg_name, start_ns, end_ns)
        if not is_on_device and not ev_args.has_hlo_op:
            if ev_args.correlation_id >= 0:
                htid = host_thread_ids.get(hkey)
                if htid is None:
                    htid = len(host_thread_ids)
                    host_thread_ids[hkey] = htid
                builder.add_api_call(
                    ename, start_ns, end_ns, htid, ev_args.correlation_id
                )
            continue
        if is_on_device and not line_allowed:
            continue
        mod = ev_args.hlo_module or ev_args.module
        details = ev_args.memcpy_details or ev_args.memset_details
        builder.add_op(
            ename,
            ev_args.arg_name,
            ev_args.tf_op,
            ev_args.hlo_op,
            mod,
            details,
            start_ns,
            end_ns,
            stream,
            device_ord,
            ev_args.correlation_id,
        )

    finish_s = time.perf_counter() - t_finish
    return builder.finish(
        {
            "read": read_s,
            "split": parse_s,
            "submit_wait": 0.0,
            "finish": finish_s,
        }
    )


def read_jax(
    path: str,
    format: str = "auto",
    threads: int = 0,
    chunk_bytes: int = 32 << 20,
    block_bytes: int = 8 << 20,
) -> dict[str, Any]:
    """Reads a JAX/XProf trace into dictionary-coded NumPy columns.

    Args:
        path: Path to a Chrome JSON, XPlane protobuf, or Perfetto protobuf file.
        format: ``"auto"``, ``"json"``, ``"xplane"``, or ``"pftrace"``.
        threads: Worker threads (0 = all usable CPUs).
        chunk_bytes: Target JSON chunk size (>= 64).
        block_bytes: Streaming read block size (>= 1).

    Returns:
        Dictionary matching CTA's JAX column layout.

    Raises:
        ValueError: On malformed input, unknown format, or invalid arguments.
        RuntimeError: When the file cannot be opened or read.
    """
    if threads < 0:
        raise ValueError("threads must be >= 0")
    if block_bytes < 1:
        raise ValueError("block_bytes must be at least 1")
    if chunk_bytes < 64:
        raise ValueError("chunk_bytes must be at least 64")
    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads

    resolved = _resolve_format(path, format)
    if resolved == "json":
        return _read_jax_json(path, workers, chunk_bytes, block_bytes)
    if resolved == "xplane":
        return _read_jax_xplane(path, workers)
    return _read_jax_pftrace(path)
