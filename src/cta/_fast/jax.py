"""High-performance JAX/XProf reader for Chrome JSON, XPlane, and Perfetto.

Supports ``.trace.json[.gz]``, ``perfetto_trace.json.gz``, ``.xplane.pb[.gz]``,
and ``.pftrace[.gz]`` / ``.perfetto-trace[.gz]`` using pure-C ``nogil`` Cython
JSON and protobuf decoders across worker threads with vectorized NumPy merging.
"""

from __future__ import annotations

from concurrent import futures
import dataclasses
import functools
import os
import re
import time
from typing import Any

import numpy as np

from cta._fast import _jax_proto
from cta._fast import _json_events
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


def _cat(parts: list[np.ndarray], dtype: Any) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=dtype)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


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


@functools.lru_cache(maxsize=8192)
def _is_comm_str(text: str) -> bool:
    return bool(text and _COMM_RE.search(text))


@functools.lru_cache(maxsize=8192)
def _is_copy_str(text: str) -> bool:
    return bool(text and _COPY_RE.search(text))


@functools.lru_cache(maxsize=8192)
def _classify_op(name: str, hlo_op_raw: str) -> int:
    if _is_comm_str(name) or (hlo_op_raw and _is_comm_str(hlo_op_raw)):
        return 1
    if _is_copy_str(name):
        return 2
    return 0


@functools.lru_cache(maxsize=8192)
def _parse_transfer_bytes(details: str) -> int:
    if not details:
        return 0
    match = _BYTES_RE.search(details)
    if match is None:
        return 0
    val = _parse_nonneg_digits(match.group(1))
    return 0 if val is None else val


@functools.lru_cache(maxsize=8192)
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


def _tag_as_int(tag: tuple[int, int | str]) -> int:
    kind, val = tag
    if kind == 1:
        return int(val)
    if kind == 2:
        parsed = _parse_signed_digits(str(val))
        return 0 if parsed is None else parsed
    return 0


def _build_derived_op_columns(
    strings: list[str],
    name_map: dict[str, int],
    names: list[str],
    op_name: np.ndarray,
    op_arg_name: np.ndarray,
    op_tf_op: np.ndarray,
    op_hlo_op: np.ndarray,
    op_mod: np.ndarray,
    op_det: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Derives interned op columns, category and bytes via per-unique tables.

    Preserves deterministic first-seen string interning order matching
    ``_JaxEventBuilder.add_op`` (name, scope, scope_path, hlo_op, module).
    """
    n = len(op_name)
    if n == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        return (
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int64),
        )

    # Precompute per-unique-string flags & transfer bytes once (O(K), not O(N)).
    k = len(strings)
    comm_lut = np.fromiter(
        (_is_comm_str(s) for s in strings), dtype=np.uint8, count=k
    )
    copy_lut = np.fromiter(
        (_is_copy_str(s) for s in strings), dtype=np.uint8, count=k
    )
    bytes_lut = np.fromiter(
        (_parse_transfer_bytes(s) for s in strings), dtype=np.int64, count=k
    )

    is_comm = (comm_lut[op_name] | comm_lut[op_hlo_op]).astype(bool)
    is_copy = copy_lut[op_name].astype(bool)
    op_category = np.where(is_comm, 1, np.where(is_copy, 2, 0)).astype(np.int8)
    op_bytes = bytes_lut[op_det]

    # Map unique (arg_name, tf_op, mod) triples to (scope_str, scope_path_str).
    scope_cache: dict[tuple[int, int, int], tuple[str, str]] = {}

    def intern(text: str) -> int:
        code = name_map.get(text)
        if code is None:
            code = len(names)
            name_map[text] = code
            names.append(text)
        return code

    # Fast path when all strings are already mapped identically in one chunk:
    # intern in exact event order (name, scope, scope_path, hlo_op, module)
    # so `names` table order is 100% deterministic across chunk boundaries.
    out_name = np.empty(n, dtype=np.int32)
    out_scope = np.empty(n, dtype=np.int32)
    out_spath = np.empty(n, dtype=np.int32)
    out_hlo = np.empty(n, dtype=np.int32)
    out_mod = np.empty(n, dtype=np.int32)

    s_remap: dict[int, int] = {}
    scope_codes: dict[tuple[int, int, int], tuple[int, int]] = {}

    def map_s(idx: int) -> int:
        c = s_remap.get(idx)
        if c is None:
            c = intern(strings[idx])
            s_remap[idx] = c
        return c

    nm_l = op_name.tolist()
    an_l = op_arg_name.tolist()
    tf_l = op_tf_op.tolist()
    ho_l = op_hlo_op.tolist()
    md_l = op_mod.tolist()

    out_name_l = [0] * n
    out_scope_l = [0] * n
    out_spath_l = [0] * n
    out_hlo_l = [0] * n
    out_mod_l = [0] * n

    for i in range(n):
        out_name_l[i] = map_s(nm_l[i])
        skey = (an_l[i], tf_l[i], md_l[i])
        sc = scope_codes.get(skey)
        if sc is None:
            s_pair = scope_cache.get(skey)
            if s_pair is None:
                s_pair = _compute_scope(
                    strings[skey[0]], strings[skey[1]], strings[skey[2]]
                )
                scope_cache[skey] = s_pair
            sc = (intern(s_pair[0]), intern(s_pair[1]))
            scope_codes[skey] = sc
        out_scope_l[i] = sc[0]
        out_spath_l[i] = sc[1]
        out_hlo_l[i] = map_s(ho_l[i])
        out_mod_l[i] = map_s(md_l[i])

    out_name[:] = out_name_l
    out_scope[:] = out_scope_l
    out_spath[:] = out_spath_l
    out_hlo[:] = out_hlo_l
    out_mod[:] = out_mod_l
    return (
        out_name,
        out_scope,
        out_spath,
        out_hlo,
        out_mod,
        op_category,
        op_bytes,
    )


class _JaxEventBuilder:
    """Column builder used by Perfetto reader."""

    __slots__ = (
        "fmt",
        "name_map",
        "names",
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
        rc_corr = np.asarray(self.rcall_correlation, dtype=np.int64)
        rc_start = np.asarray(self.rcall_start, dtype=np.int64)
        op_corr = np.asarray(self.op_correlation, dtype=np.int64)
        op_launch_ns = _json_events.resolve_launches_first(
            rc_corr, rc_start, op_corr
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
            "op_correlation": op_corr,
            "op_launch_ns": op_launch_ns,
            "step_id": np.asarray(self.step_id, dtype=np.int64),
            "step_start": np.asarray(self.step_start, dtype=np.int64),
            "step_end": np.asarray(self.step_end, dtype=np.int64),
            "exec_module": np.asarray(self.exec_module, dtype=np.int32),
            "exec_start": np.asarray(self.exec_start, dtype=np.int64),
            "exec_end": np.asarray(self.exec_end, dtype=np.int64),
            "rcall_name": np.asarray(self.rcall_name, dtype=np.int32),
            "rcall_start": rc_start,
            "rcall_end": np.asarray(self.rcall_end, dtype=np.int64),
            "rcall_thread": np.asarray(self.rcall_thread, dtype=np.int64),
            "rcall_correlation": rc_corr,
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
# 1. Chrome-trace JSON reader (nogil Cython chunk parser).


def _read_jax_json(
    path: str, threads: int, chunk_bytes: int, block_bytes: int
) -> dict[str, Any]:
    splitter = _json_split.JsonSplitter(
        chunk_bytes, capture_distributed_info=False
    )
    read_s = 0.0
    split_s = 0.0
    wait_s = 0.0
    pending: list[futures.Future[dict[str, Any]]] = []
    chunks: list[dict[str, Any]] = []
    parse_chunk = _json_events.parse_jax_json_chunk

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
                    pending.append(pool.submit(parse_chunk, chunk))
                    wait_s += time.perf_counter() - t_sub
                else:
                    chunks.append(parse_chunk(chunk))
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
    for ch in chunks:
        if not len(ch["m_is_thread"]):
            continue
        c_strs: list[str] = ch["strings"]
        c_ths = ch["threads"]
        for is_th, th_i, nm_i in zip(
            ch["m_is_thread"].tolist(),
            ch["m_thread"].tolist(),
            ch["m_name"].tolist(),
            strict=True,
        ):
            pid_tag, tid_tag = c_ths[th_i]
            mname = c_strs[nm_i]
            if not is_th:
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

    # Pass 2: vectorized per-chunk dispatch into flat output arrays.
    name_map: dict[str, int] = {}
    names: list[str] = []
    host_thread_ids: dict[tuple[Any, Any], int] = {}

    def intern(text: str) -> int:
        code = name_map.get(text)
        if code is None:
            code = len(names)
            name_map[text] = code
            names.append(text)
        return code

    op_name_p: list[np.ndarray] = []
    op_scope_p: list[np.ndarray] = []
    op_spath_p: list[np.ndarray] = []
    op_hlo_p: list[np.ndarray] = []
    op_mod_p: list[np.ndarray] = []
    op_cat_p: list[np.ndarray] = []
    op_start_p: list[np.ndarray] = []
    op_end_p: list[np.ndarray] = []
    op_bytes_p: list[np.ndarray] = []
    op_stream_p: list[np.ndarray] = []
    op_dev_p: list[np.ndarray] = []
    op_corr_p: list[np.ndarray] = []

    step_id_p: list[np.ndarray] = []
    step_start_p: list[np.ndarray] = []
    step_end_p: list[np.ndarray] = []

    exec_mod_p: list[np.ndarray] = []
    exec_start_p: list[np.ndarray] = []
    exec_end_p: list[np.ndarray] = []

    rc_name_p: list[np.ndarray] = []
    rc_start_p: list[np.ndarray] = []
    rc_end_p: list[np.ndarray] = []
    rc_thread_p: list[np.ndarray] = []
    rc_corr_p: list[np.ndarray] = []

    for ch in chunks:
        n_ev = len(ch["e_name"])
        if n_ev == 0:
            continue
        c_strs = ch["strings"]
        c_ths = ch["threads"]
        n_th = len(c_ths)

        th_is_dev = np.zeros(n_th, dtype=np.bool_)
        th_allowed = np.ones(n_th, dtype=np.bool_)
        th_dev_ord = np.zeros(n_th, dtype=np.int64)
        th_stream = np.zeros(n_th, dtype=np.int64)
        for ti, (pid_tag, tid_tag) in enumerate(c_ths):
            th_stream[ti] = _tag_as_int(tid_tag) % _STREAM_MOD
            dev_ord = devices_by_pid.get(pid_tag)
            if dev_ord is not None:
                th_is_dev[ti] = True
                th_dev_ord[ti] = dev_ord
                prefix = line_prefix_by_pid[pid_tag]
                if prefix and not thread_names.get(
                    (pid_tag, tid_tag), ""
                ).startswith(prefix):
                    th_allowed[ti] = False

        e_th = ch["e_thread"]
        e_flags = ch["e_flags"]
        e_name = ch["e_name"]
        e_start = ch["e_start"]
        e_end = ch["e_end"]
        e_step_num = ch["e_step_num"]
        e_corr = ch["e_corr_id"]
        e_dev_ord = ch["e_dev_ord"]
        e_arg = ch["e_arg_name"]
        e_tf = ch["e_tf_op"]
        e_hlo = ch["e_hlo_op"]
        e_mod = ch["e_module"]
        e_det = ch["e_details"]

        is_dev = th_is_dev[e_th]
        allowed = th_allowed[e_th]
        has_step = (e_flags & 1) != 0
        has_hlo = (e_flags & 2) != 0
        has_args = (e_flags & 4) != 0

        # 1. Steps: non-device with step_num.
        step_mask = (~is_dev) & has_step
        if np.any(step_mask):
            step_id_p.append(e_step_num[step_mask])
            step_start_p.append(e_start[step_mask])
            step_end_p.append(e_end[step_mask])

        # 2. Check if any host events need exec/api_call interleaving.
        exec_str_lut = np.fromiter(
            (s.startswith(_EXECUTE_PREFIX) for s in c_strs),
            dtype=np.bool_,
            count=len(c_strs),
        )
        host_active = (~is_dev) & has_args & (~has_step)
        exec_mask = host_active & exec_str_lut[e_name] & (e_arg != 0)
        rc_mask = host_active & (~has_hlo) & (e_corr >= 0)
        op_mask = (is_dev & allowed) | (host_active & has_hlo)

        has_exec = bool(np.any(exec_mask))
        has_rc = bool(np.any(rc_mask))
        has_op = bool(np.any(op_mask))

        # Fast vectorized path when only ops (or no interleaved host/op events).
        if has_op and not has_exec and not has_rc:
            if np.all(op_mask):
                o_nm, o_an, o_tf, o_ho, o_md, o_dt = (
                    e_name,
                    e_arg,
                    e_tf,
                    e_hlo,
                    e_mod,
                    e_det,
                )
                o_st, o_en, o_co = e_start, e_end, e_corr
                o_str = th_stream[e_th]
                o_dev = np.where(is_dev, th_dev_ord[e_th], e_dev_ord)
            else:
                o_nm = e_name[op_mask]
                o_an = e_arg[op_mask]
                o_tf = e_tf[op_mask]
                o_ho = e_hlo[op_mask]
                o_md = e_mod[op_mask]
                o_dt = e_det[op_mask]
                o_st = e_start[op_mask]
                o_en = e_end[op_mask]
                o_co = e_corr[op_mask]
                o_th = e_th[op_mask]
                o_str = th_stream[o_th]
                o_dev = np.where(
                    is_dev[op_mask], th_dev_ord[o_th], e_dev_ord[op_mask]
                )
            gn, gs, gsp, gh, gm, gc, gb = _build_derived_op_columns(
                c_strs, name_map, names, o_nm, o_an, o_tf, o_ho, o_md, o_dt
            )
            op_name_p.append(gn)
            op_scope_p.append(gs)
            op_spath_p.append(gsp)
            op_hlo_p.append(gh)
            op_mod_p.append(gm)
            op_cat_p.append(gc)
            op_start_p.append(o_st)
            op_end_p.append(o_en)
            op_bytes_p.append(gb)
            op_stream_p.append(o_str)
            op_dev_p.append(o_dev)
            op_corr_p.append(o_co)
            continue

        # General interleaved path (only touches active rows via flatnonzero).
        active_idx = np.flatnonzero(exec_mask | rc_mask | op_mask)
        if len(active_idx) == 0:
            continue
        em_l: list[int] = []
        es_l: list[int] = []
        ee_l: list[int] = []
        rn_l: list[int] = []
        rs_l: list[int] = []
        re_l: list[int] = []
        rt_l: list[int] = []
        rc_l: list[int] = []
        on_l: list[int] = []
        os_l: list[int] = []
        osp_l: list[int] = []
        oh_l: list[int] = []
        om_l: list[int] = []
        oc_l: list[int] = []
        ost_l: list[int] = []
        oen_l: list[int] = []
        ob_l: list[int] = []
        ostr_l: list[int] = []
        odv_l: list[int] = []
        oco_l: list[int] = []

        for idx in active_idx.tolist():
            st = int(e_start[idx])
            en = int(e_end[idx])
            if exec_mask[idx]:
                em_l.append(intern(c_strs[int(e_arg[idx])]))
                es_l.append(st)
                ee_l.append(en)
            if rc_mask[idx]:
                pt = c_ths[int(e_th[idx])]
                htid = host_thread_ids.get(pt)
                if htid is None:
                    htid = len(host_thread_ids)
                    host_thread_ids[pt] = htid
                rn_l.append(intern(c_strs[int(e_name[idx])]))
                rs_l.append(st)
                re_l.append(en)
                rt_l.append(htid)
                rc_l.append(int(e_corr[idx]))
            elif op_mask[idx]:
                nm = c_strs[int(e_name[idx])]
                an = c_strs[int(e_arg[idx])]
                tf = c_strs[int(e_tf[idx])]
                ho = c_strs[int(e_hlo[idx])]
                md = c_strs[int(e_mod[idx])]
                dt = c_strs[int(e_det[idx])]
                sc, sp = _compute_scope(an, tf, md)
                on_l.append(intern(nm))
                os_l.append(intern(sc))
                osp_l.append(intern(sp))
                oh_l.append(intern(ho))
                om_l.append(intern(md))
                oc_l.append(_classify_op(nm, ho))
                ost_l.append(st)
                oen_l.append(en)
                ob_l.append(_parse_transfer_bytes(dt))
                ti = int(e_th[idx])
                ostr_l.append(int(th_stream[ti]))
                odv_l.append(
                    int(th_dev_ord[ti]) if is_dev[idx] else int(e_dev_ord[idx])
                )
                oco_l.append(int(e_corr[idx]))

        if em_l:
            exec_mod_p.append(np.asarray(em_l, dtype=np.int32))
            exec_start_p.append(np.asarray(es_l, dtype=np.int64))
            exec_end_p.append(np.asarray(ee_l, dtype=np.int64))
        if rn_l:
            rc_name_p.append(np.asarray(rn_l, dtype=np.int32))
            rc_start_p.append(np.asarray(rs_l, dtype=np.int64))
            rc_end_p.append(np.asarray(re_l, dtype=np.int64))
            rc_thread_p.append(np.asarray(rt_l, dtype=np.int64))
            rc_corr_p.append(np.asarray(rc_l, dtype=np.int64))
        if on_l:
            op_name_p.append(np.asarray(on_l, dtype=np.int32))
            op_scope_p.append(np.asarray(os_l, dtype=np.int32))
            op_spath_p.append(np.asarray(osp_l, dtype=np.int32))
            op_hlo_p.append(np.asarray(oh_l, dtype=np.int32))
            op_mod_p.append(np.asarray(om_l, dtype=np.int32))
            op_cat_p.append(np.asarray(oc_l, dtype=np.int8))
            op_start_p.append(np.asarray(ost_l, dtype=np.int64))
            op_end_p.append(np.asarray(oen_l, dtype=np.int64))
            op_bytes_p.append(np.asarray(ob_l, dtype=np.int64))
            op_stream_p.append(np.asarray(ostr_l, dtype=np.int64))
            op_dev_p.append(np.asarray(odv_l, dtype=np.int64))
            op_corr_p.append(np.asarray(oco_l, dtype=np.int64))

    rc_start_all = _cat(rc_start_p, np.int64)
    rc_corr_all = _cat(rc_corr_p, np.int64)
    op_corr_all = _cat(op_corr_p, np.int64)
    op_launch_ns = _json_events.resolve_launches_first(
        rc_corr_all, rc_start_all, op_corr_all
    )
    finish_s = time.perf_counter() - t_finish
    return {
        "format": "json",
        "names": names,
        "op_name": _cat(op_name_p, np.int32),
        "op_scope": _cat(op_scope_p, np.int32),
        "op_scope_path": _cat(op_spath_p, np.int32),
        "op_hlo_op": _cat(op_hlo_p, np.int32),
        "op_hlo_module": _cat(op_mod_p, np.int32),
        "op_category": _cat(op_cat_p, np.int8),
        "op_start": _cat(op_start_p, np.int64),
        "op_end": _cat(op_end_p, np.int64),
        "op_bytes": _cat(op_bytes_p, np.int64),
        "op_stream": _cat(op_stream_p, np.int64),
        "op_device": _cat(op_dev_p, np.int64),
        "op_correlation": op_corr_all,
        "op_launch_ns": op_launch_ns,
        "step_id": _cat(step_id_p, np.int64),
        "step_start": _cat(step_start_p, np.int64),
        "step_end": _cat(step_end_p, np.int64),
        "exec_module": _cat(exec_mod_p, np.int32),
        "exec_start": _cat(exec_start_p, np.int64),
        "exec_end": _cat(exec_end_p, np.int64),
        "rcall_name": _cat(rc_name_p, np.int32),
        "rcall_start": rc_start_all,
        "rcall_end": _cat(rc_end_p, np.int64),
        "rcall_thread": _cat(rc_thread_p, np.int64),
        "rcall_correlation": rc_corr_all,
        "timing": {
            "read": read_s,
            "split": max(0.0, split_s),
            "submit_wait": wait_s,
            "finish": finish_s,
        },
    }


# ---------------------------------------------------------------------------
# 2. XPlane protobuf reader (two-pass nogil Cython per plane).


def _read_jax_xplane(path: str, threads: int) -> dict[str, Any]:
    splitter = _jax_proto.ProtoFrameSplitter(1)
    read_s = 0.0
    split_s = 0.0
    wait_s = 0.0
    pending: list[futures.Future[dict[str, Any] | None]] = []
    planes: list[dict[str, Any] | None] = []
    parse_plane = _jax_proto.parse_xplane_fast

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
                    pending.append(pool.submit(parse_plane, payload))
                    wait_s += time.perf_counter() - t_sub
                else:
                    planes.append(parse_plane(payload))
        splitter.finish()
        t_finish = time.perf_counter()
        if pool is not None:
            planes = [fut.result() for fut in pending]
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    name_map: dict[str, int] = {}
    names: list[str] = []

    def intern(text: str) -> int:
        code = name_map.get(text)
        if code is None:
            code = len(names)
            name_map[text] = code
            names.append(text)
        return code

    op_name_p: list[np.ndarray] = []
    op_scope_p: list[np.ndarray] = []
    op_spath_p: list[np.ndarray] = []
    op_hlo_p: list[np.ndarray] = []
    op_mod_p: list[np.ndarray] = []
    op_cat_p: list[np.ndarray] = []
    op_start_p: list[np.ndarray] = []
    op_end_p: list[np.ndarray] = []
    op_bytes_p: list[np.ndarray] = []
    op_stream_p: list[np.ndarray] = []
    op_dev_p: list[np.ndarray] = []
    op_corr_p: list[np.ndarray] = []

    step_id_p: list[np.ndarray] = []
    step_start_p: list[np.ndarray] = []
    step_end_p: list[np.ndarray] = []

    exec_mod_p: list[np.ndarray] = []
    exec_start_p: list[np.ndarray] = []
    exec_end_p: list[np.ndarray] = []

    rc_name_p: list[np.ndarray] = []
    rc_start_p: list[np.ndarray] = []
    rc_end_p: list[np.ndarray] = []
    rc_thread_p: list[np.ndarray] = []
    rc_corr_p: list[np.ndarray] = []

    next_thread_id = 0
    for pln in planes:
        if pln is None:
            continue
        p_strs: list[str] = pln["strings"]

        if len(pln["s_id"]):
            step_id_p.append(pln["s_id"])
            step_start_p.append(pln["s_start"])
            step_end_p.append(pln["s_end"])

        if len(pln["ex_mod"]):
            exec_mod_p.append(
                np.asarray(
                    [intern(p_strs[i]) for i in pln["ex_mod"].tolist()],
                    dtype=np.int32,
                )
            )
            exec_start_p.append(pln["ex_start"])
            exec_end_p.append(pln["ex_end"])

        if len(pln["rc_name"]):
            line_thread_map: dict[int, int] = {}
            th_out: list[int] = []
            for lid in pln["rc_thread"].tolist():
                tid = line_thread_map.get(lid)
                if tid is None:
                    tid = next_thread_id
                    next_thread_id += 1
                    line_thread_map[lid] = tid
                th_out.append(tid)
            rc_name_p.append(
                np.asarray(
                    [intern(p_strs[i]) for i in pln["rc_name"].tolist()],
                    dtype=np.int32,
                )
            )
            rc_start_p.append(pln["rc_start"])
            rc_end_p.append(pln["rc_end"])
            rc_thread_p.append(np.asarray(th_out, dtype=np.int64))
            rc_corr_p.append(pln["rc_corr"])

        if len(pln["op_name"]):
            gn, gs, gsp, gh, gm, gc, gb = _build_derived_op_columns(
                p_strs,
                name_map,
                names,
                pln["op_name"],
                pln["op_arg_name"],
                pln["op_tf_op"],
                pln["op_hlo_op"],
                pln["op_mod"],
                pln["op_det"],
            )
            op_name_p.append(gn)
            op_scope_p.append(gs)
            op_spath_p.append(gsp)
            op_hlo_p.append(gh)
            op_mod_p.append(gm)
            op_cat_p.append(gc)
            op_start_p.append(pln["op_start"])
            op_end_p.append(pln["op_end"])
            op_bytes_p.append(gb)
            op_stream_p.append(pln["op_stream"])
            op_dev_p.append(pln["op_dev"])
            op_corr_p.append(pln["op_corr"])

    rc_start_all = _cat(rc_start_p, np.int64)
    rc_corr_all = _cat(rc_corr_p, np.int64)
    op_corr_all = _cat(op_corr_p, np.int64)
    op_launch_ns = _json_events.resolve_launches_first(
        rc_corr_all, rc_start_all, op_corr_all
    )
    finish_s = time.perf_counter() - t_finish
    return {
        "format": "xplane",
        "names": names,
        "op_name": _cat(op_name_p, np.int32),
        "op_scope": _cat(op_scope_p, np.int32),
        "op_scope_path": _cat(op_spath_p, np.int32),
        "op_hlo_op": _cat(op_hlo_p, np.int32),
        "op_hlo_module": _cat(op_mod_p, np.int32),
        "op_category": _cat(op_cat_p, np.int8),
        "op_start": _cat(op_start_p, np.int64),
        "op_end": _cat(op_end_p, np.int64),
        "op_bytes": _cat(op_bytes_p, np.int64),
        "op_stream": _cat(op_stream_p, np.int64),
        "op_device": _cat(op_dev_p, np.int64),
        "op_correlation": op_corr_all,
        "op_launch_ns": op_launch_ns,
        "step_id": _cat(step_id_p, np.int64),
        "step_start": _cat(step_start_p, np.int64),
        "step_end": _cat(step_end_p, np.int64),
        "exec_module": _cat(exec_mod_p, np.int32),
        "exec_start": _cat(exec_start_p, np.int64),
        "exec_end": _cat(exec_end_p, np.int64),
        "rcall_name": _cat(rc_name_p, np.int32),
        "rcall_start": rc_start_all,
        "rcall_end": _cat(rc_end_p, np.int64),
        "rcall_thread": _cat(rc_thread_p, np.int64),
        "rcall_correlation": rc_corr_all,
        "timing": {
            "read": read_s,
            "split": max(0.0, split_s),
            "submit_wait": wait_s,
            "finish": finish_s,
        },
    }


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
    if vkind in (5, 6):
        _apply_kv_str(key, str(val_obj), out)
    elif vkind == 7:
        s = seq.annotation_strings.get(int(val_obj))
        if s is not None:
            _apply_kv_str(key, s, out)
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
    decode_pkt = _jax_proto.decode_perfetto_packet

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
        tp0 = time.perf_counter()
        for payload in frames:
            pkt = decode_pkt(payload)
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
                if ev_type == 1:
                    open_slices.setdefault(track_uuid, []).append(
                        (ename, ts_ns, sargs)
                    )
                elif ev_type == 2:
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
                    if leg.get("phase") == 88 and leg.get("duration_us", 0) > 0:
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
                    if phase == 77:
                        if ename == "process_name":
                            chrome_metas.append((False, pid, 0, sargs.arg_name))
                        elif ename == "thread_name":
                            chrome_metas.append(
                                (True, pid, tid, sargs.arg_name)
                            )
                    elif phase == 88:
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
    """Reads a JAX/XProf trace (Chrome JSON, XPlane, or Perfetto)."""
    if threads < 0:
        raise ValueError("threads must be >= 0")
    if block_bytes < 1:
        raise ValueError("block_bytes must be at least 1")
    if chunk_bytes < 64:
        raise ValueError("chunk_bytes must be at least 64")
    workers = max(1, os.cpu_count() or 1) if threads == 0 else threads
    fmt = _resolve_format(path, format)
    if fmt == "json":
        return _read_jax_json(path, workers, chunk_bytes, block_bytes)
    if fmt == "xplane":
        return _read_jax_xplane(path, workers)
    return _read_jax_pftrace(path)
