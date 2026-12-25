"""Pure-Python JAX/XProf JSON, XPlane protobuf and Perfetto fixture writers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import json
import pathlib
from typing import Any

from tests._fixtures import pb


@dataclasses.dataclass(slots=True)
class _SynthArg:
    key: str
    str_val: str
    int_val: int = 0
    is_int: bool = False


@dataclasses.dataclass(slots=True)
class _SynthEvent:
    pid: int
    tid: int
    name: str
    start_us: int
    dur_us: int
    args: list[_SynthArg]


def _str_arg(key: str, value: str) -> _SynthArg:
    return _SynthArg(key=key, str_val=value, is_int=False)


def _int_arg(key: str, value: int) -> _SynthArg:
    return _SynthArg(key=key, str_val=str(value), int_val=value, is_int=True)


def _build_workload(
    steps: int, devices: int, gemm_us: float, comm_us: float, annotated: bool
) -> tuple[int, list[_SynthEvent]]:
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if devices < 1:
        raise ValueError("devices must be >= 1")
    if gemm_us <= 0.0 or comm_us <= 0.0:
        raise ValueError("gemm_us and comm_us must be > 0")

    gemm = max(1, round(gemm_us))
    comm = max(1, round(comm_us))
    step_period = max(1000, gemm + comm + 300)
    events: list[_SynthEvent] = []
    corr = 1

    c = corr
    corr += 1
    events.append(
        _SynthEvent(
            1, 2, "cuLaunchKernel", 5, 3, [_int_arg("correlation_id", c)]
        )
    )
    events.append(
        _SynthEvent(
            10,
            7,
            "autotune.0",
            10,
            12,
            [
                _str_arg("hlo_op", "autotune.0"),
                _str_arg("hlo_module", "jit_warmup"),
                _int_arg("correlation_id", c),
            ],
        )
    )

    for step in range(steps):
        t0 = 1000 + step * step_period
        step_dur = gemm + comm + 200
        if annotated:
            events.append(
                _SynthEvent(
                    1, 1, "train", t0, step_dur, [_int_arg("step_num", step)]
                )
            )
        events.append(
            _SynthEvent(
                1,
                1,
                "CommonPjRtLoadedExecutable::Execute (jit_train_step)",
                t0 + 5,
                25,
                [
                    _str_arg("name", "jit_train_step"),
                    _int_arg("run_id", step),
                ],
            )
        )
        for d in range(devices):
            dev_pid = 10 + d
            d_off = d * 2

            c = corr
            corr += 1
            events.append(
                _SynthEvent(
                    1,
                    2,
                    "cuLaunchKernel",
                    t0 + 10 + d_off,
                    4,
                    [_int_arg("correlation_id", c)],
                )
            )
            events.append(
                _SynthEvent(
                    dev_pid,
                    7,
                    "gemm_fusion_dot.1",
                    t0 + 20,
                    gemm,
                    [
                        _str_arg("hlo_op", "dot.1"),
                        _str_arg("hlo_module", "jit_train_step"),
                        _str_arg("name", "jit(train_step)/jvp()/dot_general"),
                        _int_arg("correlation_id", c),
                    ],
                )
            )
            events.append(
                _SynthEvent(
                    dev_pid,
                    8,
                    "dot.1",
                    t0 + 20,
                    gemm,
                    [
                        _str_arg("hlo_op", "dot.1"),
                        _str_arg("hlo_module", "jit_train_step"),
                        _str_arg("tf_op", "jit(train_step)/jvp()/dot_general"),
                        _int_arg("correlation_id", c),
                    ],
                )
            )

            c = corr
            corr += 1
            events.append(
                _SynthEvent(
                    1,
                    2,
                    "cuLaunchKernel",
                    t0 + 16 + d_off,
                    4,
                    [_int_arg("correlation_id", c)],
                )
            )
            events.append(
                _SynthEvent(
                    dev_pid,
                    7,
                    "ncclDevKernel_AllReduce_bf16_RING"
                    "(ncclDevKernelArgsStorage<4096ul>)",
                    t0 + 25 + gemm,
                    comm,
                    [
                        _str_arg("hlo_op", "all-reduce.2"),
                        _str_arg("hlo_module", "jit_train_step"),
                        _str_arg("name", "jit(train_step)/psum"),
                        _int_arg("correlation_id", c),
                    ],
                )
            )

            c = corr
            corr += 1
            events.append(
                _SynthEvent(
                    1,
                    2,
                    "MemcpyP2P",
                    t0 + 22 + d_off,
                    3,
                    [_int_arg("correlation_id", c)],
                )
            )
            events.append(
                _SynthEvent(
                    dev_pid,
                    7,
                    "MemcpyP2P",
                    t0 + 30 + gemm + comm,
                    15,
                    [
                        _str_arg("hlo_module", "jit_train_step"),
                        _str_arg(
                            "memcpy_details",
                            "kind_src:device kind_dst:device "
                            "size:1048576 dest:1 async:1",
                        ),
                        _int_arg("correlation_id", c),
                    ],
                )
            )

            c = corr
            corr += 1
            events.append(
                _SynthEvent(
                    1,
                    2,
                    "Memset 3",
                    t0 + 28 + d_off,
                    2,
                    [_int_arg("correlation_id", c)],
                )
            )
            events.append(
                _SynthEvent(
                    dev_pid,
                    7,
                    "Memset 3",
                    t0 + 50 + gemm + comm,
                    4,
                    [
                        _str_arg("hlo_module", "jit_train_step"),
                        _str_arg(
                            "Memset_details",
                            "kind:device num_bytes:65536 async:1",
                        ),
                        _int_arg("correlation_id", c),
                    ],
                )
            )
    return devices, events


def write_trace(
    path: pathlib.Path,
    *,
    steps: int = 3,
    devices: int = 2,
    gemm_us: float = 180.0,
    comm_us: float = 60.0,
    annotated: bool = True,
) -> pathlib.Path:
    """Writes a synthetic JAX/XProf Chrome trace JSON (plain or ``.gz``)."""
    n_dev, events = _build_workload(steps, devices, gemm_us, comm_us, annotated)
    trace_events: list[dict[str, Any]] = [
        {
            "ph": "M",
            "pid": 1,
            "name": "process_name",
            "args": {"name": "/host:CPU"},
        },
        {
            "ph": "M",
            "pid": 1,
            "tid": 1,
            "name": "thread_name",
            "args": {"name": "python"},
        },
        {
            "ph": "M",
            "pid": 1,
            "tid": 2,
            "name": "thread_name",
            "args": {"name": "pjrt_async_work_runner"},
        },
    ]
    for d in range(n_dev):
        pid = 10 + d
        trace_events.extend(
            [
                {
                    "ph": "M",
                    "pid": pid,
                    "name": "process_name",
                    "args": {"name": f"/device:GPU:{d}"},
                },
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": 7,
                    "name": "thread_name",
                    "args": {"name": "Stream #7(Compute,MemcpyP2P,Memset)"},
                },
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": 8,
                    "name": "thread_name",
                    "args": {"name": "XLA Ops"},
                },
            ]
        )
    for ev in events:
        entry: dict[str, Any] = {
            "ph": "X",
            "pid": ev.pid,
            "tid": ev.tid,
            "name": ev.name,
            "ts": ev.start_us,
            "dur": ev.dur_us,
        }
        if ev.args:
            entry["args"] = {a.key: a.str_val for a in ev.args}
        trace_events.append(entry)
    payload = json.dumps(
        {"displayTimeUnit": "ns", "traceEvents": trace_events}
    ).encode("utf-8")
    return pb.write_bytes_maybe_gz(path, payload)


def _encode_map_entry(key: int, val_msg: bytes) -> bytes:
    return pb.field_varint(1, key) + pb.field_bytes(
        2, val_msg, omit_empty=False
    )


def write_xplane(
    path: pathlib.Path,
    *,
    steps: int = 3,
    devices: int = 2,
    gemm_us: float = 180.0,
    comm_us: float = 60.0,
    annotated: bool = True,
) -> pathlib.Path:
    """Writes a synthetic JAX ``XSpace`` protobuf (``.xplane.pb[.gz]``)."""
    n_dev, events = _build_workload(steps, devices, gemm_us, comm_us, annotated)

    planes: dict[int, dict[str, Any]] = {
        1: {
            "id": 1,
            "name": "/host:CPU",
            "lines": {
                1: ("python", []),
                2: ("pjrt_async_work_runner", []),
            },
            "event_ids": {},
            "stat_ids": {},
        }
    }
    for d in range(n_dev):
        planes[10 + d] = {
            "id": d,
            "name": f"/device:GPU:{d}",
            "lines": {
                7: ("Stream #7(Compute,MemcpyP2P,Memset)", []),
                8: ("XLA Ops", []),
            },
            "event_ids": {},
            "stat_ids": {},
        }

    def intern(table: dict[str, int], text: str) -> int:
        existing = table.get(text)
        if existing is not None:
            return existing
        new_id = len(table) + 1
        table[text] = new_id
        return new_id

    for ev in events:
        plane = planes[ev.pid]
        ev_id = intern(plane["event_ids"], ev.name)
        stat_msgs: list[bytes] = []
        for arg in ev.args:
            key_id = intern(plane["stat_ids"], arg.key)
            if arg.is_int:
                st = pb.field_varint(1, key_id) + pb.field_varint(
                    4, arg.int_val, omit_zero=False
                )
            else:
                ref_id = intern(plane["stat_ids"], arg.str_val)
                st = pb.field_varint(1, key_id) + pb.field_varint(
                    7, ref_id, omit_zero=False
                )
            stat_msgs.append(st)
        xev = b"".join(
            [
                pb.field_varint(1, ev_id),
                pb.field_varint(2, ev.start_us * 1_000_000, omit_zero=False),
                pb.field_varint(3, ev.dur_us * 1_000_000, omit_zero=False),
                *[pb.field_bytes(4, st, omit_empty=False) for st in stat_msgs],
            ]
        )
        plane["lines"][ev.tid][1].append(xev)

    plane_msgs: list[bytes] = []
    for pid in [1, *[10 + d for d in range(n_dev)]]:
        plane = planes[pid]
        parts = [
            pb.field_varint(1, plane["id"]),
            pb.field_str(2, plane["name"]),
        ]
        for tid, (lname, xevs) in plane["lines"].items():
            line_msg = b"".join(
                [
                    pb.field_varint(1, tid),
                    pb.field_str(2, lname),
                    pb.field_str(11, lname),
                    *[pb.field_bytes(4, xe, omit_empty=False) for xe in xevs],
                ]
            )
            parts.append(pb.field_bytes(3, line_msg, omit_empty=False))
        for name, eid in plane["event_ids"].items():
            meta = pb.field_varint(1, eid) + pb.field_str(2, name)
            parts.append(
                pb.field_bytes(
                    4, _encode_map_entry(eid, meta), omit_empty=False
                )
            )
        for name, sid in plane["stat_ids"].items():
            meta = pb.field_varint(1, sid) + pb.field_str(2, name)
            parts.append(
                pb.field_bytes(
                    5, _encode_map_entry(sid, meta), omit_empty=False
                )
            )
        plane_msgs.append(b"".join(parts))

    xspace = b"".join(
        [
            *[pb.field_bytes(1, pm, omit_empty=False) for pm in plane_msgs],
            pb.field_str(4, "synth-jax-host"),
        ]
    )
    return pb.write_bytes_maybe_gz(path, xspace)


def write_pftrace(
    path: pathlib.Path,
    *,
    steps: int = 3,
    devices: int = 2,
    gemm_us: float = 180.0,
    comm_us: float = 60.0,
    annotated: bool = True,
    legacy_chrome: bool = False,
) -> pathlib.Path:
    """Writes a synthetic Perfetto ``Trace`` protobuf (``.pftrace[.gz]``)."""
    n_dev, events = _build_workload(steps, devices, gemm_us, comm_us, annotated)
    packets: list[bytes] = []

    if legacy_chrome:
        chrome_events: list[bytes] = []

        def add_meta(pid: int, tid: int, is_thread: bool, val: str) -> None:
            arg = pb.field_str(1, "name") + pb.field_str(
                7, val, omit_empty=False
            )
            parts = [
                pb.field_str(1, "thread_name" if is_thread else "process_name"),
                pb.field_varint(3, ord("M"), omit_zero=False),
                pb.field_varint(11, pid, omit_zero=False),
                pb.field_bytes(14, arg, omit_empty=False),
            ]
            if is_thread:
                parts.append(pb.field_varint(4, tid, omit_zero=False))
            chrome_events.append(b"".join(parts))

        add_meta(1, 0, False, "/host:CPU")
        add_meta(1, 1, True, "python")
        add_meta(1, 2, True, "pjrt_async_work_runner")
        for d in range(n_dev):
            add_meta(10 + d, 0, False, f"/device:GPU:{d}")
            add_meta(10 + d, 7, True, "Stream #7(Compute,MemcpyP2P,Memset)")
            add_meta(10 + d, 8, True, "XLA Ops")
        for ev in events:
            args_enc: list[bytes] = []
            for a in ev.args:
                if a.is_int:
                    ae = pb.field_str(1, a.key) + pb.field_varint(
                        4, a.int_val, omit_zero=False
                    )
                else:
                    ae = pb.field_str(1, a.key) + pb.field_str(
                        7, a.str_val, omit_empty=False
                    )
                args_enc.append(pb.field_bytes(14, ae, omit_empty=False))
            ce = b"".join(
                [
                    pb.field_str(1, ev.name),
                    pb.field_varint(2, ev.start_us, omit_zero=False),
                    pb.field_varint(3, ord("X"), omit_zero=False),
                    pb.field_varint(4, ev.tid, omit_zero=False),
                    pb.field_varint(5, ev.dur_us, omit_zero=False),
                    pb.field_varint(11, ev.pid, omit_zero=False),
                    *args_enc,
                ]
            )
            chrome_events.append(ce)
        bundle = b"".join(
            pb.field_bytes(1, ce, omit_empty=False) for ce in chrome_events
        )
        packets.append(pb.field_bytes(5, bundle, omit_empty=False))
    else:
        seq_id = 1

        def proc_uuid(pid: int) -> int:
            return pid * 1000

        def track_uuid(pid: int, tid: int) -> int:
            return pid * 1000 + tid

        def emit_proc(pid: int, name: str) -> None:
            pd = pb.field_varint(1, pid, omit_zero=False) + pb.field_str(
                6, name
            )
            td = b"".join(
                [
                    pb.field_varint(1, proc_uuid(pid), omit_zero=False),
                    pb.field_str(2, name),
                    pb.field_bytes(3, pd, omit_empty=False),
                ]
            )
            packets.append(
                pb.field_varint(10, seq_id, omit_zero=False)
                + pb.field_bytes(60, td, omit_empty=False)
            )

        def emit_thread(pid: int, tid: int, name: str) -> None:
            th = (
                pb.field_varint(1, pid, omit_zero=False)
                + pb.field_varint(2, tid, omit_zero=False)
                + pb.field_str(5, name)
            )
            td = b"".join(
                [
                    pb.field_varint(1, track_uuid(pid, tid), omit_zero=False),
                    pb.field_varint(5, proc_uuid(pid), omit_zero=False),
                    pb.field_str(2, name),
                    pb.field_bytes(4, th, omit_empty=False),
                ]
            )
            packets.append(
                pb.field_varint(10, seq_id, omit_zero=False)
                + pb.field_bytes(60, td, omit_empty=False)
            )

        emit_proc(1, "/host:CPU")
        emit_thread(1, 1, "python")
        emit_thread(1, 2, "pjrt_async_work_runner")
        for d in range(n_dev):
            emit_proc(10 + d, f"/device:GPU:{d}")
            emit_thread(10 + d, 7, "Stream #7(Compute,MemcpyP2P,Memset)")
            emit_thread(10 + d, 8, "XLA Ops")

        ev_iids: dict[str, int] = {}
        ann_iids: dict[str, int] = {}
        str_iids: dict[str, int] = {}
        first_seq = True

        for ev in events:
            tuuid = track_uuid(ev.pid, ev.tid)
            idata_parts: list[bytes] = []

            if ev.name not in ev_iids:
                ev_iids[ev.name] = len(ev_iids) + 1
                en = pb.field_varint(1, ev_iids[ev.name]) + pb.field_str(
                    2, ev.name
                )
                idata_parts.append(pb.field_bytes(2, en, omit_empty=False))

            da_parts: list[bytes] = []
            for a in ev.args:
                if a.key not in ann_iids:
                    ann_iids[a.key] = len(ann_iids) + 1
                    dn = pb.field_varint(1, ann_iids[a.key]) + pb.field_str(
                        2, a.key
                    )
                    idata_parts.append(pb.field_bytes(3, dn, omit_empty=False))
                if a.is_int:
                    da = pb.field_varint(1, ann_iids[a.key]) + pb.field_varint(
                        4, a.int_val, omit_zero=False
                    )
                else:
                    if a.str_val not in str_iids:
                        str_iids[a.str_val] = len(str_iids) + 1
                        ds = pb.field_varint(
                            1, str_iids[a.str_val]
                        ) + pb.field_str(2, a.str_val, omit_empty=False)
                        idata_parts.append(
                            pb.field_bytes(29, ds, omit_empty=False)
                        )
                    da = pb.field_varint(1, ann_iids[a.key]) + pb.field_varint(
                        17, str_iids[a.str_val], omit_zero=False
                    )
                da_parts.append(pb.field_bytes(4, da, omit_empty=False))

            te_begin = b"".join(
                [
                    pb.field_varint(9, 1, omit_zero=False),
                    pb.field_varint(10, ev_iids[ev.name], omit_zero=False),
                    pb.field_varint(11, tuuid, omit_zero=False),
                    *da_parts,
                ]
            )
            begin_pkt = [
                pb.field_varint(8, ev.start_us * 1000, omit_zero=False),
                pb.field_varint(10, seq_id, omit_zero=False),
                pb.field_bytes(11, te_begin, omit_empty=False),
            ]
            if first_seq:
                begin_pkt.append(pb.field_varint(13, 1, omit_zero=False))
                first_seq = False
            if idata_parts:
                begin_pkt.append(
                    pb.field_bytes(12, b"".join(idata_parts), omit_empty=False)
                )
            packets.append(b"".join(begin_pkt))

            te_end = pb.field_varint(9, 2, omit_zero=False) + pb.field_varint(
                11, tuuid, omit_zero=False
            )
            packets.append(
                pb.field_varint(
                    8, (ev.start_us + ev.dur_us) * 1000, omit_zero=False
                )
                + pb.field_varint(10, seq_id, omit_zero=False)
                + pb.field_bytes(11, te_end, omit_empty=False)
            )

    trace_bytes = b"".join(
        pb.field_bytes(1, pkt, omit_empty=False) for pkt in packets
    )
    return pb.write_bytes_maybe_gz(path, trace_bytes)


_JAX_KERNELS = (
    "nvjet_tst_128x64_64x8_1x2_h_bz_NNT",
    "loop_multiply_fusion_1",
    "input_concatenate_fusion",
    "gemm_fusion_dot_7",
    "loop_convert_multiply_fusion",
    "wrapped_convert_1",
    'void jax_kernel<{lambda(int)#1}>(char const*, "quoted")',
    'void jax_fusion<"a\\\\b", {brace}>(float*)',
)
_JAX_SCOPES = (
    "jit(train_step)/jvp()/dot_general",
    "jit(train_step)/jvp()/convert_element_type",
    "jit(train_step)/transpose(jvp())/dot_general",
    "jit(train_step)/transpose(jvp())/transpose",
    "jit(train_step)/jvp()/layer_norm",
    "jit(train_step)/jvp()/softmax",
)
_PY_FRAMES = (
    "$jax/_src/pjit.py:1686 _cpp_pjit",
    "$jax/_src/core.py:1007 bind_with_trace",
    "$jax/_src/lax/lax.py:6345 dot_general",
    "$jax/_src/tree_util.py:199 tree_flatten",
)


def write_large_trace(
    path: pathlib.Path,
    *,
    target_bytes: int = 64 * 1024 * 1024,
    seed: int = 1,
    devices: int = 2,
    layers_per_step: int = 16,
    python_events_per_layer: int = 4,
    annotated: bool = True,
) -> int:
    """Writes a deterministic large JAX Chrome trace; returns event count."""
    if devices < 1:
        raise ValueError("devices must be >= 1")
    if layers_per_step < 1:
        raise ValueError("layers_per_step must be >= 1")
    rng = pb.Rng(seed * 1_000_003 + 17)
    parts: list[str] = ['{"displayTimeUnit": "ns", "traceEvents": [']
    total_bytes = len(parts[0])
    events = 0
    first = True

    def emit(obj: dict[str, Any]) -> None:
        nonlocal first, total_bytes, events
        text = json.dumps(obj)
        prefix = "" if first else ", "
        first = False
        parts.append(prefix + text)
        total_bytes += len(prefix) + len(text)
        events += 1

    emit(
        {
            "ph": "M",
            "pid": 1,
            "name": "process_name",
            "args": {"name": "/host:CPU"},
        }
    )
    emit(
        {
            "ph": "M",
            "pid": 1,
            "tid": 1,
            "name": "thread_name",
            "args": {"name": "python"},
        }
    )
    emit(
        {
            "ph": "M",
            "pid": 1,
            "tid": 2,
            "name": "thread_name",
            "args": {"name": "pjrt_async_work_runner"},
        }
    )
    for d in range(devices):
        emit(
            {
                "ph": "M",
                "pid": 10 + d,
                "name": "process_name",
                "args": {"name": f"/device:GPU:{d}"},
            }
        )
        emit(
            {
                "ph": "M",
                "pid": 10 + d,
                "tid": 24,
                "name": "thread_name",
                "args": {
                    "name": "Stream #24(Compute,MemcpyD2D,MemcpyP2P,Memset)"
                },
            }
        )
        emit(
            {
                "ph": "M",
                "pid": 10 + d,
                "tid": 25,
                "name": "thread_name",
                "args": {"name": "XLA Ops"},
            }
        )

    cpu_ts = 1000.0
    gpu_free = [1000.0] * devices
    corr = 100
    step = 0
    while total_bytes < target_bytes:
        step_start = cpu_ts
        step_end = cpu_ts
        emit(
            {
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "name": "CommonPjRtLoadedExecutable::Execute (jit_train_step)",
                "ts": cpu_ts,
                "dur": 35.0,
                "args": {"name": "jit_train_step", "run_id": str(step)},
            }
        )
        for layer in range(layers_per_step):
            for p in range(python_events_per_layer):
                emit(
                    {
                        "ph": "X",
                        "pid": 1,
                        "tid": 1,
                        "name": _PY_FRAMES[rng.range(0, len(_PY_FRAMES) - 1)],
                        "ts": cpu_ts + p * 1.5,
                        "dur": 1.2,
                    }
                )
            for d in range(devices):
                c = corr
                corr += 1
                launch_ts = cpu_ts + 4.0 + d * 1.5
                emit(
                    {
                        "ph": "X",
                        "pid": 1,
                        "tid": 2,
                        "name": "cuLaunchKernel",
                        "ts": launch_ts,
                        "dur": 3.5,
                        "args": {"correlation_id": str(c), "device_id": str(d)},
                    }
                )
                kstart = max(gpu_free[d], launch_ts + 6.0)
                kdur = 12.0 + rng.unit() * 180.0
                kname = _JAX_KERNELS[rng.range(0, len(_JAX_KERNELS) - 1)]
                scope = _JAX_SCOPES[rng.range(0, len(_JAX_SCOPES) - 1)]
                emit(
                    {
                        "ph": "X",
                        "pid": 10 + d,
                        "tid": 24,
                        "name": kname,
                        "ts": kstart,
                        "dur": kdur,
                        "args": {
                            "correlation_id": str(c),
                            "hlo_op": f"fusion.{layer}",
                            "hlo_module": "jit_train_step",
                            "name": scope,
                            "tf_op": "XlaModule:",
                        },
                    }
                )
                if layer % 4 == 0:
                    emit(
                        {
                            "ph": "X",
                            "pid": 10 + d,
                            "tid": 25,
                            "name": f"fusion.{layer}",
                            "ts": kstart,
                            "dur": kdur,
                            "args": {
                                "hlo_op": f"fusion.{layer}",
                                "hlo_module": "jit_train_step",
                            },
                        }
                    )
                gpu_free[d] = kstart + kdur
                if layer == layers_per_step - 1:
                    cc = corr
                    corr += 1
                    emit(
                        {
                            "ph": "X",
                            "pid": 1,
                            "tid": 2,
                            "name": "cuLaunchKernel",
                            "ts": launch_ts + 4.0,
                            "dur": 4.0,
                            "args": {"correlation_id": str(cc)},
                        }
                    )
                    cstart = gpu_free[d] + 2.0
                    cdur = 45.0 + rng.unit() * 60.0
                    emit(
                        {
                            "ph": "X",
                            "pid": 10 + d,
                            "tid": 24,
                            "name": (
                                "ncclDevKernel_AllReduce_bf16_RING"
                                "(ncclDevKernelArgsStorage<4096ul>)"
                            ),
                            "ts": cstart,
                            "dur": cdur,
                            "args": {
                                "correlation_id": str(cc),
                                "hlo_op": "all-reduce.1",
                                "hlo_module": "jit_train_step",
                                "name": "jit(train_step)/psum",
                            },
                        }
                    )
                    gpu_free[d] = cstart + cdur
                step_end = max(step_end, gpu_free[d])
            cpu_ts += 20.0
            step_end = max(step_end, cpu_ts)
        if annotated:
            emit(
                {
                    "ph": "X",
                    "pid": 1,
                    "tid": 1,
                    "name": "train",
                    "ts": step_start,
                    "dur": step_end - step_start,
                    "args": {"step_num": str(step)},
                }
            )
        cpu_ts = step_end + 25.0
        gpu_free = [max(f, cpu_ts) for f in gpu_free]
        step += 1

    parts.append("]}")
    pb.write_bytes_maybe_gz(path, "".join(parts).encode("utf-8"))
    return events


def hlo_shape(element_type: int, *dims: int) -> bytes:
    """Encodes a ``ShapeProto`` of one array."""
    packed = b"".join(pb.encode_varint(dim) for dim in dims)
    return pb.field_varint(2, element_type) + pb.field_bytes(3, packed)


def hlo_instruction(
    name: str,
    opcode: str,
    instruction_id: int,
    shape: bytes,
    *,
    operands: Sequence[int] = (),
    calls: Sequence[int] = (),
    channel: int = 1,
    global_ids: bool = True,
    extra: bytes = b"",
) -> bytes:
    """Encodes an ``HloInstructionProto``; ``extra`` holds its groups."""
    return b"".join(
        [
            pb.field_str(1, name),
            pb.field_str(2, opcode),
            pb.field_bytes(3, shape),
            pb.field_varint(26, channel),
            pb.field_varint(35, instruction_id),
            *[pb.field_varint(36, operand) for operand in operands],
            *[pb.field_varint(38, called) for called in calls],
            pb.field_varint(71, int(global_ids)),
            extra,
        ]
    )


def hlo_module(
    name: str,
    computations: Mapping[int, Sequence[bytes]],
    device_ids: Sequence[Sequence[int]],
) -> bytes:
    """Encodes an ``HloModuleProto``.

    Args:
        name: Module name.
        computations: Encoded instructions by computation id.
        device_ids: Global device ids by partition, then by replica.
    """
    assignment = pb.field_varint(1, len(device_ids[0])) + pb.field_varint(
        2, len(device_ids)
    )
    for replicas in device_ids:
        packed = b"".join(pb.encode_varint(device) for device in replicas)
        assignment += pb.field_bytes(3, pb.field_bytes(1, packed))
    parts = [pb.field_str(1, name)]
    for computation_id, instructions in computations.items():
        parts.append(
            pb.field_bytes(
                3,
                b"".join(pb.field_bytes(2, i) for i in instructions)
                + pb.field_varint(5, computation_id),
            )
        )
    return b"".join([*parts, pb.field_bytes(15, assignment)])


def hlo_metadata_plane(*modules: bytes) -> bytes:
    """Encodes the ``/host:metadata`` plane, as a field of an ``XSpace``."""
    parts = [pb.field_str(2, "/host:metadata")]
    for program_id, module in enumerate(modules, start=1):
        stat = pb.field_varint(1, 1) + pb.field_bytes(
            6, pb.field_bytes(1, module)
        )
        meta = pb.field_varint(1, program_id) + pb.field_bytes(5, stat)
        parts.append(pb.field_bytes(4, _encode_map_entry(program_id, meta)))
    stat_meta = pb.field_varint(1, 1) + pb.field_str(2, "Hlo Proto")
    parts.append(pb.field_bytes(5, _encode_map_entry(1, stat_meta)))
    return pb.field_bytes(1, b"".join(parts))


def clique_planes(cliques: Sequence[tuple[int, int, str]]) -> bytes:
    """Encodes a GPU plane and a host plane with ``AcquireClique`` events.

    Args:
        cliques: The (local device number, rank, devices) of each event, the
            devices written as XLA does: ``devices=2:[0,1]``.
    """
    stat_names = {1: "device", 2: "rank", 3: "clique_key"}
    host = pb.field_str(2, "/host:CPU")
    lines = b""
    for device, rank, members in cliques:
        key_id = len(stat_names) + 1
        stat_names[key_id] = f"{members}; local_participants=1"
        stats = [
            pb.field_varint(1, 1) + pb.field_varint(4, device),
            pb.field_varint(1, 2) + pb.field_varint(4, rank),
            pb.field_varint(1, 3) + pb.field_varint(7, key_id),
        ]
        event = pb.field_varint(1, 300) + b"".join(
            pb.field_bytes(4, stat) for stat in stats
        )
        other = pb.field_varint(1, 301) + pb.field_varint(3, 5)
        lines += pb.field_bytes(4, other) + pb.field_bytes(4, event)
    host += pb.field_bytes(3, lines)
    for event_id, name in ((300, "AcquireClique"), (301, "LockGpuClique")):
        meta = pb.field_varint(1, event_id) + pb.field_str(2, name)
        host += pb.field_bytes(4, _encode_map_entry(event_id, meta))
    for stat_id, name in stat_names.items():
        meta = pb.field_varint(1, stat_id) + pb.field_str(2, name)
        host += pb.field_bytes(5, _encode_map_entry(stat_id, meta))
    device_plane = pb.field_str(2, "/device:GPU:0")
    return pb.field_bytes(1, device_plane) + pb.field_bytes(1, host)
