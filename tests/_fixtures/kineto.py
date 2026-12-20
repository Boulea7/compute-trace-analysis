"""Pure-Python PyTorch Kineto Chrome-trace JSON test fixture writers."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from tests._fixtures import pb

_ATEN_OPS = (
    "aten::linear",
    "aten::addmm",
    "aten::layer_norm",
    "aten::gelu",
    "aten::softmax",
    "aten::scaled_dot_product_attention",
    "aten::add",
    "aten::mul",
    "aten::to",
    "aten::view",
    "aten::transpose",
    "aten::embedding",
)

_KERNEL_NAMES = (
    "void at::native::vectorized_elementwise_kernel<4, "
    "at::native::AbsFunctor<float>, at::detail::Array<char*, 2> >"
    "(int, at::native::AbsFunctor<float>, at::detail::Array<char*, 2>)",
    "void cutlass::Kernel<"
    "cutlass_80_tensorop_s16816gemm_f16_128x128_32x3_nn_align8>("
    "cutlass_80_tensorop_s16816gemm_f16_128x128_32x3_nn_align8::Params)",
    "ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_nn",
    "void at::native::(anonymous namespace)::softmax_warp_forward"
    "<float, float, float, 7, false, false>"
    "(float*, float const*, int, int, int)",
    'void foo<{lambda(int)#1}>(char const*, "quoted")',
    'void bar<{lambda(float*)#2}, "a\\\\b">(int)',
    "fmha_cutlassF_f16_aligned_64x64_rf_sm80",
    "void (anonymous namespace)::layer_norm_kernel<__half>"
    "(__half*, __half const*, int)",
)


def _x_event(
    cat: str,
    name: str,
    ts: float,
    dur: float,
    pid: int,
    tid: int,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "ph": "X",
        "cat": cat,
        "name": name,
        "ts": ts,
        "dur": dur,
        "pid": pid,
        "tid": tid,
    }
    if args is not None:
        event["args"] = args
    return event


def write_trace(
    path: pathlib.Path,
    *,
    steps: int = 3,
    attn_us: float = 400.0,
    gemm_us: float = 600.0,
    kernel_variant: str = "fp16",
) -> pathlib.Path:
    """Writes a small synthetic Kineto trace (``.json`` or ``.json.gz``)."""
    fp16 = kernel_variant == "fp16"
    gemm_name = (
        "ampere_fp16_s16816gemm" if fp16 else "sm90_wgmma_fp8_gemm_kernel"
    )
    attn_name = "fmha_cutlassF_f16" if fp16 else "flash_attn_fwd_fp8_kernel"

    events: list[dict[str, Any]] = []
    step_ts = 1000.0
    corr = 100
    for step in range(steps):
        step_dur = attn_us + gemm_us + 50.0
        events.append(
            _x_event(
                "user_annotation",
                f"ProfilerStep#{step}",
                step_ts,
                step_dur,
                1,
                1,
            )
        )
        events.append(
            _x_event(
                "cpu_op",
                "aten::scaled_dot_product_attention",
                step_ts + 2.0,
                15.0,
                1,
                1,
            )
        )
        events.append(
            _x_event(
                "cuda_runtime",
                "cudaLaunchKernel",
                step_ts + 5.0,
                5.0,
                1,
                1,
                {"correlation": corr},
            )
        )
        events.append(
            _x_event(
                "kernel",
                attn_name,
                step_ts + 10.0,
                attn_us,
                0,
                7,
                {"correlation": corr, "stream": 7},
            )
        )
        corr += 1

        gemm_ts = step_ts + 10.0 + attn_us
        events.append(
            _x_event("cpu_op", "aten::linear", step_ts + 20.0, 15.0, 1, 1)
        )
        events.append(
            _x_event(
                "cuda_runtime",
                "cudaLaunchKernel",
                step_ts + 25.0,
                5.0,
                1,
                1,
                {"correlation": corr},
            )
        )
        events.append(
            _x_event(
                "kernel",
                gemm_name,
                gemm_ts,
                gemm_us,
                0,
                7,
                {"correlation": corr, "stream": 7},
            )
        )
        corr += 1
        step_ts += step_dur + 20.0

    payload = json.dumps({"schemaVersion": 1, "traceEvents": events}).encode(
        "utf-8"
    )
    return pb.write_bytes_maybe_gz(path, payload)


def _dims(rng: pb.Rng, tensors: int) -> list[list[int]]:
    return [
        [1 << rng.range(0, 12) for _ in range(rng.range(1, 4))]
        for _ in range(tensors)
    ]


def write_large_trace(
    path: pathlib.Path,
    *,
    target_bytes: int = 200 * 1024 * 1024,
    seed: int = 1,
    rank: int = 0,
    world_size: int = 1,
    layers_per_step: int = 24,
    child_cpu_ops_per_layer: int = 3,
    python_events_per_layer: int = 2,
    tensors_per_op: int = 3,
    distributed_info_after: bool = True,
) -> int:
    """Writes a deterministic large Kineto trace; returns its event count."""
    rng = pb.Rng(seed * 1_000_003 + rank)
    parts: list[str] = [
        '{"schemaVersion": 1, "deviceProperties": '
        '[{"id": 0, "name": "NVIDIA H200"}], "traceEvents": ['
    ]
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

    for meta in (
        {
            "ph": "M",
            "name": "process_name",
            "pid": 0,
            "tid": 0,
            "args": {"name": "python"},
        },
        {
            "ph": "M",
            "name": "process_name",
            "pid": 1,
            "tid": 0,
            "args": {"name": "python"},
        },
        {
            "ph": "M",
            "name": "thread_name",
            "pid": 0,
            "tid": 7,
            "args": {"name": "stream 7"},
        },
    ):
        emit(meta)

    cpu_ts = 1000.0
    gpu_free = 1000.0
    corr = 100
    ext_id = 1
    py_id = 1
    step = 0
    while total_bytes < target_bytes:
        step_start = cpu_ts
        last_end = cpu_ts
        for layer in range(layers_per_step):
            op = _ATEN_OPS[rng.range(0, len(_ATEN_OPS) - 1)]
            op_dur = 36.0 + rng.unit() * 60.0
            emit(
                _x_event(
                    "cpu_op",
                    op,
                    cpu_ts,
                    op_dur,
                    1,
                    1,
                    {
                        "External id": ext_id,
                        "Sequence number": ext_id * 3,
                        "Fwd thread id": 0,
                        "Record function id": 0,
                        "Input Dims": _dims(rng, tensors_per_op),
                        "Input type": ["c10::Half"] * tensors_per_op,
                        "Input strides": _dims(rng, tensors_per_op),
                        "Concrete Inputs": [""] * tensors_per_op,
                    },
                )
            )
            slot = (op_dur - 20.0) / max(1, child_cpu_ops_per_layer)
            for c in range(child_cpu_ops_per_layer):
                child_op = _ATEN_OPS[rng.range(0, len(_ATEN_OPS) - 1)]
                emit(
                    _x_event(
                        "cpu_op",
                        child_op,
                        cpu_ts + 2.0 + slot * c,
                        slot * 0.9,
                        1,
                        1,
                        {"External id": ext_id, "Ev Idx": c},
                    )
                )
            for _ in range(python_events_per_layer):
                emit(
                    _x_event(
                        "python_function",
                        "torch/nn/modules/module.py(1501): _call_impl",
                        cpu_ts,
                        op_dur + 5.0,
                        1,
                        1,
                        {"Python id": py_id, "Python parent id": py_id - 1},
                    )
                )
                py_id += 1

            launch_ts = cpu_ts + op_dur - 16.0
            emit(
                _x_event(
                    "cuda_runtime",
                    "cudaLaunchKernel",
                    launch_ts,
                    5.0,
                    1,
                    1,
                    {"cbid": 211, "correlation": corr, "External id": ext_id},
                )
            )
            kstart = max(gpu_free, launch_ts + 8.0)
            kdur = 5.0 + rng.unit() * 400.0
            grid_x = rng.range(1, 4096)
            kname = _KERNEL_NAMES[rng.range(0, len(_KERNEL_NAMES) - 1)]
            emit(
                _x_event(
                    "kernel",
                    kname,
                    kstart,
                    kdur,
                    0,
                    7,
                    {
                        "queued": 0,
                        "device": 0,
                        "context": 1,
                        "stream": 7,
                        "correlation": corr,
                        "registers per thread": 128,
                        "shared memory": 49152,
                        "grid": [grid_x, 1, 1],
                        "block": [256, 1, 1],
                        "est. achieved occupancy %": 25,
                    },
                )
            )
            emit(
                {
                    "ph": "s",
                    "id": corr,
                    "pid": 1,
                    "tid": 1,
                    "ts": launch_ts,
                    "cat": "ac2g",
                    "name": "ac2g",
                }
            )
            emit(
                {
                    "ph": "f",
                    "id": corr,
                    "pid": 0,
                    "tid": 7,
                    "ts": kstart,
                    "cat": "ac2g",
                    "name": "ac2g",
                    "bp": "e",
                }
            )
            gpu_free = kstart + kdur
            corr += 1

            if layer % 8 == 7:
                nbytes = rng.range(1 << 10, 1 << 24)
                emit(
                    _x_event(
                        "cuda_runtime",
                        "cudaMemcpyAsync",
                        cpu_ts + op_dur - 10.0,
                        3.0,
                        1,
                        1,
                        {"correlation": corr},
                    )
                )
                mstart = max(gpu_free, launch_ts + 12.0)
                mdur = 2.0 + nbytes / 2.0e4
                emit(
                    _x_event(
                        "gpu_memcpy",
                        "Memcpy HtoD (Pinned -> Device)",
                        mstart,
                        mdur,
                        0,
                        7,
                        {"correlation": corr, "stream": 7, "bytes": nbytes},
                    )
                )
                gpu_free = mstart + mdur
                corr += 1
                emit(
                    _x_event(
                        "cuda_runtime",
                        "cudaMemsetAsync",
                        cpu_ts + op_dur - 6.0,
                        3.0,
                        1,
                        1,
                        {"correlation": corr},
                    )
                )
                emit(
                    _x_event(
                        "gpu_memset",
                        "Memset (Device)",
                        gpu_free,
                        1.5,
                        0,
                        7,
                        {"correlation": corr, "stream": 7, "bytes": 4096},
                    )
                )
                gpu_free += 1.5
                corr += 1

            ext_id += 1
            cpu_ts += op_dur + 6.0
            last_end = max(cpu_ts, gpu_free)

        emit(
            _x_event(
                "user_annotation",
                f"ProfilerStep#{step}",
                step_start,
                last_end - step_start,
                1,
                1,
            )
        )
        emit(
            _x_event(
                "gpu_user_annotation",
                f"ProfilerStep#{step}",
                step_start,
                last_end - step_start,
                0,
                7,
            )
        )
        cpu_ts = last_end + 20.0
        step += 1

    parts.append("]")
    if distributed_info_after:
        parts.append(
            f', "distributedInfo": {{"backend": "nccl", "rank": {rank}, '
            f'"world_size": {world_size}, "pg_count": 1}}'
        )
    parts.append("}")
    pb.write_bytes_maybe_gz(path, "".join(parts).encode("utf-8"))
    return events


def write_coalesced_trace(
    path: pathlib.Path, *, calls: int = 3
) -> pathlib.Path:
    """Writes coalesced all-gathers as PyTorch's legacy NCCL group traces them.

    Each call's sizes are on a ``record_param_comms`` CPU op that ends before
    the ``nccl:coalesced`` range launching its kernel. One more range at the
    end launches a kernel with no record of its own.
    """
    events: list[dict[str, Any]] = []
    ts = 1000.0
    for call in range(calls + 1):
        events.append(_x_event("cpu_op", "aten::full", ts, 5.0, 1, 1))
        if call < calls:
            events.append(
                _x_event(
                    "cpu_op",
                    "record_param_comms",
                    ts + 10.0,
                    20.0,
                    1,
                    1,
                    {
                        "Collective name": "allgather_into_tensor_coalesced",
                        "In msg nelems": 4000,
                        "Out msg nelems": 16000,
                        "Group size": 4,
                        "dtype": "Float",
                        "Process Group Name": "0",
                    },
                )
            )
        events.append(
            _x_event("user_annotation", "nccl:coalesced", ts + 40.0, 30.0, 1, 1)
        )
        events.append(
            _x_event(
                "cuda_driver",
                "cuLaunchKernelEx",
                ts + 50.0,
                5.0,
                1,
                1,
                {"correlation": call + 1},
            )
        )
        events.append(
            _x_event(
                "kernel",
                "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgs)",
                ts + 100.0,
                20.0,
                0,
                7,
                {"correlation": call + 1, "stream": 7, "device": 0},
            )
        )
        ts += 200.0
    payload = json.dumps({"schemaVersion": 1, "traceEvents": events}).encode(
        "utf-8"
    )
    return pb.write_bytes_maybe_gz(path, payload)
