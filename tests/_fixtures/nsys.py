"""Pure-Python Nsight Systems SQLite test fixture writer."""

from __future__ import annotations

import pathlib
import sqlite3


def write_sqlite(
    path: pathlib.Path,
    *,
    steps: int = 4,
    gemm_us: int = 800,
    comm_us: int = 400,
    comm_overlap_us: int = 100,
    warmup_penalty_us: int = 1200,
    lock_wait_us: int = 50,
    tensor_active_pct: float = 65.0,
    legacy_gpu_metrics: bool = False,
) -> pathlib.Path:
    """Writes a synthetic Nsight Systems SQLite export."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                demangledName INTEGER, shortName INTEGER,
                start INTEGER, end INTEGER, streamId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                copyKind INTEGER, start INTEGER, end INTEGER,
                bytes INTEGER, streamId INTEGER
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                nameId INTEGER, start INTEGER, end INTEGER
            );
            CREATE TABLE NVTX_EVENTS (
                textId INTEGER, text TEXT, start INTEGER, end INTEGER
            );
            CREATE TABLE OSRT_API (
                nameId INTEGER, start INTEGER, end INTEGER
            );
            """
        )
        names = [
            "void cutlass::Kernel<fp16>(half const*, int)",
            "ncclDevKernel_AllReduce_Sum_f16_RING_LL",
            "cudaLaunchKernel",
            "pthread_mutex_lock",
            "poll",
            "TransformerBlock_0",
        ]
        conn.executemany(
            "INSERT INTO StringIds VALUES (?, ?)",
            [(i + 1, name) for i, name in enumerate(names)],
        )

        step_start = 1_000_000
        for step in range(steps):
            warmup_extra = warmup_penalty_us * 1000 if step == 0 else 0
            gemm_dur = gemm_us * 1000 + warmup_extra
            comm_dur = comm_us * 1000
            overlap = min(comm_overlap_us * 1000, gemm_dur)
            gemm_start = step_start
            gemm_end = gemm_start + gemm_dur
            comm_start = gemm_end - overlap
            comm_end = comm_start + comm_dur
            step_end = max(gemm_end, comm_end) + 50_000

            conn.execute(
                "INSERT INTO NVTX_EVENTS VALUES (NULL, ?, ?, ?)",
                (f"ProfilerStep#{step}", step_start, step_end),
            )
            conn.execute(
                "INSERT INTO NVTX_EVENTS VALUES (6, NULL, ?, ?)",
                (gemm_start, gemm_end),
            )
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1, 1, ?, ?, 7)",
                (gemm_start, gemm_end),
            )
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, 2, ?, ?, 8)",
                (comm_start, comm_end),
            )
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY "
                "VALUES (1, ?, ?, 65536, 9)",
                (gemm_start, gemm_start + 20_000),
            )
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (3, ?, ?)",
                (gemm_start - 5000, gemm_start),
            )
            conn.execute(
                "INSERT INTO OSRT_API VALUES (4, ?, ?)",
                (gemm_start, gemm_start + lock_wait_us * 1000),
            )
            step_start = step_end

        if legacy_gpu_metrics:
            conn.execute(
                "CREATE TABLE GPU_METRICS (rawTimestamp INTEGER, value TEXT)"
            )
            payload = str(
                {
                    "SMs Active [Throughput %]": str(tensor_active_pct + 10.0),
                    "Tensor Active [Throughput %]": str(tensor_active_pct),
                    "SM Issue [Throughput %]": str(tensor_active_pct - 5.0),
                }
            )
            conn.executemany(
                "INSERT INTO GPU_METRICS VALUES (?, ?)",
                [(1000, payload), (2000, payload)],
            )
        else:
            conn.executescript(
                """
                CREATE TABLE TARGET_INFO_GPU_METRICS (
                    metricId INTEGER PRIMARY KEY, metricName TEXT
                );
                CREATE TABLE GPU_METRICS (
                    metricId INTEGER, timestamp INTEGER, value REAL
                );
                """
            )
            conn.executemany(
                "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?)",
                [
                    (1, "SMs Active [Throughput %]"),
                    (2, "Tensor Active [Throughput %]"),
                    (3, "SM Issue [Throughput %]"),
                ],
            )
            conn.executemany(
                "INSERT INTO GPU_METRICS VALUES (?, ?, ?)",
                [
                    (1, 1000, tensor_active_pct + 10.0),
                    (2, 1000, tensor_active_pct),
                    (3, 1000, tensor_active_pct - 5.0),
                ],
            )
        conn.commit()
    finally:
        conn.close()
    return path
