"""Ergonomic high-level builder for emitting canonical CTA Parquet tables.

Custom profiler hooks and user instrumentation can record steps, kernels,
CPU function profiles, runtime/OSRT totals, GPU metrics, network ops and
telemetry samples without constructing Polars schemas manually.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from cta import table_schemas
from cta.adapters.jtop import reader as jtop_reader
from cta.analysis import alignment


def _integrate_device_energy(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Builds a ``JTOP_SAMPLES_SCHEMA`` frame, integrating missing energy."""
    by_device: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_device.setdefault(int(row["device"]), []).append(row)

    frames: list[pl.DataFrame] = []
    for device, device_rows in sorted(by_device.items()):
        device_rows.sort(key=lambda item: float(item["elapsed_s"]))
        elapsed = np.asarray(
            [float(r["elapsed_s"]) for r in device_rows], dtype=np.float64
        )
        power_w = np.asarray(
            [float(r["power_total_w"]) for r in device_rows], dtype=np.float64
        )
        explicit = [r.get("cumulative_energy_j") for r in device_rows]
        if all(val is not None for val in explicit):
            energy_j = np.asarray(
                [float(val) for val in explicit if val is not None],
                dtype=np.float64,
            )
        else:
            energy_j = np.zeros(len(device_rows), dtype=np.float64)
            if len(device_rows) > 1:
                dt_s = np.maximum(0.0, np.diff(elapsed))
                energy_j[1:] = np.cumsum(
                    0.5 * (power_w[1:] + power_w[:-1]) * dt_s
                )
        frames.append(
            pl.DataFrame(
                {
                    "device": np.full(
                        len(device_rows), device, dtype=np.uint32
                    ),
                    "elapsed_s": elapsed,
                    "cpu_util_pct": [
                        float(r["cpu_util_pct"]) for r in device_rows
                    ],
                    "gpu_util_pct": [
                        float(r["gpu_util_pct"]) for r in device_rows
                    ],
                    "gpu_mem_mb": [float(r["gpu_mem_mb"]) for r in device_rows],
                    "ram_mb": [float(r["ram_mb"]) for r in device_rows],
                    "swap_mb": [float(r["swap_mb"]) for r in device_rows],
                    "gpu_temp_c": [float(r["gpu_temp_c"]) for r in device_rows],
                    "power_total_w": power_w,
                    "power_gpu_w": [
                        float(r["power_gpu_w"]) for r in device_rows
                    ],
                    "cumulative_energy_j": energy_j,
                },
                schema=jtop_reader.JTOP_SAMPLES_SCHEMA,
            )
        )
    return pl.concat(frames)


def _merge_summary_rows(
    rows: list[dict[str, Any]], schema: pl.Schema
) -> pl.DataFrame:
    """Sums duration and call counts by API name into ``schema``."""
    return (
        pl.DataFrame(rows, schema=schema)
        .group_by("name", maintain_order=True)
        .agg(pl.col("duration_ns").sum(), pl.col("calls").sum())
        .cast(schema)
    )


class TraceRecorder:
    """Accumulates typed trace records and materializes CTA Polars tables."""

    def __init__(self) -> None:
        """Initialises empty record buffers."""
        self._steps: list[dict[str, Any]] = []
        self._kernels: list[dict[str, Any]] = []
        self._runtime: list[dict[str, Any]] = []
        self._osrt: list[dict[str, Any]] = []
        self._gpu_metrics: list[dict[str, Any]] = []
        self._runtime_calls: list[dict[str, Any]] = []
        self._network_ops: list[dict[str, Any]] = []
        self._cpu_functions: list[dict[str, Any]] = []
        self._samples: list[dict[str, Any]] = []
        self._extra_tables: dict[str, pl.DataFrame] = {}

    def add_step(
        self, step: int, start_ns: int, end_ns: int, *, rank: int = 0
    ) -> None:
        """Records one step/iteration timing interval in nanoseconds."""
        self._steps.append(
            {
                "step": int(step),
                "start_ns": int(start_ns),
                "end_ns": int(end_ns),
                "duration_ns": max(0, int(end_ns) - int(start_ns)),
                "rank": int(rank),
            }
        )

    def add_kernel(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        step: int = 0,
        scope: str = "",
        scope_path: str = "",
        category: str = "compute",
        num_bytes: int = 0,
        stream: int = 0,
        rank: int = 0,
        device: int = 0,
    ) -> None:
        """Records one GPU/accelerator kernel, collective or memcpy event."""
        self._kernels.append(
            {
                "step": int(step),
                "scope": scope,
                "scope_path": scope_path or scope,
                "name": name,
                "category": category,
                "start_ns": int(start_ns),
                "end_ns": int(end_ns),
                "duration_ns": max(0, int(end_ns) - int(start_ns)),
                "bytes": int(num_bytes),
                "stream": int(stream),
                "rank": int(rank),
                "device": int(device),
            }
        )

    def add_runtime(self, name: str, duration_ns: int, calls: int = 1) -> None:
        """Records an aggregated host runtime API summary entry."""
        self._runtime.append(
            {
                "name": name,
                "duration_ns": int(duration_ns),
                "calls": int(calls),
            }
        )

    def add_osrt(self, name: str, duration_ns: int, calls: int = 1) -> None:
        """Records an aggregated OS runtime syscall summary entry."""
        self._osrt.append(
            {
                "name": name,
                "duration_ns": int(duration_ns),
                "calls": int(calls),
            }
        )

    def add_runtime_call(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        rank: int = 0,
        step: int = 0,
        thread: int = -1,
        correlation: int = -1,
    ) -> None:
        """Records one host runtime API call interval."""
        self._runtime_calls.append(
            {
                "rank": int(rank),
                "step": int(step),
                "name": name,
                "thread": int(thread),
                "correlation": int(correlation),
                "start_ns": int(start_ns),
                "end_ns": int(end_ns),
                "duration_ns": max(0, int(end_ns) - int(start_ns)),
            }
        )

    def add_gpu_metric(
        self,
        metric_name: str,
        timestamp_ns: int,
        value: float,
        *,
        rank: int = 0,
    ) -> None:
        """Records one hardware GPU metric sample."""
        self._gpu_metrics.append(
            {
                "metric_name": metric_name,
                "timestamp_ns": int(timestamp_ns),
                "value": float(value),
                "rank": int(rank),
            }
        )

    def add_network_op(
        self,
        api: str,
        op: str,
        start_ns: int,
        end_ns: int,
        *,
        num_bytes: int = 0,
        rank: int = 0,
        device: int = 0,
        stream: int = 0,
        step: int = 0,
        algo: str = "",
        proto: str = "",
        dtype: str = "",
        group: str = "",
        group_size: int = 0,
        peer: int = -1,
        posted: bool = False,
        launch_ns: int = -1,
    ) -> None:
        """Records one communication operation (NCCL, MPI, UCX, P2P, XLA)."""
        self._network_ops.append(
            {
                "rank": int(rank),
                "device": int(device),
                "stream": int(stream),
                "step": int(step),
                "api": api,
                "op": op,
                "algo": algo,
                "proto": proto,
                "dtype": dtype,
                "group": group,
                "group_size": int(group_size),
                "peer": int(peer),
                "bytes": int(num_bytes),
                "posted": bool(posted),
                "launch_ns": int(launch_ns),
                "start_ns": int(start_ns),
                "end_ns": int(end_ns),
                "duration_ns": max(0, int(end_ns) - int(start_ns)),
            }
        )

    def add_cpu_function(
        self,
        name: str,
        self_ns: int,
        *,
        cum_ns: int | None = None,
        calls: int = 0,
        samples: int = 0,
        module: str = "",
        stack: str = "",
        rank: int = 0,
    ) -> None:
        """Records one CPU function hotspot or sampled call-stack entry."""
        resolved_cum = int(self_ns) if cum_ns is None else int(cum_ns)
        self._cpu_functions.append(
            {
                "name": name,
                "module": module,
                "calls": int(calls),
                "self_ns": int(self_ns),
                "cum_ns": resolved_cum,
                "samples": int(samples),
                "stack": stack,
                "rank": int(rank),
            }
        )

    def add_sample(
        self,
        elapsed_s: float,
        *,
        device: int = 0,
        cpu_util_pct: float = 0.0,
        gpu_util_pct: float = 0.0,
        gpu_mem_mb: float = 0.0,
        ram_mb: float = 0.0,
        swap_mb: float = 0.0,
        gpu_temp_c: float = 0.0,
        power_total_w: float = 0.0,
        power_gpu_w: float = 0.0,
        cumulative_energy_j: float | None = None,
    ) -> None:
        """Records one power/utilisation/thermal telemetry sample."""
        self._samples.append(
            {
                "device": int(device),
                "elapsed_s": float(elapsed_s),
                "cpu_util_pct": float(cpu_util_pct),
                "gpu_util_pct": float(gpu_util_pct),
                "gpu_mem_mb": float(gpu_mem_mb),
                "ram_mb": float(ram_mb),
                "swap_mb": float(swap_mb),
                "gpu_temp_c": float(gpu_temp_c),
                "power_total_w": float(power_total_w),
                "power_gpu_w": float(power_gpu_w),
                "cumulative_energy_j": cumulative_energy_j,
            }
        )

    def add_table(self, name: str, table: pl.DataFrame) -> None:
        """Attaches a custom or pre-built Polars DataFrame under ``name``."""
        self._extra_tables[name] = table

    def is_empty(self) -> bool:
        """Returns whether no records or custom tables have been added."""
        return not any(
            (
                self._steps,
                self._kernels,
                self._runtime,
                self._osrt,
                self._gpu_metrics,
                self._runtime_calls,
                self._network_ops,
                self._cpu_functions,
                self._samples,
                self._extra_tables,
            )
        )

    def to_tables(self) -> dict[str, pl.DataFrame]:
        """Materializes all non-empty recorded buffers into conformed tables."""
        tables: dict[str, pl.DataFrame] = {}
        if self._steps:
            tables["steps"] = table_schemas.conform(
                pl.DataFrame(self._steps), table_schemas.STEPS
            ).sort(["rank", "start_ns"])
        if self._kernels:
            raw_kernels = pl.DataFrame(self._kernels)
            enriched = alignment.enrich_ops_df(raw_kernels, "name")
            tables["kernels"] = table_schemas.conform(
                enriched, table_schemas.KERNELS
            ).sort(["rank", "start_ns"])
        if self._runtime:
            tables["runtime"] = _merge_summary_rows(
                self._runtime, table_schemas.RUNTIME
            )
        if self._osrt:
            tables["osrt"] = _merge_summary_rows(self._osrt, table_schemas.OSRT)
        if self._gpu_metrics:
            tables["gpu_metrics"] = pl.DataFrame(
                self._gpu_metrics, schema=table_schemas.GPU_METRICS
            )
        if self._runtime_calls:
            tables["runtime_calls"] = pl.DataFrame(
                self._runtime_calls, schema=table_schemas.RUNTIME_CALLS
            ).sort(["rank", "start_ns"])
        if self._network_ops:
            tables["network_ops"] = pl.DataFrame(
                self._network_ops, schema=table_schemas.NETWORK_OPS
            ).sort(["rank", "start_ns"])
        if self._cpu_functions:
            tables["cpu_functions"] = table_schemas.conform(
                pl.DataFrame(self._cpu_functions), table_schemas.CPU_FUNCTIONS
            )
        if self._samples:
            tables["samples"] = _integrate_device_energy(self._samples)
        for name, frame in self._extra_tables.items():
            tables[name] = frame
        return tables
