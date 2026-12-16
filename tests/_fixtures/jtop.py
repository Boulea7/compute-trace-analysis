"""Pure-Python Jetson jtop telemetry JSON test fixture writer."""

from __future__ import annotations

import json
import pathlib
from typing import Any


def write_trace(
    path: pathlib.Path,
    *,
    duration_s: int = 5,
    num_cores: int = 8,
    power_mw: float = 15_000.0,
    gpu_util: float = 85.0,
    gpu_mem_mb: float = 2048.0,
    temp_c: float | None = 62.0,
) -> pathlib.Path:
    """Writes a synthetic Jetson jtop telemetry JSON trace."""
    start_ns = 1_700_000_000_000_000_000
    ns_per_s = 1_000_000_000
    samples: list[dict[str, Any]] = []
    for second in range(duration_s + 1):
        sample: dict[str, Any] = {
            "time": start_ns + second * ns_per_s,
            "GPU": gpu_util,
            "gpu_memory_usage": gpu_mem_mb,
            "RAM": 4096.0,
            "SWAP": 128.0,
            "Power TOT": power_mw,
            "VDD_GPU_SOC": power_mw * 0.65,
        }
        for core in range(1, num_cores + 1):
            sample[f"CPU{core}"] = 35.0
        if temp_c is not None:
            sample["Temp gpu"] = temp_c
        samples.append(sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    return path
