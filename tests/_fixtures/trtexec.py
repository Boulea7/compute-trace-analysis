"""Pure-Python TensorRT trtexec timing and layer-profile fixture writers."""

from __future__ import annotations

import json
import pathlib
from typing import Any


def write_timing(
    path: pathlib.Path,
    *,
    queries: int = 20,
    h2d_ms: float = 0.4,
    compute_ms: float = 2.0,
    d2h_ms: float = 0.3,
    overlap_ms: float = 0.2,
    idle_gap_ms: float = 0.1,
) -> pathlib.Path:
    """Writes a synthetic ``trtexec --exportTimes`` JSON file."""
    timings: list[dict[str, float]] = []
    query_start = 10.0
    for _ in range(queries):
        start_h2d = query_start
        end_h2d = start_h2d + h2d_ms
        start_compute = max(start_h2d, end_h2d - overlap_ms)
        end_compute = start_compute + compute_ms
        start_d2h = max(start_compute, end_compute - overlap_ms * 0.5)
        end_d2h = start_d2h + d2h_ms
        timings.append(
            {
                "startH2dMs": start_h2d,
                "endH2dMs": end_h2d,
                "startComputeMs": start_compute,
                "endComputeMs": end_compute,
                "startD2hMs": start_d2h,
                "endD2hMs": end_d2h,
                "h2dMs": h2d_ms,
                "computeMs": compute_ms,
                "d2hMs": d2h_ms,
                "latencyMs": end_d2h - start_h2d,
            }
        )
        query_start = end_d2h + idle_gap_ms
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return path


def _layer_profile(
    name: str, time_ms: float, avg: float, median: float, pct: float
) -> dict[str, Any]:
    return {
        "name": name,
        "timeMs": time_ms,
        "averageMs": avg,
        "medianMs": median,
        "percentage": pct,
    }


_DATATYPES = {"FP32": "Float", "FP16": "Half", "INT8": "Int8"}


def _layer_info(
    name: str, layer_type: str, precision: str, tactic: str
) -> dict[str, Any]:
    port = {"Location": "Device", "Datatype": _DATATYPES[precision]}
    return {
        "Name": name,
        "LayerType": layer_type,
        "Inputs": [{"Name": f"{name}_input", **port}],
        "Outputs": [{"Name": f"{name}_output", **port}],
        "ParameterType": layer_type.removeprefix("Cask"),
        "TacticName": tactic,
    }


def write_layers(
    profile_path: pathlib.Path,
    engine_path: pathlib.Path,
    *,
    fused: bool = False,
    precision: str = "FP16",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Writes companion ``--exportProfile`` and ``--exportLayerInfo`` files."""
    profile: list[dict[str, Any]] = [{"count": 100}]
    layers: list[dict[str, Any]] = []
    if fused:
        profile.append(
            _layer_profile("Conv_0 + Bias_1 + Relu_2", 80.0, 0.8, 0.79, 66.7)
        )
        profile.append(_layer_profile("Linear_3", 40.0, 0.4, 0.4, 33.3))
        layers.append(
            _layer_info(
                "Conv_0 + Bias_1 + Relu_2",
                "CaskConvolution",
                precision,
                "sm87_xmma_fprop",
            )
        )
        layers.append(
            _layer_info("Linear_3", "CaskGemm", precision, "sm87_gemm")
        )
    else:
        profile.append(_layer_profile("Conv_0", 110.0, 1.1, 1.1, 55.0))
        profile.append(_layer_profile("Bias_1", 20.0, 0.2, 0.2, 10.0))
        profile.append(_layer_profile("Relu_2", 15.0, 0.15, 0.15, 7.5))
        profile.append(_layer_profile("Linear_3", 55.0, 0.55, 0.55, 27.5))
        layers.append(
            _layer_info("Conv_0", "Convolution", precision, "cudnn_conv")
        )
        layers.append(_layer_info("Bias_1", "ElementWise", precision, "ew_add"))
        layers.append(_layer_info("Relu_2", "Activation", precision, "relu"))
        layers.append(
            _layer_info("Linear_3", "MatrixMultiply", precision, "cublas_gemm")
        )
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    engine_path.write_text(
        json.dumps({"Layers": layers}, indent=2), encoding="utf-8"
    )
    return profile_path, engine_path
