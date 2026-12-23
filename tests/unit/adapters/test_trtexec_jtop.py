"""Tests for the TensorRT (trtexec) and Jetson jtop adapters.

Covers trtexec timing and layer-fusion comparisons, and jtop power traces
combined with trtexec timing in one bundle to get energy per query, including
multi-core boards and boards without a temperature sensor.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import polars as pl
import pytest

import cta
from cta import models
from cta.adapters.jtop import reader as jtop_reader
from cta.adapters.trtexec import reader as trt_reader
from tests._fixtures import jtop
from tests._fixtures import trtexec

REAL_TRTEXEC_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "data_real" / "k" / "trtexec"
)


def _real_run(name: str) -> pathlib.Path:
    run_dir = REAL_TRTEXEC_DIR / name
    if len(list(run_dir.glob("*.json"))) != 3:
        pytest.skip(
            "real captures not fetched (python scripts/fetch_real_traces.py k)"
        )
    return run_dir


def _summary_by_metric(
    report: models.Report, aspect_name: str
) -> dict[str, dict[str, Any]]:
    """Returns the summary rows of one aspect, keyed by metric name.

    Args:
        report: The comparison report to read.
        aspect_name: The aspect whose summary table is read.

    Returns:
        Each summary row as a dictionary, keyed by its `metric` value.
    """
    summary = report.to_polars(aspect_name)
    return {row["metric"]: row for row in summary.iter_rows(named=True)}


def test_trtexec_timing_and_layer_fusion(tmp_path: pathlib.Path) -> None:
    cache_dir = tmp_path / ".cache"
    fp32_dir = tmp_path / "trt_fp32"
    int8_dir = tmp_path / "trt_int8"

    trtexec.write_timing(
        fp32_dir / "times.json",
        queries=25,
        compute_ms=4.0,
        h2d_ms=0.5,
        d2h_ms=0.4,
        overlap_ms=0.05,
    )
    trtexec.write_layers(
        fp32_dir / "profile.json",
        fp32_dir / "engine.json",
        fused=False,
        precision="FP32",
    )

    trtexec.write_timing(
        int8_dir / "times.json",
        queries=25,
        compute_ms=1.2,
        h2d_ms=0.5,
        d2h_ms=0.4,
        overlap_ms=0.4,
    )
    trtexec.write_layers(
        int8_dir / "profile.json",
        int8_dir / "engine.json",
        fused=True,
        precision="INT8",
    )

    report = cta.compare(
        fp32_dir, int8_dir, warmup_steps=5, cache_dir=cache_dir
    )
    assert set(report.aspects) == {
        "latency",
        "kernels",
        "overlap",
        "layer_fusion",
    }

    latency = _summary_by_metric(report, "latency")
    assert latency["total_steps"]["baseline"] == pytest.approx(20.0)
    assert latency["throughput_per_s"]["delta_pct"] > 100.0

    fusion = _summary_by_metric(report, "layer_fusion")
    assert fusion["layer_count"]["baseline"] == pytest.approx(4.0)
    assert fusion["layer_count"]["candidate"] == pytest.approx(2.0)
    assert fusion["fusion_ratio_pct"]["candidate"] == pytest.approx(50.0)
    low_precision_pct = fusion["low_precision_layer_pct"]
    assert low_precision_pct["baseline"] == pytest.approx(0.0)
    assert low_precision_pct["candidate"] == pytest.approx(100.0)


def test_trtexec_skips_null_compute_bounds(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "times.json"
    path.write_text(
        json.dumps(
            [
                {"startComputeMs": None, "endComputeMs": 1},
                {"startComputeMs": 1, "endComputeMs": None},
                {"startComputeMs": 0.0, "endComputeMs": 2},
            ]
        )
    )
    info = cta.inspect_trace(path, cache_dir=tmp_path / "cache")
    tables = info["formats"]["trtexec_timing"]["tables"]
    assert tables["steps"]["rows"] == tables["kernels"]["rows"] == 1


def test_trtexec_profile_preserves_zero_timings(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            [
                {"name": "a", "averageMs": 3, "medianMs": 0.0},
                {"name": "b", "averageMs": 0.0, "medianMs": None},
                {"name": "c", "averageMs": 5, "medianMs": None},
                {"name": "d", "averageMs": 4, "medianMs": ""},
            ]
        )
    )
    adapter = trt_reader.TrtLayerProfileAdapter()
    artifact = models.TraceArtifact(adapter.format_name, (path,))
    tables = adapter.ingest(artifact, tmp_path / "tables")
    profile = pl.read_parquet(tables["trt_profile"])
    assert profile.select("avg_ms", "median_ms").rows() == [
        (3.0, 0.0),
        (0.0, 0.0),
        (5.0, 5.0),
        (4.0, 4.0),
    ]


def test_trtexec_profile_uses_count_per_file(tmp_path: pathlib.Path) -> None:
    first = tmp_path / "a.json"
    first.write_text(
        json.dumps(
            [
                {"count": 100},
                {"name": "a", "timeMs": 300.0, "percentage": 50},
                {"name": "b", "timeMs": 400.0, "averageMs": None},
                {"name": "c", "timeMs": 100, "averageMs": 0.0},
                {"name": "d", "timeMs": 200, "medianMs": 0.0},
                {"name": "e", "timeMs": 0.0},
            ]
        )
    )
    second = tmp_path / "b.json"
    second.write_text(json.dumps([{"count": 2}, {"name": "f", "timeMs": 8}]))
    third = tmp_path / "c.json"
    third.write_text(json.dumps([{"name": "g", "timeMs": 8}]))
    adapter = trt_reader.TrtLayerProfileAdapter()
    artifact = models.TraceArtifact(adapter.format_name, (first, second, third))
    tables = adapter.ingest(artifact, tmp_path / "tables")
    profile = pl.read_parquet(tables["trt_profile"])
    assert profile.select("avg_ms", "median_ms").rows() == [
        (3.0, 3.0),
        (4.0, 4.0),
        (0.0, 0.0),
        (2.0, 0.0),
        (0.0, 0.0),
        (4.0, 4.0),
        (None, None),
    ]


@pytest.mark.parametrize(
    "header",
    [
        [],
        [{"count": 0}],
        [{"count": -1}],
        [{"count": None}],
        [{"count": True}],
        [{"count": "10"}],
        [{"count": 2.5}],
    ],
)
def test_trtexec_profile_without_valid_count(
    tmp_path: pathlib.Path, header: list[dict[str, Any]]
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            [
                *header,
                {"name": "a", "timeMs": 300.0, "percentage": 50},
                {"name": "b", "timeMs": 100.0, "medianMs": 0.5},
                {"name": "c", "averageMs": 0.0},
                {"name": "d"},
            ]
        )
    )
    adapter = trt_reader.TrtLayerProfileAdapter()
    artifact = models.TraceArtifact(adapter.format_name, (path,))
    tables = adapter.ingest(artifact, tmp_path / "tables")
    profile = pl.read_parquet(tables["trt_profile"])
    assert profile.select("avg_ms", "median_ms").rows() == [
        (None, None),
        (None, 0.5),
        (0.0, 0.0),
        (None, None),
    ]


def test_trtexec_profile_infers_types_after_100_null_rows(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            [
                *({"name": f"layer_{i}", "timeMs": 300.0} for i in range(120)),
                {"name": "known", "averageMs": 1.2},
            ]
        )
    )
    adapter = trt_reader.TrtLayerProfileAdapter()
    artifact = models.TraceArtifact(adapter.format_name, (path,))
    tables = adapter.ingest(artifact, tmp_path / "tables")
    profile = pl.read_parquet(tables["trt_profile"])
    assert profile.height == 121
    assert profile["avg_ms"].null_count() == 120
    assert profile["median_ms"].null_count() == 120
    assert profile["avg_ms"][-1] == pytest.approx(1.2)
    assert profile["median_ms"][-1] == pytest.approx(1.2)


def test_trtexec_report_omits_unknown_layer_timings(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            [
                {"name": "Conv", "timeMs": 300.0, "percentage": 99},
                {"name": "Relu", "averageMs": 1.0, "percentage": 1},
            ]
        )
    )
    report = cta.analyze(path, cache_dir=tmp_path / "cache")
    fusion = _summary_by_metric(report, "layer_fusion")
    assert "total_layer_ms" not in fusion
    assert fusion["layer_count"][report.groups[0].label] == 2.0
    assert "by_layer" not in report.aspects["layer_fusion"].details

    other = tmp_path / "other.json"
    other.write_text(
        json.dumps(
            [{"name": "Conv + Relu", "averageMs": 1.2, "percentage": 100}]
        )
    )
    comparison = cta.compare(path, other, cache_dir=tmp_path / "cache")
    fusion = _summary_by_metric(comparison, "layer_fusion")
    assert fusion["total_layer_ms"]["delta"] is None
    assert "by_layer" not in comparison.aspects["layer_fusion"].details


def test_trtexec_report_uses_only_complete_trials(
    tmp_path: pathlib.Path,
) -> None:
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(
        json.dumps(
            [
                {"name": "Conv", "timeMs": 300.0, "percentage": 85},
                {"name": "Relu", "averageMs": 50.0, "percentage": 15},
            ]
        )
    )
    complete = tmp_path / "complete.json"
    complete.write_text(
        json.dumps(
            [
                {"name": "Conv", "averageMs": 3.0, "percentage": 75},
                {"name": "Relu", "averageMs": 1.0, "percentage": 25},
            ]
        )
    )
    fused = tmp_path / "fused.json"
    fused.write_text(
        json.dumps(
            [{"name": "Conv + Relu", "averageMs": 1.2, "percentage": 100}]
        )
    )
    report = cta.analyze(
        [incomplete, complete], cache_dir=tmp_path / "cache", label="run"
    )
    fusion = _summary_by_metric(report, "layer_fusion")
    assert fusion["total_layer_ms"]["run"] == pytest.approx(4.0)
    layers = report.aspects["layer_fusion"].details["by_layer"]
    assert layers.select("name", "run", "share_pct").rows() == [
        ("Conv", 3.0, 75.0),
        ("Relu", 1.0, 25.0),
    ]
    comparison = cta.compare(
        [incomplete, complete],
        fused,
        cache_dir=tmp_path / "cache",
        labels=["baseline", "candidate"],
    )
    fusion = _summary_by_metric(comparison, "layer_fusion")
    assert fusion["total_layer_ms"]["baseline"] == pytest.approx(4.0)
    assert fusion["total_layer_ms"]["candidate"] == pytest.approx(1.2)
    layers = comparison.aspects["layer_fusion"].details["by_layer"]
    assert set(layers["name"]) == {"Conv", "Relu", "Conv + Relu"}
    assert layers.filter(pl.col("name") == "Relu")["baseline"][0] == 1.0


@pytest.mark.parametrize("run", ["resnet50_fp32", "resnet50_fp16"])
def test_real_profile_total_over_count_matches_average(
    tmp_path: pathlib.Path, run: str
) -> None:
    source = _real_run(run) / "profile.json"
    without_averages = tmp_path / "profile.json"
    without_averages.write_text(
        json.dumps(
            [
                {
                    key: value
                    for key, value in record.items()
                    if key not in ("averageMs", "medianMs")
                }
                for record in json.loads(source.read_text())
            ]
        )
    )
    adapter = trt_reader.TrtLayerProfileAdapter()
    profiles: list[pl.DataFrame] = []
    for path in (source, without_averages):
        artifact = models.TraceArtifact(adapter.format_name, (path,))
        tables = adapter.ingest(artifact, tmp_path / f"tables{len(profiles)}")
        profiles.append(pl.read_parquet(tables["trt_profile"]))
    expected, actual = profiles
    assert actual["name"].to_list() == expected["name"].to_list()
    averages = expected["avg_ms"].to_list()
    assert actual["avg_ms"].to_list() == pytest.approx(averages, rel=1e-5)
    assert actual["median_ms"].to_list() == actual["avg_ms"].to_list()


@pytest.mark.parametrize(
    ("run", "total_ms", "layers", "queries", "low_precision_pct"),
    [
        ("resnet50_fp32", 2.24731723, 154, 1563, 0.0),
        ("resnet50_fp16", 0.97040653, 152, 4887, 100.0),
    ],
)
def test_real_trtexec_run_reports_layers_and_queries(
    tmp_path: pathlib.Path,
    run: str,
    total_ms: float,
    layers: int,
    queries: int,
    low_precision_pct: float,
) -> None:
    report = cta.analyze(
        _real_run(run), cache_dir=tmp_path / "cache", label="run"
    )
    fusion = _summary_by_metric(report, "layer_fusion")
    assert fusion["total_layer_ms"]["run"] == pytest.approx(total_ms)
    assert fusion["layer_count"]["run"] == layers
    assert fusion["low_precision_layer_pct"]["run"] == low_precision_pct
    assert (
        _summary_by_metric(report, "latency")["total_steps"]["run"] == queries
    )


def test_trtexec_engine_null_metadata(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "engine.json"
    path.write_text(
        json.dumps(
            {
                "Layers": [
                    {
                        "Name": None,
                        "LayerType": None,
                        "ParameterType": "Convolution",
                        "Precision": "FP16",
                        "TacticName": None,
                        "TacticValue": 0,
                    },
                    {
                        "Name": "relu",
                        "LayerType": None,
                        "ParameterType": None,
                        "TacticValue": None,
                    },
                ]
            }
        )
    )
    adapter = trt_reader.TrtEngineInfoAdapter()
    artifact = models.TraceArtifact(adapter.format_name, (path,))
    tables = adapter.ingest(artifact, tmp_path / "tables")
    layers = pl.read_parquet(tables["trt_engine"])
    assert layers.select("name", "layer_type", "tactic").rows() == [
        ("", "Convolution", "0"),
        ("relu", "Unknown", ""),
    ]


@pytest.mark.parametrize(
    ("layer", "expected"),
    [
        ({"ParameterType": None, "Inputs": [{"Datatype": "FP8"}]}, "FP8"),
        ({"Inputs": [{"Format/Datatype": None, "Datatype": "INT8"}]}, "INT8"),
        (
            {"Inputs": [{"Datatype": None}], "Outputs": [{"Datatype": "BF16"}]},
            "BF16",
        ),
        ({"Precision": None, "ParameterType": None}, "UNKNOWN"),
    ],
)
def test_trtexec_null_precision_falls_back(
    layer: dict[str, Any], expected: str
) -> None:
    assert trt_reader._extract_trt_precision(layer) == expected


@pytest.mark.parametrize(
    ("ports", "expected"),
    [
        (
            {"Inputs": [{"Format/Datatype": "Row major linear FP16 format"}]},
            "FP16",
        ),
        ({"Inputs": [{"Datatype": "Half"}]}, "FP16"),
        ({"Inputs": [], "Outputs": [{"Datatype": "Float"}]}, "FP32"),
        ({}, "UNKNOWN"),
    ],
)
def test_trtexec_layer_kind_is_not_a_precision(
    ports: dict[str, Any], expected: str
) -> None:
    layer = {
        "LayerType": "CaskConvolution",
        "ParameterType": "Convolution",
        **ports,
    }
    assert trt_reader._extract_trt_precision(layer) == expected


def test_jtop_multicore_nano_fallback_and_bundle_joules_per_query(
    tmp_path: pathlib.Path,
) -> None:
    cache_dir = tmp_path / ".cache"
    max_n_dir = tmp_path / "orin_max_n"
    efficient_dir = tmp_path / "orin_efficient"

    # Baseline: 5 s at 20 W = 100 J over 100 queries, so 1000 mJ per query,
    # and a thermal throttle at 88 C.
    jtop.write_trace(
        max_n_dir / "jtop.json",
        duration_s=5,
        num_cores=12,
        power_mw=20_000.0,
        temp_c=88.0,
    )
    trtexec.write_timing(max_n_dir / "times.json", queries=100, compute_ms=2.0)

    # Candidate: 5 s at 10 W = 50 J over 100 queries, so 500 mJ per query (50%
    # less energy per query), and no temperature sensor (as on a Jetson Nano).
    jtop.write_trace(
        efficient_dir / "jtop.json",
        duration_s=5,
        num_cores=4,
        power_mw=10_000.0,
        temp_c=None,
    )
    trtexec.write_timing(
        efficient_dir / "times.json", queries=100, compute_ms=1.5
    )

    report = cta.compare(max_n_dir, efficient_dir, cache_dir=cache_dir)
    energy = _summary_by_metric(report, "energy")
    assert energy["total_energy_j"]["baseline"] == pytest.approx(100.0)
    assert energy["total_energy_j"]["candidate"] == pytest.approx(50.0)
    assert energy["avg_power_w"]["baseline"] == pytest.approx(20.0)
    assert energy["energy_per_query_mj"]["baseline"] == pytest.approx(1000.0)
    assert energy["energy_per_query_mj"]["candidate"] == pytest.approx(500.0)
    assert energy["queries_per_joule"]["delta_pct"] == pytest.approx(100.0)
    assert report.diagnoses[0].baseline_regime == "Thermal/Power-Throttled"


@pytest.mark.parametrize(
    "times",
    [
        [1000.0, None, None, 1009.0, 1014.0],
        [1700000000000, None, None, 1700000009000, 1700000014000],
        [
            "2026-01-01T00:00:00Z",
            None,
            None,
            "2026-01-01T00:00:09Z",
            "2026-01-01T00:00:14Z",
        ],
    ],
)
def test_jtop_missing_timestamps(times: list[Any]) -> None:
    records = [
        {"time": time, "Power TOT": power, "power_unit": "W"}
        for time, power in zip(times, [2, 8, 4, 6, 2], strict=True)
    ]
    samples = jtop_reader._samples_frame(records, device=0)
    assert samples["elapsed_s"].to_list() == pytest.approx([0, 3, 6, 9, 14])
    assert samples["cumulative_energy_j"].to_list() == pytest.approx(
        [0, 15, 33, 48, 68]
    )


def test_jtop_gated_sensors_and_late_cores() -> None:
    records: list[dict[str, Any]] = [
        {"CPU1": 20, "Power TOT": 10000, "time": 0},
        {
            "CPU1": "OFF",
            "CPU2": 50,
            "GPU": "OFF",
            "RAM": "OFF",
            "SWAP": "OFF",
            "GPU_MEM": "OFF",
            "Temp gpu": "OFF",
            "Power TOT": "OFF",
            "Power GPU": "",
            "time": 2,
        },
        {"CPU2": 30, "GPU": "42", "Power TOT": 12000, "time": None},
    ]
    samples = jtop_reader._samples_frame(records, device=0)
    assert samples["cpu_util_pct"].to_list() == [20, 50, 30]
    assert samples["gpu_util_pct"].to_list() == [0, 0, 42]
    assert samples["elapsed_s"].to_list() == [0, 2, 2]
    assert samples["cumulative_energy_j"].to_list() == [0, 10, 10]
    assert samples["power_gpu_w"].to_list() == [0, 0, 0]
