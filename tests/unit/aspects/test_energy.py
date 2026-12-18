"""Unit tests for the ``energy`` comparison aspect."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import cta
from cta import models
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod
from tests._fixtures import jtop
from tests._fixtures import trtexec


def _energy_baseline(report: models.Report) -> dict[str, Any]:
    """Returns each energy metric's baseline value, keyed by metric name."""
    return {
        row["metric"]: row["baseline"]
        for row in report.to_polars("energy").iter_rows(named=True)
    }


def _make_jetson_run(
    run_dir: pathlib.Path, *, devices: int = 1, queries: int = 100
) -> pathlib.Path:
    """Writes one 5 s, 20 W jtop file per device and a trtexec timing file."""
    for device in range(devices):
        jtop.write_trace(
            run_dir / f"jtop_{device}.json", duration_s=5, power_mw=20_000.0
        )
    trtexec.write_timing(run_dir / "times.json", queries=queries)
    return run_dir


def _make_sample_bundle(
    tmp_path: pathlib.Path,
    name: str,
    samples: list[tuple[int, float, float, float | None]],
) -> pathlib.Path:
    """Writes a CTA bundle of ``(device, elapsed_s, watts, energy_j)`` rows."""
    rec = recorder_mod.TraceRecorder()
    for device, elapsed_s, power_w, energy_j in samples:
        rec.add_sample(
            elapsed_s,
            device=device,
            power_total_w=power_w,
            cumulative_energy_j=energy_j,
        )
    out_dir = tmp_path / name
    bundle_mod.write_canonical_bundle(
        out_dir,
        rec.to_tables(),
        label=name,
        profiler="jtop",
        sidecar=None,
        command=None,
        duration_s=5.0,
        options={},
        profiler_args=(),
        metadata=None,
        raw_dir=tmp_path / f"_raw_{name}",
        keep_raw=False,
    )
    return out_dir


@pytest.mark.parametrize(("warmup_steps", "max_steps"), [(10, 10), (200, None)])
def test_energy_per_query_uses_the_whole_run(
    tmp_path: pathlib.Path, warmup_steps: int, max_steps: int | None
) -> None:
    # 100 J over 100 queries is 1000 mJ/query, whatever the step slicing:
    # the telemetry cannot be sliced, so the query count is not either.
    run_dir = _make_jetson_run(tmp_path / "run")
    report = cta.compare(
        run_dir,
        run_dir,
        aspects=["energy"],
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        cache_dir=tmp_path / ".cache",
    )
    energy = _energy_baseline(report)
    assert energy["energy_per_query_mj"] == pytest.approx(1000.0)
    assert energy["queries_per_joule"] == pytest.approx(1.0)


def test_multi_device_peak_power_is_not_below_average(
    tmp_path: pathlib.Path,
) -> None:
    run_dir = _make_jetson_run(tmp_path / "run", devices=2)
    report = cta.compare(
        run_dir, run_dir, aspects=["energy"], cache_dir=tmp_path / ".cache"
    )
    energy = _energy_baseline(report)
    assert energy["total_energy_j"] == pytest.approx(200.0)
    assert energy["avg_power_w"] == pytest.approx(40.0)
    assert energy["peak_power_w"] == pytest.approx(40.0)


def test_energy_counter_that_does_not_start_at_zero(
    tmp_path: pathlib.Path,
) -> None:
    run_dir = _make_sample_bundle(
        tmp_path, "run", [(0, 0.0, 20.0, 500.0), (0, 5.0, 20.0, 600.0)]
    )
    report = cta.compare(
        run_dir, run_dir, aspects=["energy"], cache_dir=tmp_path / ".cache"
    )
    energy = _energy_baseline(report)
    assert energy["total_energy_j"] == pytest.approx(100.0)
    assert energy["avg_power_w"] == pytest.approx(20.0)


def test_single_sample_devices_add_their_power(tmp_path: pathlib.Path) -> None:
    run_dir = _make_sample_bundle(
        tmp_path, "run", [(0, 0.0, 20.0, None), (1, 0.0, 20.0, None)]
    )
    report = cta.compare(
        run_dir, run_dir, aspects=["energy"], cache_dir=tmp_path / ".cache"
    )
    energy = _energy_baseline(report)
    assert energy["avg_power_w"] == pytest.approx(40.0)
    assert energy["peak_power_w"] == pytest.approx(40.0)


def test_energy_does_not_depend_on_sample_order(tmp_path: pathlib.Path) -> None:
    # Timestamps 2, 0, 1 s: the reader integrates in file order and clamps
    # the backward step, so its counter reads 0, 0, 20 J.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "jtop.json").write_text(
        json.dumps(
            [
                {"time": t, "Power TOT": 20_000.0, "GPU": 50.0, "RAM": 1.0}
                for t in (2, 0, 1)
            ]
        ),
        encoding="utf-8",
    )
    trtexec.write_timing(run_dir / "times.json", queries=10)
    report = cta.compare(
        run_dir, run_dir, aspects=["energy"], cache_dir=tmp_path / ".cache"
    )
    assert _energy_baseline(report)["total_energy_j"] == pytest.approx(20.0)
