"""Regressions for the state handling of the trace readers.

Covers Kineto JSON punctuation/chunking/gzip truncation and numeric overflow
handling in Kineto and Chakra host execution traces.
"""

from __future__ import annotations

import gzip
import json
import pathlib

import polars as pl
import pytest

from cta import models
from cta.adapters.chakra import reader as chakra_reader
from cta.adapters.kineto import _parser as kineto_parser

EVENT = {
    "ph": "X",
    "cat": "kernel",
    "name": "k",
    "ts": 1,
    "dur": 5,
    "pid": 0,
    "tid": 1,
}


def _kineto(text: str, tmp_path: pathlib.Path, chunk: int) -> int:
    path = tmp_path / "t.json"
    path.write_text(text)
    result = kineto_parser.read_kineto(
        str(path), threads=2, chunk_bytes=chunk, block_bytes=5
    )
    return len(result["gpu_start"])


@pytest.mark.parametrize("chunk", [64, 1 << 20])
@pytest.mark.parametrize(
    "body",
    [
        "[EV,]",
        "[EV,EV,]",
        "[,EV]",
        "[EV,,EV]",
        "[EV EV]",
    ],
)
def test_a_bad_comma_in_the_events_is_refused_at_any_chunk_size(
    tmp_path: pathlib.Path, body: str, chunk: int
) -> None:
    text = '{"traceEvents":' + body.replace("EV", json.dumps(EVENT)) + "}"

    with pytest.raises(ValueError):
        _kineto(text, tmp_path, chunk)


@pytest.mark.parametrize("chunk", [64, 1 << 20])
@pytest.mark.parametrize(
    "template",
    [
        '"abc"{"traceEvents":[EV]}',
        '{"traceEvents":[EV]},',
        '{"traceEvents":[EV]}:',
        '{"traceEvents":[EV]}"abc"',
        '{"traceEvents":[EV],"traceEvents":[EV]}',
    ],
)
def test_data_outside_the_trace_object_is_refused(
    tmp_path: pathlib.Path, template: str, chunk: int
) -> None:
    with pytest.raises(ValueError):
        _kineto(template.replace("EV", json.dumps(EVENT)), tmp_path, chunk)


@pytest.mark.parametrize("chunk", [64, 200, 1 << 20])
def test_a_good_trace_is_read_alike_at_every_chunk_size(
    tmp_path: pathlib.Path, chunk: int
) -> None:
    events = [dict(EVENT, name=f"k{i}", ts=i * 10) for i in range(40)]
    text = json.dumps({"traceEvents": events, "other": [1, 2, 3]})

    assert _kineto(text, tmp_path, chunk) == 40
    assert _kineto(json.dumps(events), tmp_path, chunk) == 40
    assert _kineto('{"traceEvents": [ ]}', tmp_path, chunk) == 0


def _gzip_trace() -> bytes:
    events = [dict(EVENT, name=f"k{i}", ts=i * 10) for i in range(2000)]
    return gzip.compress(json.dumps({"traceEvents": events}).encode())


def _read_gz(data: bytes, tmp_path: pathlib.Path) -> int:
    path = tmp_path / "t.json.gz"
    path.write_bytes(data)
    out = kineto_parser.read_kineto(
        str(path), threads=1, chunk_bytes=4096, block_bytes=1000
    )
    return len(out["gpu_start"])


def test_a_whole_gzip_file_is_read(tmp_path: pathlib.Path) -> None:
    assert _read_gz(_gzip_trace(), tmp_path) == 2000


@pytest.mark.parametrize("cut", ["mid", "trailer", "crc"])
def test_a_gzip_file_cut_short_is_an_error(
    tmp_path: pathlib.Path, cut: str
) -> None:
    packed = _gzip_trace()
    data = {
        "mid": packed[: len(packed) // 2],
        "trailer": packed[:-8],
        "crc": packed[:-4],
    }[cut]

    with pytest.raises((ValueError, RuntimeError)):
        _read_gz(data, tmp_path)


@pytest.mark.parametrize("value", ["1e300", '"nan"', '"inf"', "9e18"])
@pytest.mark.parametrize("field", ["ts", "dur"])
def test_a_kineto_time_that_does_not_fit_in_nanoseconds_is_refused(
    tmp_path: pathlib.Path, field: str, value: str
) -> None:
    event = json.dumps(EVENT).replace(
        f'"{field}": {EVENT[field]}', f'"{field}": {value}'
    )
    assert value in event
    path = tmp_path / "t.json"
    path.write_text('{"traceEvents":[' + event + "]}")

    with pytest.raises(ValueError, match="ts and dur"):
        kineto_parser.read_kineto(
            str(path), threads=1, chunk_bytes=1 << 20, block_bytes=1 << 20
        )


def test_a_host_trace_number_that_does_not_fit_in_an_int64_takes_its_default(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "host.json"
    path.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": 1,
                        "name": "aten::mm",
                        "dur_us": 1e300,
                        "comm_bytes": 1e300,
                    },
                    {
                        "id": 2,
                        "name": "aten::mm",
                        "dur_us": 10.0,
                        "data_deps": [1],
                    },
                ]
            }
        )
    )
    artifact = models.TraceArtifact(
        format="chakra_host", paths=(path,), world_size=1
    )
    tables = chakra_reader.ChakraHostAdapter().ingest(artifact, tmp_path / "o")
    nodes = pl.read_parquet(tables["nodes"])
    assert nodes["size_bytes"].to_list() == [0, 0]
    assert nodes["duration_ns"].to_list() == [0, 10_000]
