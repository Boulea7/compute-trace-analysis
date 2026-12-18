"""Tests for shared adapter utilities (``common`` and ``_arrow``)."""

from __future__ import annotations

import pathlib

import numpy as np
import polars as pl
import pytest

from cta.adapters import _arrow
from cta.adapters import common


def test_strings_from_ends_arrow_roundtrip_and_validation() -> None:
    for texts in (
        [],
        [""],
        ["", "alpha", "beta_123", "日本語🚀", ""],
        [f"kernel_{i}" for i in range(5000)],
    ):
        buf = bytearray()
        ends: list[int] = []
        for text in texts:
            buf.extend(text.encode("utf-8"))
            ends.append(len(buf))
        series = common.strings_from_ends(
            np.asarray(ends, dtype=np.uint64),
            np.frombuffer(buf, dtype=np.uint8),
        )
        assert series.dtype == pl.String
        assert series.to_list() == texts

    with pytest.raises(ValueError, match="offsets"):
        _arrow.LargeStringArray(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)
        )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Names that encode a rank.
        ("x_rank3.sqlite", 3),
        ("coll_n4_plain_rank3.sqlite", 3),
        ("kineto_trace_0_rank0.json.gz", 0),
        ("report-rank12.nsys-rep", 12),
        ("trace.rank10.et", 10),
        ("trace.r3.json", 3),
        ("t.0.et", 0),
        ("workload.15.et", 15),
        ("llama3.1_rank2.nsys-rep", 2),
        ("rank1.1712345678901234567.pt.trace.json", 1),
        # Names that do not (issue #10): the fallback is used.
        ("worker0.1712345678901234567.pt.trace.json", 7),
        ("host_1234.1712345678901234567.pt.trace.json.gz", 7),
        ("llama3.1.nsys-rep", 7),
        ("llama3.1.sqlite", 7),
        ("trace.20250101.sqlite", 7),
        ("trace.20250101.et", 7),
        ("34ed0ceea7da.trace.json.gz", 7),
        ("single_fp16.sqlite", 7),
        # A rank too large for the Int32 rank columns.
        ("x_rank99999999999.json", 7),
        ("x.r1712345678901234567.json", 7),
    ],
)
def test_infer_rank_reads_only_explicit_ranks(name: str, expected: int) -> None:
    assert common.infer_rank(pathlib.Path(name), 7) == expected
