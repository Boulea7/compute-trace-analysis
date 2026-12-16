"""Tests for shared adapter utilities (``common`` and ``_arrow``)."""

from __future__ import annotations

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
