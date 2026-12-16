"""Tests for the Parquet cache and in-memory table session."""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

from cta.adapters import common
from cta.ingest import cache


def test_table_session_serves_ingested_tables_from_ram(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)

    with cache.table_session():
        paths = common.write_tables(tmp_path / "t", {"demo": df})
        loaded = cache.read_table(paths["demo"])
        assert loaded.equals(df)
        assert read_calls == 0

    with cache.table_session():
        loaded1 = cache.read_table(paths["demo"])
        loaded2 = cache.read_table(paths["demo"])
        assert loaded1.equals(df) and loaded2.equals(df)
        assert read_calls == 1
