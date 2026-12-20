"""Tests for the Parquet cache and in-memory table session."""

from __future__ import annotations

import os
import pathlib
import threading

import polars as pl
import pytest

from cta import models
from cta.adapters import common
from cta.ingest import cache

_DIGEST = "ab" * 16


class _BlockingAdapter:
    format_name = "fake"
    version = "1.0"

    def __init__(self, barrier: threading.Barrier) -> None:
        self._barrier = barrier

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        paths = common.write_tables(out_dir, {"demo": pl.DataFrame({"x": [1]})})
        self._barrier.wait(timeout=10)
        self._barrier.wait(timeout=10)
        return paths


class _FailingAdapter:
    format_name = "fake"
    version = "1.0"

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        common.write_tables(out_dir, {"demo": pl.DataFrame({"x": [1]})})
        raise RuntimeError("ingest failed")


class _WritingAdapter:
    format_name = "fake"
    version = "1.0"

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        return common.write_tables(
            out_dir, {"demo": pl.DataFrame({"x": [1, 2]})}
        )


class _RacingAdapter:
    format_name = "fake"
    version = "1.0"

    def __init__(self, rival: cache.CacheStore) -> None:
        self._rival = rival

    def detect(self, path: pathlib.Path) -> bool:
        return False

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        paths = common.write_tables(
            out_dir, {"demo": pl.DataFrame({"x": [1, 2]})}
        )
        rival = threading.Thread(
            target=self._rival.get_or_ingest,
            args=(artifact, _WritingAdapter()),
        )
        rival.start()
        rival.join(timeout=10)
        return paths


def _artifact() -> models.TraceArtifact:
    return models.TraceArtifact(format="fake", paths=(), digest=_DIGEST)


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


def test_entry_is_hidden_until_concurrent_ingests_finish(
    tmp_path: pathlib.Path,
) -> None:
    barrier = threading.Barrier(3)
    adapter = _BlockingAdapter(barrier)
    stores = [cache.CacheStore(tmp_path), cache.CacheStore(tmp_path)]
    results: list[dict[str, pathlib.Path]] = []
    errors: list[BaseException] = []

    def run(store: cache.CacheStore) -> None:
        try:
            results.append(store.get_or_ingest(_artifact(), adapter))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(s,)) for s in stores]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=10)
    entry_dir = stores[0].entry_dir(_DIGEST)
    assert not entry_dir.exists() or not any(entry_dir.iterdir())
    barrier.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(results) == 2
    for paths in results:
        assert paths["demo"].parent == entry_dir
        assert pl.read_parquet(paths["demo"])["x"].to_list() == [1]
    assert sorted(p.name for p in entry_dir.parent.iterdir()) == [_DIGEST]
    assert stores[0].status()["entries"] == 1


def test_failed_ingest_leaves_no_entry_or_staging(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    with pytest.raises(RuntimeError, match="ingest failed"):
        store.get_or_ingest(_artifact(), _FailingAdapter())
    assert list(store.entry_dir(_DIGEST).parent.iterdir()) == []
    assert store.status()["entries"] == 0


def test_ingest_replaces_an_entry_with_missing_tables(
    tmp_path: pathlib.Path,
) -> None:
    store = cache.CacheStore(tmp_path)
    entry_dir = store.entry_dir(_DIGEST)
    entry_dir.mkdir(parents=True)
    (entry_dir / "_meta.json").write_text(
        '{"tables": {"demo": "demo.parquet"}}'
    )
    paths = store.get_or_ingest(_artifact(), _WritingAdapter())
    assert pl.read_parquet(paths["demo"])["x"].to_list() == [1, 2]


def test_cached_tables_stay_in_session_ram_under_entry_paths(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)
    store = cache.CacheStore(tmp_path)
    with cache.table_session() as session:
        paths = store.get_or_ingest(_artifact(), _WritingAdapter())
        assert cache.read_table(paths["demo"])["x"].to_list() == [1, 2]
        assert read_calls == 0
        assert list(session._tables) == [paths["demo"].resolve()]


def test_losing_a_race_returns_the_winners_tables_from_ram(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)
    store = cache.CacheStore(tmp_path)
    rival = cache.CacheStore(tmp_path)
    with cache.table_session():
        paths = store.get_or_ingest(_artifact(), _RacingAdapter(rival))
        assert paths["demo"].parent == store.entry_dir(_DIGEST)
        assert cache.read_table(paths["demo"])["x"].to_list() == [1, 2]
        assert read_calls == 0
    entry_dir = store.entry_dir(_DIGEST)
    assert sorted(p.name for p in entry_dir.parent.iterdir()) == [_DIGEST]
    assert sorted(p.name for p in entry_dir.iterdir()) == [
        "_meta.json",
        "demo.parquet",
    ]


def test_staged_meta_is_never_counted_as_an_entry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = cache.CacheStore(tmp_path)
    counts: list[int] = []
    real_replace = os.replace

    def recording_replace(src: pathlib.Path, dst: pathlib.Path) -> None:
        counts.append(store.status()["entries"])
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    store.get_or_ingest(_artifact(), _WritingAdapter())
    assert counts == [0, 0]
    assert store.status()["entries"] == 1
