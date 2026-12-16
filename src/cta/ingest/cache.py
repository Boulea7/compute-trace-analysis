"""Content-addressed Parquet cache and per-run in-memory table session.

Each artifact is ingested once per content digest. An entry directory holds
one Parquet file per table plus a ``_meta.json`` that lists them. During a
comparison run, :func:`table_session` caches freshly ingested and loaded
Polars DataFrames in RAM so multiple aspects share them without re-reading
Parquet files from disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import contextvars
import hashlib
import os
import pathlib
import shutil
import threading
from typing import Any

import orjson
import polars as pl

from cta import models
from cta import plugins

_FULL_HASH_LIMIT = 4 * 1024 * 1024  # 4 MiB
_INTERIOR_SAMPLES = 14
# 64 KiB samples (head, interior, tail) stand in for multi-GB files.
_SAMPLE_CHUNK = 64 * 1024
_READ_CHUNK = 262144  # 256 KiB


class TableSession:
    """Thread-safe in-memory cache of Parquet tables and slices for one run."""

    __slots__ = ("_tables", "_slices", "_lock")

    def __init__(self) -> None:
        """Initialises an empty per-run table and slice cache."""
        self._tables: dict[pathlib.Path, pl.DataFrame] = {}
        self._slices: dict[tuple[Any, ...], Any] = {}
        self._lock = threading.Lock()

    def put(self, path: pathlib.Path, df: pl.DataFrame) -> None:
        """Records an already-materialized table under its resolved path."""
        key = path.resolve()
        with self._lock:
            self._tables[key] = df

    def read(self, path: pathlib.Path) -> pl.DataFrame:
        """Returns the table from RAM if cached, else reads Parquet once."""
        key = path.resolve()
        with self._lock:
            hit = self._tables.get(key)
        if hit is not None:
            return hit
        df = pl.read_parquet(key)
        with self._lock:
            return self._tables.setdefault(key, df)

    def get_or_compute_slice(
        self, key: tuple[Any, ...], fn: Callable[[], Any]
    ) -> Any:
        """Returns a memoized step/kernel slice result for this run."""
        with self._lock:
            hit = self._slices.get(key)
        if hit is not None:
            return hit
        value = fn()
        with self._lock:
            return self._slices.setdefault(key, value)


_ACTIVE_SESSION: contextvars.ContextVar[TableSession | None] = (
    contextvars.ContextVar("cta_table_session", default=None)
)


@contextlib.contextmanager
def table_session() -> Iterator[TableSession]:
    """Activates an in-memory :class:`TableSession` for the enclosed block."""
    existing = _ACTIVE_SESSION.get()
    if existing is not None:
        yield existing
        return
    session = TableSession()
    token = _ACTIVE_SESSION.set(session)
    try:
        yield session
    finally:
        _ACTIVE_SESSION.reset(token)


def put_table(path: pathlib.Path, df: pl.DataFrame) -> None:
    """Stores ``df`` in the active run session if one is open."""
    session = _ACTIVE_SESSION.get()
    if session is not None:
        session.put(path, df)


def read_table(path: pathlib.Path) -> pl.DataFrame:
    """Reads a Parquet table, reusing the active run session when open."""
    session = _ACTIVE_SESSION.get()
    if session is not None:
        return session.read(path)
    return pl.read_parquet(path)


def active_session() -> TableSession | None:
    """Returns the currently active :class:`TableSession`, or None."""
    return _ACTIVE_SESSION.get()


def compute_artifact_digest(
    artifact: models.TraceArtifact, adapter_version: str
) -> str:
    """Computes the cache key of an artifact from its files and adapter."""
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(
        f"{artifact.format}:{adapter_version}:{artifact.world_size}".encode()
    )
    for path in sorted(artifact.paths):
        size = path.stat().st_size
        hasher.update(f"{path.name}:{size}".encode())
        with path.open("rb") as fh:
            if size <= _FULL_HASH_LIMIT:
                while chunk := fh.read(_READ_CHUNK):
                    hasher.update(chunk)
            else:
                hasher.update(fh.read(_SAMPLE_CHUNK))
                for i in range(1, _INTERIOR_SAMPLES + 1):
                    fh.seek(size * i // (_INTERIOR_SAMPLES + 1))
                    hasher.update(fh.read(_SAMPLE_CHUNK))
                fh.seek(max(0, size - _SAMPLE_CHUNK))
                hasher.update(fh.read(_SAMPLE_CHUNK))
    return hasher.hexdigest()


class CacheStore:
    """A directory of ingested trace tables, keyed by artifact digest."""

    def __init__(self, root: pathlib.Path = pathlib.Path(".cta_cache")) -> None:
        """Initialises the cache store rooted at ``root``."""
        self.root = root
        self._locks_guard = threading.Lock()
        self._digest_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, digest: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._digest_locks.get(digest)
            if lock is None:
                lock = threading.Lock()
                self._digest_locks[digest] = lock
            return lock

    def entry_dir(self, digest: str) -> pathlib.Path:
        """Returns ``<root>/<first two digest characters>/<digest>``."""
        return self.root / digest[:2] / digest

    def get_or_ingest(
        self, artifact: models.TraceArtifact, adapter: plugins.TraceAdapter
    ) -> dict[str, pathlib.Path]:
        """Returns the artifact's cached tables, ingesting them on a miss."""
        digest = artifact.digest or compute_artifact_digest(
            artifact, adapter.version
        )
        with self._lock_for(digest):
            target_dir = self.entry_dir(digest)
            meta_path = target_dir / "_meta.json"
            if meta_path.exists():
                try:
                    meta = orjson.loads(meta_path.read_bytes())
                    cached_paths = {
                        name: target_dir / file_name
                        for name, file_name in meta["tables"].items()
                    }
                except (ValueError, KeyError, AttributeError, OSError):
                    cached_paths = {}
                if cached_paths and all(
                    path.exists() for path in cached_paths.values()
                ):
                    return cached_paths

            target_dir.mkdir(parents=True, exist_ok=True)
            ingested_paths = adapter.ingest(artifact, target_dir)
            file_names: dict[str, str] = {}
            table_paths: dict[str, pathlib.Path] = {}
            for name, ingested_path in ingested_paths.items():
                parquet_path = target_dir / f"{name}.parquet"
                if ingested_path.resolve() != parquet_path.resolve():
                    shutil.move(str(ingested_path), str(parquet_path))
                file_names[name] = parquet_path.name
                table_paths[name] = parquet_path

            tmp_meta_path = meta_path.with_name(
                f"_meta.json.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            tmp_meta_path.write_bytes(
                orjson.dumps(
                    {
                        "format": artifact.format,
                        "version": adapter.version,
                        "world_size": artifact.world_size,
                        "sources": [str(path) for path in artifact.paths],
                        "tables": file_names,
                    },
                    option=orjson.OPT_INDENT_2,
                )
            )
            tmp_meta_path.replace(meta_path)
            return table_paths

    def status(self) -> dict[str, int]:
        """Returns entry count and total byte size of the cache."""
        if not self.root.exists():
            return {"entries": 0, "bytes": 0}
        meta_paths = list(self.root.glob("*/*/_meta.json"))
        total_bytes = sum(
            path.stat().st_size
            for path in self.root.rglob("*")
            if path.is_file()
        )
        return {"entries": len(meta_paths), "bytes": total_bytes}

    def clear(self) -> int:
        """Deletes the whole cache directory and returns removed entry count."""
        entry_count = self.status()["entries"]
        if self.root.exists():
            shutil.rmtree(self.root)
        return entry_count
