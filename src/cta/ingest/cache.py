"""Content-addressed Parquet cache and per-run in-memory table session.

Each artifact is ingested once per content digest. An entry directory holds
one Parquet file per table plus a ``_meta.json`` that lists them. During a
comparison run, :func:`table_session` caches freshly ingested and loaded
Polars DataFrames in RAM so multiple aspects share them without re-reading
Parquet files from disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import contextlib
import contextvars
import hashlib
import os
import pathlib
import shutil
import tempfile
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
        self._slices: dict[
            tuple[Any, ...], tuple[tuple[pl.DataFrame, ...], Any]
        ] = {}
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
        df = pl.read_parquet(key, glob=False)
        with self._lock:
            return self._tables.setdefault(key, df)

    def rekey(self, old: pathlib.Path, new: pathlib.Path) -> None:
        """Moves a cached table from ``old`` to ``new`` after a rename."""
        old_key = old.resolve()
        new_key = new.resolve()
        with self._lock:
            df = self._tables.pop(old_key, None)
            if df is not None:
                self._tables[new_key] = df

    def get_or_compute_slice(
        self,
        frames: tuple[pl.DataFrame, ...],
        options: tuple[Any, ...],
        fn: Callable[[], Any],
    ) -> Any:
        """Returns a memoized step/kernel slice result for this run.

        Args:
            frames: The frames being sliced, matched by identity.
            options: The other inputs of the slice.
            fn: Computes the slice on a miss.

        Returns:
            The slice of these frames with these options.
        """
        key = (*map(id, frames), *options)
        with self._lock:
            entry = self._slices.get(key)
        if entry is None:
            value = fn()
            with self._lock:
                # Holding the frames keeps their ids from being reused.
                entry = self._slices.setdefault(key, (frames, value))
        return entry[1]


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
    return pl.read_parquet(path, glob=False)


def active_session() -> TableSession | None:
    """Returns the currently active :class:`TableSession`, or None."""
    return _ACTIVE_SESSION.get()


def compute_artifact_digest(
    artifact: models.TraceArtifact,
    adapter_version: str,
    extra_paths: Iterable[pathlib.Path] = (),
) -> str:
    """Computes the cache key of an artifact from its files and adapter.

    Files up to 4 MiB are hashed in full. Larger files are sampled, so their
    modification time is hashed as well to catch edits between the samples.

    Args:
        artifact: The trace files to key.
        adapter_version: Version of the adapter that reads them.
        extra_paths: Other files the artifact's tables are read from, such
            as the tables a CTA bundle manifest lists.

    Returns:
        A 32-character hex digest.
    """
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(
        f"{artifact.format}:{adapter_version}:{artifact.world_size}".encode()
    )
    for path in [*sorted(artifact.paths), *sorted(extra_paths)]:
        _hash_file(hasher, path)
    return hasher.hexdigest()


def _hash_file(hasher: hashlib.blake2b, path: pathlib.Path) -> None:
    stat = path.stat()
    size = stat.st_size
    hasher.update(f"{path.name}:{size}".encode())
    with path.open("rb") as fh:
        if size <= _FULL_HASH_LIMIT:
            while chunk := fh.read(_READ_CHUNK):
                hasher.update(chunk)
            return
        hasher.update(f":{stat.st_mtime_ns}".encode())
        hasher.update(fh.read(_SAMPLE_CHUNK))
        for i in range(1, _INTERIOR_SAMPLES + 1):
            fh.seek(size * i // (_INTERIOR_SAMPLES + 1))
            hasher.update(fh.read(_SAMPLE_CHUNK))
        fh.seek(max(0, size - _SAMPLE_CHUNK))
        hasher.update(fh.read(_SAMPLE_CHUNK))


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
        """Returns the artifact's cached tables, ingesting them on a miss.

        The adapter writes into a private staging directory next to the
        entry. Its tables are then moved into the entry one by one and
        ``_meta.json`` is written last, so another process sharing the cache
        never sees an entry whose tables are incomplete.
        """
        digest = artifact.digest or compute_artifact_digest(
            artifact, adapter.version, _referenced_paths(adapter, artifact)
        )
        with self._lock_for(digest):
            target_dir = self.entry_dir(digest)
            cached_paths = _read_entry(target_dir)
            if cached_paths is not None:
                return cached_paths

            target_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = pathlib.Path(
                tempfile.mkdtemp(
                    prefix=f".{digest}.tmp.", dir=target_dir.parent
                )
            )
            try:
                ingested_paths = adapter.ingest(artifact, stage_dir)
                cached_paths = _read_entry(target_dir)
                if cached_paths is not None:
                    _rekey_session(ingested_paths, cached_paths)
                    return cached_paths
                return _publish(
                    artifact, adapter, ingested_paths, stage_dir, target_dir
                )
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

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


def _referenced_paths(
    adapter: plugins.TraceAdapter, artifact: models.TraceArtifact
) -> list[pathlib.Path]:
    referenced = getattr(adapter, "referenced_paths", None)
    if referenced is None:
        return []
    return list(referenced(artifact))


def _read_entry(target_dir: pathlib.Path) -> dict[str, pathlib.Path] | None:
    meta_path = target_dir / "_meta.json"
    try:
        meta = orjson.loads(meta_path.read_bytes())
        cached_paths = {
            name: target_dir / file_name
            for name, file_name in meta["tables"].items()
        }
    except (ValueError, KeyError, AttributeError, TypeError, OSError):
        return None
    if cached_paths and all(path.exists() for path in cached_paths.values()):
        return cached_paths
    return None


def _publish(
    artifact: models.TraceArtifact,
    adapter: plugins.TraceAdapter,
    ingested_paths: dict[str, pathlib.Path],
    stage_dir: pathlib.Path,
    target_dir: pathlib.Path,
) -> dict[str, pathlib.Path]:
    target_dir.mkdir(exist_ok=True)
    file_names: dict[str, str] = {}
    table_paths: dict[str, pathlib.Path] = {}
    for name, ingested_path in ingested_paths.items():
        parquet_path = target_dir / f"{name}.parquet"
        if not ingested_path.resolve().is_relative_to(stage_dir.resolve()):
            staged_path = stage_dir / f".{name}.parquet"
            shutil.copy2(ingested_path, staged_path)
            ingested_path = staged_path
        os.replace(ingested_path, parquet_path)
        _rekey_session({name: ingested_path}, {name: parquet_path})
        file_names[name] = parquet_path.name
        table_paths[name] = parquet_path

    staged_meta_path = stage_dir / ".meta.json"
    staged_meta_path.write_bytes(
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
    os.replace(staged_meta_path, target_dir / "_meta.json")
    return table_paths


def _rekey_session(
    old_paths: dict[str, pathlib.Path], new_paths: dict[str, pathlib.Path]
) -> None:
    session = _ACTIVE_SESSION.get()
    if session is None:
        return
    for name, old_path in old_paths.items():
        if name in new_paths:
            session.rekey(old_path, new_paths[name])
