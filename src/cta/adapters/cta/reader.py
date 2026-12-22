"""Canonical CTA Parquet RunBundle adapter (``cta_profile.json``).

A canonical CTA bundle is written by ``cta profile`` / ``cta.profile(...)``
and stores normalized Parquet tables alongside a ``cta_profile.json`` manifest
that records each table's relative path, row count and BLAKE2b digest.
"""

from __future__ import annotations

import pathlib
import re
import shutil
from typing import Any

import orjson
import polars as pl

from cta import models
from cta import plugins
from cta.adapters import common

MANIFEST_NAME = "cta_profile.json"
SCHEMA_VERSION = 1

_TABLE_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def is_table_name(name: str) -> bool:
    """Returns whether ``name`` is safe to use as a table's file name."""
    return _TABLE_NAME_RE.fullmatch(name) is not None


def _load_manifest(path: pathlib.Path) -> dict[str, Any]:
    """Reads and validates a canonical ``cta_profile.json`` manifest."""
    try:
        payload = orjson.loads(path.read_bytes())
    except (OSError, orjson.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid CTA profile manifest '{path}': {exc}"
        ) from exc
    if (
        not isinstance(payload, dict)
        or "cta_profile_version" not in payload
        or not isinstance(payload.get("tables"), dict)
    ):
        raise ValueError(
            f"Malformed CTA profile manifest '{path}': expected "
            "'cta_profile_version' and 'tables' object."
        )
    for name in payload["tables"]:
        if not is_table_name(str(name)):
            raise ValueError(
                f"Malformed CTA profile manifest '{path}': invalid table "
                f"name {name!r}."
            )
    return payload


def _resolve_table_path(
    manifest_path: pathlib.Path, table_name: str, entry: Any
) -> pathlib.Path:
    """Resolves a table entry inside a manifest to an existing Parquet path."""
    if isinstance(entry, str):
        rel_path = entry
    elif isinstance(entry, dict) and isinstance(entry.get("path"), str):
        rel_path = entry["path"]
    else:
        raise ValueError(
            f"Malformed table entry '{table_name}' in '{manifest_path}'."
        )
    resolved = (manifest_path.parent / rel_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Table '{table_name}' referenced by '{manifest_path}' not found: "
            f"{resolved}"
        )
    return resolved


@plugins.register_adapter("cta", version="1.1")
class CtaBundleAdapter:
    """Reads canonical CTA Parquet bundles (``cta_profile.json``).

    Attributes:
        format_name: The registered format name, ``"cta"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "cta"
    version = "1.1"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether ``path`` is a canonical CTA profile manifest.

        Args:
            path: The candidate file.

        Returns:
            True for a JSON file containing ``"cta_profile_version"`` and
            ``"tables"``.
        """
        if path.suffix.lower() != ".json":
            return False
        head = common.peek_text(path, 4096)
        return '"cta_profile_version"' in head and '"tables"' in head

    def referenced_paths(
        self, artifact: models.TraceArtifact
    ) -> list[pathlib.Path]:
        """Returns the Parquet tables the artifact's manifests list.

        The ingest cache hashes these with the manifests, so editing a table
        invalidates the cached copy.

        Args:
            artifact: The CTA bundle manifest artifact.

        Returns:
            The resolved table paths, in manifest order.

        Raises:
            FileNotFoundError: A referenced Parquet table does not exist.
            ValueError: A manifest file is malformed.
        """
        paths: list[pathlib.Path] = []
        for manifest_path in sorted(artifact.paths):
            manifest = _load_manifest(manifest_path)
            for table_name, entry in manifest["tables"].items():
                paths.append(
                    _resolve_table_path(manifest_path, table_name, entry)
                )
        return paths

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Copies or concatenates canonical bundle Parquet tables into cache.

        For a single manifest, each table Parquet file is copied into
        ``out_dir`` so the original bundle directory is never mutated or moved
        by the cache store. For multiple manifests (e.g. multi-shard globs),
        tables with the same name are concatenated.

        Args:
            artifact: The CTA bundle manifest artifact to read.
            out_dir: Cache directory to populate with ``<table>.parquet``.

        Returns:
            Table name -> path of the Parquet file inside ``out_dir``.

        Raises:
            FileNotFoundError: A referenced Parquet table does not exist.
            ValueError: A manifest file is malformed.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted(artifact.paths)
        if len(paths) == 1:
            manifest_path = paths[0]
            manifest = _load_manifest(manifest_path)
            result: dict[str, pathlib.Path] = {}
            for table_name, entry in manifest["tables"].items():
                src = _resolve_table_path(manifest_path, table_name, entry)
                dst = out_dir / f"{table_name}.parquet"
                shutil.copy2(src, dst)
                result[str(table_name)] = dst
            return result

        frames_by_table: dict[str, list[pl.DataFrame]] = {}
        for manifest_path in paths:
            manifest = _load_manifest(manifest_path)
            for table_name, entry in manifest["tables"].items():
                src = _resolve_table_path(manifest_path, table_name, entry)
                frames_by_table.setdefault(str(table_name), []).append(
                    pl.read_parquet(src, glob=False)
                )
        merged = {
            table_name: (
                frames[0]
                if len(frames) == 1
                else pl.concat(frames, how="vertical_relaxed")
            )
            for table_name, frames in frames_by_table.items()
        }
        return common.write_tables(out_dir, merged)
