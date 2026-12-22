"""Canonical CTA RunBundle writer, output directory checks and cleanup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime as datetime_module
import hashlib
import os
import pathlib
import re
import shutil
import tempfile
from typing import Any

import orjson
import polars as pl
import yaml

from cta.adapters.cta import reader as cta_reader
from cta.profiling import base

_DEFAULT_ROOT = pathlib.Path("cta_profiles")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HASH_CHUNK = 262144


def _slugify(text: str) -> str:
    """Returns a filesystem-safe directory slug."""
    cleaned = _SLUG_RE.sub("_", text.strip()).strip("._-")
    return cleaned or "profile"


def _file_digest(path: pathlib.Path) -> str:
    """Computes a 16-byte hex BLAKE2b digest of ``path``."""
    hasher = hashlib.blake2b(digest_size=16)
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()


def _to_yaml_safe(value: Any) -> Any:
    """Converts Python objects into primitives safe for ``yaml.safe_dump``."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_yaml_safe(item) for item in value]
    if callable(value):
        return getattr(value, "__qualname__", repr(value))
    return str(value)


def _parquet_row_count(path: pathlib.Path) -> int:
    """Returns the row count of a Parquet file without loading columns."""
    return int(
        pl.scan_parquet(path, glob=False).select(pl.len()).collect().item()
    )


def resolve_out_dir(
    out_dir: str | pathlib.Path | None,
    *,
    profiler: str,
    label: str | None,
    overwrite: bool,
) -> tuple[pathlib.Path, bool]:
    """Resolves and validates the target output directory before profiling.

    Args:
        out_dir: Explicit output directory, or None to generate a timestamped
            directory under ``./cta_profiles/``.
        profiler: Primary profiler name (used in the default directory name).
        label: Optional run label (preferred over ``profiler`` in default).
        overwrite: If True, allows writing into a non-empty ``out_dir``.

    Returns:
        ``(resolved_dir, existed_before)``.

    Raises:
        FileExistsError: An explicit ``out_dir`` exists as a file, or is a
            non-empty directory and ``overwrite`` is False.
    """
    if out_dir is None:
        stamp = datetime_module.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{_slugify(label or profiler)}_{stamp}"
        candidate = _DEFAULT_ROOT / stem
        suffix = 1
        while candidate.exists():
            candidate = _DEFAULT_ROOT / f"{stem}_{suffix}"
            suffix += 1
        return candidate.resolve(), False

    target = pathlib.Path(out_dir).resolve()
    if target.exists():
        if not target.is_dir():
            raise FileExistsError(
                f"Output path exists and is not a directory: {target}"
            )
        if any(target.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {target} "
                "(pass --overwrite / overwrite=True to replace it)."
            )
        return target, True
    return target, False


def _copy_raw_tree(
    raw_dir: pathlib.Path | None, dst_raw_dir: pathlib.Path
) -> tuple[pathlib.Path, ...]:
    """Copies captured raw files from ``raw_dir`` into ``dst_raw_dir``.

    Files already in ``dst_raw_dir`` stay, unless a new file has their name.
    """
    if raw_dir is None or not raw_dir.exists():
        return ()
    raw_files = sorted(path for path in raw_dir.rglob("*") if path.is_file())
    if not raw_files:
        return ()
    dst_raw_dir.mkdir(parents=True, exist_ok=True)
    copied: list[pathlib.Path] = []
    for src in raw_files:
        rel = src.relative_to(raw_dir)
        dst = dst_raw_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
    return tuple(copied)


def _previous_bundle_files(
    out_dir: pathlib.Path,
) -> tuple[set[pathlib.Path], set[pathlib.Path]]:
    """Returns the table and raw files of a bundle already in ``out_dir``.

    Only files the old manifest and ``bundle.yaml`` list are returned, so that
    replacing a bundle never deletes anything CTA did not write.
    """
    recorded: dict[str, list[Any]] = {"tables": [], "raw": []}
    try:
        manifest = orjson.loads(
            (out_dir / cta_reader.MANIFEST_NAME).read_bytes()
        )
        recorded["tables"] = [
            entry["path"] for entry in manifest["tables"].values()
        ]
        meta = yaml.safe_load(
            (out_dir / "bundle.yaml").read_text(encoding="utf-8")
        )
        recorded["raw"] = list(meta.get("raw_files", ()))
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ):
        pass  # no earlier bundle, or an unreadable one: delete nothing
    found: dict[str, set[pathlib.Path]] = {"tables": set(), "raw": set()}
    for folder, names in recorded.items():
        for name in names:
            path = (out_dir / str(name)).resolve()
            if path.is_relative_to(out_dir / folder) and path.is_file():
                found[folder].add(path)
    return found["tables"], found["raw"]


def _remove_empty_dirs(root: pathlib.Path) -> None:
    """Removes ``root`` and the folders under it that hold no files."""
    if not root.is_dir():
        return
    for folder in sorted(root.rglob("*"), reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    if not any(root.iterdir()):
        root.rmdir()


def _replace_text(path: pathlib.Path, data: bytes) -> None:
    """Writes ``data`` to ``path`` atomically."""
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)


def write_canonical_bundle(
    out_dir: pathlib.Path,
    tables: Mapping[str, base.TableOutput],
    *,
    label: str,
    profiler: str,
    sidecar: str | None,
    command: Sequence[str] | None,
    duration_s: float,
    options: Mapping[str, Any],
    profiler_args: Sequence[str],
    metadata: Mapping[str, Any] | None,
    raw_dir: pathlib.Path,
    keep_raw: bool,
    world_size: int = 1,
    sidecar_raw_dir: pathlib.Path | None = None,
) -> tuple[dict[str, pathlib.Path], tuple[pathlib.Path, ...], dict[str, Any]]:
    """Writes ``tables/*.parquet``, ``cta_profile.json`` and ``bundle.yaml``.

    Args:
        out_dir: Target RunBundle directory.
        tables: Table name -> Polars DataFrame or Parquet file path.
        label: Display label for the run bundle.
        profiler: Primary profiler name.
        sidecar: Optional sidecar profiler name.
        command: Wrapped subprocess argv, or None for in-process sessions.
        duration_s: Elapsed wall-clock duration in seconds.
        options: Structured profiler options used for capture.
        profiler_args: Extra raw CLI arguments passed to the profiler.
        metadata: Extra user-supplied bundle metadata.
        raw_dir: Staging directory holding raw profiler files.
        keep_raw: If True, copy raw files into ``<out_dir>/raw/``.
        world_size: Number of ranks covered by the capture.
        sidecar_raw_dir: Staging directory holding raw sidecar files, kept
            under ``<out_dir>/raw/sidecar/``.

    Returns:
        ``(table_paths, raw_paths, bundle_metadata)``.

    Raises:
        ValueError: ``tables`` is empty (the profiler produced no tables).
    """
    if not tables:
        raise ValueError(
            f"Profiler '{profiler}' produced no CTA tables to write."
        )

    for table_name in tables:
        if not cta_reader.is_table_name(table_name):
            raise ValueError(f"Invalid CTA table name: {table_name!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    old_tables, old_raw = _previous_bundle_files(out_dir)
    tables_dir = out_dir / "tables"

    written_paths: dict[str, pathlib.Path] = {}
    manifest_tables: dict[str, dict[str, Any]] = {}
    # Every table is built aside first: a failure leaves ``out_dir`` as it was.
    with tempfile.TemporaryDirectory(prefix=".cta_tmp_", dir=out_dir) as tmp:
        staged_paths: dict[str, pathlib.Path] = {}
        for table_name, value in sorted(tables.items()):
            staged = pathlib.Path(tmp) / f"{table_name}.parquet"
            if isinstance(value, pl.DataFrame):
                value.write_parquet(staged, compression="lz4")
                row_count = value.height
            else:
                shutil.copy2(pathlib.Path(value).resolve(), staged)
                row_count = _parquet_row_count(staged)
            staged_paths[table_name] = staged
            manifest_tables[table_name] = {
                "path": f"tables/{table_name}.parquet",
                "rows": row_count,
                "digest": _file_digest(staged),
            }
        tables_dir.mkdir(exist_ok=True)
        for table_name, staged in staged_paths.items():
            dst = tables_dir / f"{table_name}.parquet"
            os.replace(staged, dst)
            written_paths[table_name] = dst

    for stale in old_tables - set(written_paths.values()):
        stale.unlink(missing_ok=True)
    for stale in old_raw:
        stale.unlink(missing_ok=True)
    _remove_empty_dirs(out_dir / "raw")
    raw_paths = (
        _copy_raw_tree(raw_dir, out_dir / "raw")
        + _copy_raw_tree(sidecar_raw_dir, out_dir / "raw" / "sidecar")
        if keep_raw
        else ()
    )

    manifest_payload = {
        "cta_profile_version": cta_reader.SCHEMA_VERSION,
        "profiler": profiler,
        "sidecar": sidecar,
        "world_size": int(world_size),
        "tables": manifest_tables,
    }
    manifest_path = out_dir / cta_reader.MANIFEST_NAME
    manifest_data = orjson.dumps(manifest_payload, option=orjson.OPT_INDENT_2)

    created_at = datetime_module.datetime.now(datetime_module.UTC).isoformat()
    bundle_meta: dict[str, Any] = {
        "label": label,
        "profiler": profiler,
        "duration_s": round(float(duration_s), 6),
        "created_at": created_at,
        "tables": sorted(written_paths),
    }
    if sidecar:
        bundle_meta["sidecar"] = sidecar
    if command:
        bundle_meta["command"] = [str(part) for part in command]
    if options:
        bundle_meta["options"] = _to_yaml_safe(dict(options))
    if profiler_args:
        bundle_meta["profiler_args"] = [str(arg) for arg in profiler_args]
    if keep_raw and raw_paths:
        bundle_meta["raw_files"] = [
            str(path.relative_to(out_dir)) for path in raw_paths
        ]
    if metadata:
        bundle_meta.update(_to_yaml_safe(dict(metadata)))

    bundle_yaml_path = out_dir / "bundle.yaml"
    _replace_text(
        bundle_yaml_path,
        yaml.safe_dump(bundle_meta, sort_keys=False).encode("utf-8"),
    )
    _replace_text(manifest_path, manifest_data)
    return written_paths, raw_paths, bundle_meta


def cleanup_failed_run(
    out_dir: pathlib.Path,
    *,
    existed_before: bool,
    raw_dir: pathlib.Path,
    keep_raw: bool,
    sidecar_raw_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, ...]:
    """Cleans up output artifacts after a failed or interrupted capture.

    A directory that existed before the run keeps everything it held, an
    earlier bundle included. A directory this run created is removed. When
    ``keep_raw`` is True and raw files were captured, they are preserved under
    ``<out_dir>/raw/`` (``raw/failed_<time>/`` if ``raw/`` already exists).

    Args:
        out_dir: Target output directory.
        existed_before: Whether ``out_dir`` already existed prior to capture.
        raw_dir: Staging directory holding raw profiler files.
        keep_raw: Whether raw files should be preserved on failure.
        sidecar_raw_dir: Staging directory holding raw sidecar files.

    Returns:
        Paths of any preserved raw files (empty unless ``keep_raw`` is True).
    """
    preserved: tuple[pathlib.Path, ...] = ()
    if keep_raw and raw_dir.exists():
        dst = out_dir / "raw"
        if existed_before and dst.exists():
            stamp = datetime_module.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            dst = dst / f"failed_{stamp}"
        preserved = _copy_raw_tree(raw_dir, dst) + _copy_raw_tree(
            sidecar_raw_dir, dst / "sidecar"
        )

    if existed_before or not out_dir.exists():
        return preserved
    if not preserved:
        shutil.rmtree(out_dir, ignore_errors=True)
        return preserved
    shutil.rmtree(out_dir / "tables", ignore_errors=True)
    for stale_name in (cta_reader.MANIFEST_NAME, "bundle.yaml"):
        (out_dir / stale_name).unlink(missing_ok=True)
    return preserved
