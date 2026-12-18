"""Downloads the real profiler captures that some tests read.

The captures are kept in a Hugging Face dataset rather than in git.
``tests/real_traces.json`` pins the dataset revision and lists every file
with its size and SHA-256. Files are saved under ``tests/data_real/`` (ignored
by git) at the same relative paths. A file already there with the right hash
is not downloaded again. Tests that need a missing capture are skipped.

usage: python scripts/fetch_real_traces.py [--dest DIR] [PATH_PREFIX ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "real_traces.json"
DEST = ROOT / "tests" / "data_real"
URL = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"
_CHUNK = 1 << 20


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _selected(rel: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    return any(
        rel == p or rel.startswith(p.rstrip("/") + "/") for p in prefixes
    )


def _check_relative(rel: str) -> None:
    path = pathlib.PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"manifest path {rel!r} is not a plain relative path")


def fetch(
    manifest: pathlib.Path = MANIFEST,
    dest: pathlib.Path = DEST,
    prefixes: tuple[str, ...] = (),
    url: str = URL,
) -> list[str]:
    """Downloads the manifest's files that are missing or differ under dest.

    Args:
        manifest: The JSON manifest with ``dataset``, ``revision`` and
            ``files`` (relative path to ``{"bytes": int, "sha256": str}``).
        dest: The directory the files are saved under.
        prefixes: Only files equal to or under these relative paths; all
            files when empty.
        url: The download URL, with ``{dataset}``, ``{revision}`` and
            ``{path}`` fields.

    Returns:
        The relative paths that were downloaded.

    Raises:
        ValueError: A path in the manifest leaves dest, or a download does not
            match its size or hash. The bad download is removed.
    """
    spec = json.loads(manifest.read_text())
    fetched: list[str] = []
    for rel, meta in sorted(spec["files"].items()):
        _check_relative(rel)
        if not _selected(rel, prefixes):
            continue
        target = dest / rel
        if (
            target.is_file()
            and target.stat().st_size == meta["bytes"]
            and _sha256(target) == meta["sha256"]
        ):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        source = url.format(
            dataset=spec["dataset"],
            revision=spec["revision"],
            path=urllib.parse.quote(rel),
        )
        digest = hashlib.sha256()
        size = 0
        try:
            with (
                urllib.request.urlopen(source, timeout=60) as resp,
                part.open("wb") as out,
            ):
                while chunk := resp.read(_CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
                    out.write(chunk)
            got = digest.hexdigest()
            if size != meta["bytes"] or got != meta["sha256"]:
                raise ValueError(
                    f"{rel}: got {size} bytes with SHA-256 {got}, expected"
                    f" {meta['bytes']} bytes with {meta['sha256']}"
                )
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        fetched.append(rel)
        print(f"fetched {rel} ({size / 1e6:.1f} MB)", flush=True)
    return fetched


def main(argv: list[str] | None = None) -> int:
    """Fetches the files named on the command line, or all of them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=pathlib.Path, default=DEST)
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    parser.add_argument("prefixes", nargs="*", help="e.g. f or e/kineto")
    args = parser.parse_args(argv)
    fetched = fetch(args.manifest, args.dest, tuple(args.prefixes))
    print(f"{len(fetched)} downloaded; {args.dest} is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
