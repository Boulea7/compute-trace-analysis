"""Tests of scripts/fetch_real_traces.py and the manifest it reads."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import re
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cta_fetch_real_traces", _ROOT / "scripts" / "fetch_real_traces.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_real_traces = _load()


def _dataset(
    tmp_path: pathlib.Path, files: dict[str, bytes]
) -> tuple[pathlib.Path, str]:
    """Writes files as a local "dataset" and a manifest that lists them.

    Returns:
        The manifest path and a file:// URL template for the dataset.
    """
    remote = tmp_path / "remote"
    entries = {}
    for rel, data in files.items():
        (remote / rel).parent.mkdir(parents=True, exist_ok=True)
        (remote / rel).write_bytes(data)
        entries[rel] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"dataset": "x/y", "revision": "r", "files": entries})
    )
    return manifest, remote.as_uri() + "/{path}"


def test_fetches_missing_files_and_skips_good_ones(
    tmp_path: pathlib.Path,
) -> None:
    manifest, url = _dataset(
        tmp_path, {"e/kineto/t.json.gz": b"abc", "f/p.pb": b"defg"}
    )
    dest = tmp_path / "dest"
    fetched = fetch_real_traces.fetch(manifest, dest, url=url)
    assert fetched == ["e/kineto/t.json.gz", "f/p.pb"]
    assert (dest / "f" / "p.pb").read_bytes() == b"defg"
    assert fetch_real_traces.fetch(manifest, dest, url=url) == []
    (dest / "f" / "p.pb").write_bytes(b"xxxx")
    assert fetch_real_traces.fetch(manifest, dest, url=url) == ["f/p.pb"]
    assert (dest / "f" / "p.pb").read_bytes() == b"defg"


def test_fetches_only_the_given_prefixes(tmp_path: pathlib.Path) -> None:
    manifest, url = _dataset(
        tmp_path, {"e/kineto/t.json.gz": b"a", "ee/x": b"b", "f/p.pb": b"c"}
    )
    fetched = fetch_real_traces.fetch(
        manifest, tmp_path / "dest", ("e/",), url=url
    )
    assert fetched == ["e/kineto/t.json.gz"]


def test_a_corrupt_download_is_refused_and_removed(
    tmp_path: pathlib.Path,
) -> None:
    manifest, url = _dataset(tmp_path, {"a/r.csv": b"good"})
    (tmp_path / "remote" / "a" / "r.csv").write_bytes(b"evil")
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_real_traces.fetch(manifest, dest, url=url)
    assert list((dest / "a").iterdir()) == []


@pytest.mark.parametrize("rel", ["../escape", "/abs/path", "a/../../b"])
def test_paths_outside_the_destination_are_refused(
    tmp_path: pathlib.Path, rel: str
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "x/y",
                "revision": "r",
                "files": {rel: {"bytes": 1, "sha256": "0" * 64}},
            }
        )
    )
    with pytest.raises(ValueError, match="relative"):
        fetch_real_traces.fetch(manifest, tmp_path / "dest", url="{path}")


def test_committed_manifest_is_pinned_and_well_formed() -> None:
    spec = json.loads(fetch_real_traces.MANIFEST.read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"])
    assert spec["files"]
    for rel, meta in spec["files"].items():
        fetch_real_traces._check_relative(rel)
        assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]), rel
        assert isinstance(meta["bytes"], int) and meta["bytes"] > 0, rel
