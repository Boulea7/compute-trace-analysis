"""Tests of the Cython build options in hatch_build.py.

The build hook is loaded from the repository root so the helper functions that
configure pure-C Cython compilation can be tested without compiling anything.
"""

from __future__ import annotations

import importlib.util
import pathlib
import tomllib
import types

import pytest

pytest.importorskip("hatchling")

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cta_hatch_build", _ROOT / "hatch_build.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hatch_build = _load()


def test_parse_build_jobs_defaults_and_validation() -> None:
    assert hatch_build.parse_build_jobs({}) >= 1
    assert hatch_build.parse_build_jobs({"CTA_BUILD_JOBS": "8"}) == 8
    for bad in ("0", "-2", "many"):
        with pytest.raises(ValueError, match="CTA_BUILD_JOBS"):
            hatch_build.parse_build_jobs({"CTA_BUILD_JOBS": bad})


def test_extra_compile_args_by_platform() -> None:
    assert hatch_build.extra_compile_args("linux") == ["-O3"]
    assert hatch_build.extra_compile_args("darwin") == ["-O3"]
    assert hatch_build.extra_compile_args("win32") == ["/O2"]


def test_extension_specs_are_pure_c_cython_modules() -> None:
    specs = hatch_build.extension_specs(_ROOT, "/inc/numpy", platform="linux")
    names = [spec["name"] for spec in specs]
    assert names == [
        f"cta._fast.{mod}" for mod in hatch_build.EXTENSION_MODULES
    ]
    for spec in specs:
        assert spec["language"] == "c"
        assert spec["include_dirs"] == ["/inc/numpy"]
        assert spec["extra_compile_args"] == ["-O3"]
        assert len(spec["sources"]) == 1
        assert pathlib.Path(spec["sources"][0]).exists()


def test_pyproject_packaging_and_gitignore_hygiene() -> None:
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text("utf-8"))
    targets = pyproject["tool"]["hatch"]["build"]["targets"]

    sdist_inc = set(targets["sdist"]["include"])
    sdist_exc = set(targets["sdist"]["exclude"])
    assert {
        "/src",
        "/tests",
        "/examples",
        "/hatch_build.py",
        "/README.md",
        "/CHANGELOG.md",
        "/LICENSE",
    }.issubset(sdist_inc)
    assert {
        "src/cta/_fast/*.so",
        "src/cta/_fast/*.pyd",
        "src/cta/_fast/*.c",
    }.issubset(sdist_exc)

    wheel_exc = set(targets["wheel"]["exclude"])
    assert {"src/cta/_fast/*.pyx", "src/cta/_fast/*.c"}.issubset(wheel_exc)

    ignore_lines = {
        line.strip()
        for line in (_ROOT / ".gitignore").read_text("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "*.md" not in ignore_lines
    assert {
        ".cta_cache/",
        "build/",
        "*.so",
        "*.nsys-rep",
        "*.sqlite",
        "*.parquet",
        "tests/data_real/",
    }.issubset(ignore_lines)
