"""Hatch build hook: compiles the Cython extensions under ``src/cta/``.

Optional environment variables:

    CTA_BUILD_DIR     Directory for intermediate Cython ``.c`` and ``.o`` files
                      (default: ``build/cython``).
    CTA_BUILD_JOBS    Parallel compile jobs (positive integer; default: auto).
"""

from __future__ import annotations

from collections.abc import Mapping
import os
import pathlib
import sys
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

EXTENSION_MODULES: tuple[str, ...] = (
    "cta.adapters._arrow",
    "cta.adapters._json_events",
    "cta.adapters._json_split",
    "cta.adapters.chakra._proto",
    "cta.adapters.goal._scanner",
    "cta.adapters.jax._proto",
    "cta.analysis._dag",
    "cta.analysis._intervals",
)


def parse_build_jobs(env: Mapping[str, str]) -> int:
    """Returns the parallel Cython compile job count from ``CTA_BUILD_JOBS``.

    Args:
        env: Environment variables mapping.

    Returns:
        Positive integer job count (defaults to available CPUs).

    Raises:
        ValueError: If ``CTA_BUILD_JOBS`` is set to a non-positive or
            non-integer value.
    """
    raw = env.get("CTA_BUILD_JOBS")
    if not raw:
        return max(1, os.cpu_count() or 1)
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"CTA_BUILD_JOBS is '{raw}'; use a positive integer")
    return int(raw)


def extra_compile_args(platform: str | None = None) -> list[str]:
    """Returns C compiler optimization flags for the target platform."""
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return ["/O2"]
    return ["-O3"]


def extension_source(root: pathlib.Path, module_name: str) -> pathlib.Path:
    """Returns the ``.pyx`` source path for a dotted ``cta.*`` module name."""
    parts = module_name.split(".")
    return root / "src" / pathlib.Path(*parts).with_suffix(".pyx")


def extension_specs(
    root: pathlib.Path,
    numpy_include: str,
    platform: str | None = None,
) -> list[dict[str, Any]]:
    """Returns setuptools Extension kwargs for every Cython extension module.

    Args:
        root: Repository root directory.
        numpy_include: Path returned by ``numpy.get_include()``.
        platform: Target ``sys.platform`` string (defaults to current).

    Returns:
        List of keyword dicts for ``setuptools.Extension``.
    """
    cflags = extra_compile_args(platform)
    specs: list[dict[str, Any]] = []
    for module_name in EXTENSION_MODULES:
        src = extension_source(root, module_name)
        specs.append(
            {
                "name": module_name,
                "sources": [str(src)],
                "include_dirs": [numpy_include],
                "define_macros": [
                    ("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")
                ],
                "extra_compile_args": cflags,
                "language": "c",
            }
        )
    return specs


def build_cython_extensions(
    root: pathlib.Path,
    build_dir: pathlib.Path,
    jobs: int,
) -> list[pathlib.Path]:
    """Cythonizes and compiles all ``cta`` C extensions in place.

    Args:
        root: Repository root directory.
        build_dir: Directory for generated C files and object files.
        jobs: Number of parallel compile jobs.

    Returns:
        Paths to the built shared libraries under ``src/cta/``.
    """
    from Cython.Build import cythonize
    import numpy as np
    import setuptools
    from setuptools.command import build_ext as build_ext_mod

    build_dir.mkdir(parents=True, exist_ok=True)
    c_dir = build_dir / "c"
    temp_dir = build_dir / "temp"
    exts = [
        setuptools.Extension(**spec)
        for spec in extension_specs(root, np.get_include())
    ]
    cythonized = cythonize(
        exts,
        build_dir=str(c_dir),
        nthreads=jobs,
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
        quiet=True,
    )
    dist = setuptools.Distribution(
        {
            "name": "compute-trace-analysis",
            "ext_modules": cythonized,
            "package_dir": {"": str(root / "src")},
        }
    )
    cmd = build_ext_mod.build_ext(dist)
    cmd.inplace = True
    cmd.build_lib = str(root / "src")
    cmd.build_temp = str(temp_dir)
    cmd.parallel = jobs
    cmd.ensure_finalized()
    cmd.run()
    return [pathlib.Path(cmd.get_ext_fullpath(ext.name)) for ext in cythonized]


class CythonBuildHook(BuildHookInterface):
    """Builds the compiled Cython extensions for ``cta``."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Compiles the extensions into ``src/cta/`` for wheel builds."""
        if self.target_name != "wheel":
            return
        env = os.environ
        root = pathlib.Path(self.root).resolve()
        build_dir = pathlib.Path(
            env.get("CTA_BUILD_DIR") or root / "build" / "cython"
        ).resolve()
        jobs = parse_build_jobs(env)
        built = build_cython_extensions(root, build_dir, jobs)
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        for path in built:
            rel = path.resolve().relative_to(root).as_posix()
            build_data["artifacts"].append(rel)
