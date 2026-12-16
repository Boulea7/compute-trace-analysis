"""Tests that a minimal core install works and names the extra a feature needs.

Removed/optional packages (``pyarrow``, ``scipy``, ``pandas``, ``matplotlib``,
``ncu_report``) are blocked in a subprocess so the real CLI runs as it would
on a machine with only the 6 core dependencies installed.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from cta import _optional
from cta.cli import output
from tests._fixtures import jtop
from tests._fixtures import nsys
from tests._fixtures import trtexec

_OPTIONAL = ("pyarrow", "scipy", "pandas", "matplotlib", "ncu_report")
_CLI = f"""
import sys
for name in {_OPTIONAL!r}:
    sys.modules[name] = None
from cta.cli import app
sys.argv = ["cta", *sys.argv[1:]]
app.main()
"""


def _cta(*args: str, cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _CLI, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_core_install_runs_cli_without_pyarrow_scipy_or_matplotlib(
    tmp_path: pathlib.Path,
) -> None:
    bundle = tmp_path / "gpu_bundle"
    nsys.write_sqlite(bundle / "profile.sqlite")
    trtexec.write_timing(bundle / "times.json")
    jtop.write_trace(bundle / "jtop.json")
    assert _cta("list", cwd=tmp_path).returncode == 0
    trace = str(bundle)
    cache = str(tmp_path / "cache")
    analyse = _cta("analyze", trace, "--cache-dir", cache, cwd=tmp_path)
    assert analyse.returncode == 0, analyse.stderr

    # Plotting without [viz] fails cleanly with the install hint.
    plots = tmp_path / "plots"
    plot = _cta(
        "plot",
        trace,
        "--kind",
        "breakdown",
        "--format",
        "svg",
        "--out-dir",
        str(plots),
        "--cache-dir",
        cache,
        cwd=tmp_path,
    )
    assert plot.returncode == 2
    assert "compute-trace-analysis[viz]" in plot.stderr


def test_missing_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ncu_report", None)
    with pytest.raises(ImportError, match=r"compute-trace-analysis\[ncu\]"):
        _optional.require(
            "ncu_report", extra="ncu", purpose="reading .ncu-rep files"
        )
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"compute-trace-analysis\[viz\]"):
        _optional.require("matplotlib", extra="viz", purpose="rendering plots")


def test_errors_keep_the_brackets_of_install_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output.print_error("pip install 'compute-trace-analysis[viz]'")
    output.print_warning("see [bold]this[/bold]")
    err = capsys.readouterr().err
    assert "error: pip install 'compute-trace-analysis[viz]'" in err
    assert "warning: see [bold]this[/bold]" in err
