"""Tests that a core install works and names the extra that a feature needs.

Optional packages (``pandas``, ``cudf_polars``, ``ncu_report``) are blocked
in a subprocess so the real command line runs as it would on a machine with
only the default dependencies installed.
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

_OPTIONAL = ("pandas", "cudf_polars", "ncu_report")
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


def test_core_install_runs_the_command_line(tmp_path: pathlib.Path) -> None:
    bundle = tmp_path / "gpu_bundle"
    nsys.write_sqlite(bundle / "profile.sqlite")
    trtexec.write_timing(bundle / "times.json")
    jtop.write_trace(bundle / "jtop.json")
    assert _cta("list", cwd=tmp_path).returncode == 0
    trace = str(bundle)
    cache = str(tmp_path / "cache")
    analyse = _cta("analyze", trace, "--cache-dir", cache, cwd=tmp_path)
    assert analyse.returncode == 0, analyse.stderr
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
    assert plot.returncode == 0, plot.stderr
    assert (plots / "breakdown.svg").exists()


def test_missing_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "ncu_report", None)
    with pytest.raises(ImportError, match=r"compute-trace-analysis\[ncu\]"):
        _optional.require(
            "ncu_report", extra="ncu", purpose="reading .ncu-rep files"
        )


def test_errors_keep_the_brackets_of_install_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output.print_error("pip install 'compute-trace-analysis[gpu]'")
    output.print_warning("see [bold]this[/bold]")
    err = capsys.readouterr().err
    assert "error: pip install 'compute-trace-analysis[gpu]'" in err
    assert "warning: see [bold]this[/bold]" in err
