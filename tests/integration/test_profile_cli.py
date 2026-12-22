"""End-to-end CLI tests for ``cta profile`` and ``cta list``."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest
from rich import console as rich_console
from typer import testing

from cta.cli import app as cli_app
from cta.cli import output

cli_runner = testing.CliRunner()


def test_cta_list_displays_profilers() -> None:
    res = cli_runner.invoke(cli_app.app, ["list"])
    assert res.exit_code == 0, res.output
    for name in (
        "nsys",
        "ncu",
        "tensorrt",
        "jtop",
        "kineto",
        "jax",
        "cprofile",
    ):
        assert name in res.output


@pytest.mark.parametrize(
    ("directory", "label"),
    [
        ("profile", "run[/v1]"),
        ("profile[/out]", "run[/v1]"),
        ("profile", "[red]"),
    ],
)
def test_cta_profile_rich_preserves_brackets_in_label_and_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    label: str,
) -> None:
    console = rich_console.Console(
        record=True,
        width=240,
        height=25,
        force_terminal=True,
        color_system="standard",
    )
    monkeypatch.setattr(output, "console", console)
    out_dir = tmp_path / directory
    result = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "--label",
            label,
            "--out-dir",
            str(out_dir),
            "--keep-raw",
            "--",
            sys.executable,
            "-c",
            "sum(range(3))",
        ],
    )

    assert result.exit_code == 0, result.exception
    styled_lines = console.export_text(styles=True, clear=False).splitlines()
    assert any(
        line.startswith("\x1b[3m") and f"CTA Profile Bundle: {label}" in line
        for line in styled_lines
    )
    rendered = console.export_text()
    assert f"Raw files kept under {out_dir / 'raw'}" in rendered
    assert str(out_dir / "tables" / "cpu_functions.parquet") in rendered
    bundle = out_dir / "bundle.yaml"
    assert bundle.is_file()
    assert label in bundle.read_text(encoding="utf-8")


def test_cta_profile_cprofile_inspect_analyze_compare(
    tmp_path: pathlib.Path,
) -> None:
    script = tmp_path / "work.py"
    script.write_text(
        "import sys\n"
        "n = int(sys.argv[1])\n"
        "def compute(k):\n"
        "    return sum(i * i for i in range(k))\n"
        "compute(n)\n",
        encoding="utf-8",
    )
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    cache_dir = tmp_path / ".cache"

    res_a = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(out_a),
            "--label",
            "Slow",
            "--keep-raw",
            "--opt",
            "builtins=true",
            "--format",
            "json",
            "--",
            sys.executable,
            str(script),
            "20000",
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    payload = json.loads(res_a.stdout)
    assert payload["profiler"] == "cprofile"
    assert payload["label"] == "Slow"
    assert "cpu_functions" in payload["tables"]
    assert len(payload["raw_paths"]) == 1
    assert (out_a / "cta_profile.json").exists()
    assert (out_a / "bundle.yaml").exists()
    assert (out_a / "raw" / "profile.pstats").exists()

    # Second run (faster) in rich mode.
    res_b = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(out_b),
            "--label",
            "Fast",
            "--",
            sys.executable,
            str(script),
            "2000",
        ],
    )
    assert res_b.exit_code == 0, res_b.output
    assert "cpu_functions" in res_b.output
    assert not (out_b / "raw").exists()

    # Overwrite protection: re-running into non-empty out_b fails without flag.
    res_dup = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(out_b),
            "--",
            sys.executable,
            str(script),
            "2000",
        ],
    )
    assert res_dup.exit_code == 2

    res_overwrite = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(out_b),
            "--overwrite",
            "--",
            sys.executable,
            str(script),
            "2000",
        ],
    )
    assert res_overwrite.exit_code == 0, res_overwrite.output

    # Feed captured bundles straight into inspect, analyze and compare.
    inspect_res = cli_runner.invoke(
        cli_app.app,
        ["inspect", str(out_a), "--cache-dir", str(cache_dir)],
    )
    assert inspect_res.exit_code == 0, inspect_res.output
    assert "cta" in inspect_res.output
    assert "cpu_functions" in inspect_res.output

    analyze_res = cli_runner.invoke(
        cli_app.app,
        [
            "analyze",
            str(out_a),
            "--cache-dir",
            str(cache_dir),
            "--format",
            "json",
        ],
    )
    assert analyze_res.exit_code == 0, analyze_res.output
    analyze_payload = json.loads(analyze_res.stdout)
    assert "cpu" in analyze_payload["aspects"]

    compare_res = cli_runner.invoke(
        cli_app.app,
        [
            "compare",
            str(out_a),
            str(out_b),
            "--cache-dir",
            str(cache_dir),
            "--format",
            "json",
        ],
    )
    assert compare_res.exit_code == 0, compare_res.output
    compare_payload = json.loads(compare_res.stdout)
    assert "cpu" in compare_payload["aspects"]


def test_cta_profile_cli_errors_and_exit_code_propagation(
    tmp_path: pathlib.Path,
) -> None:
    unknown = cli_runner.invoke(
        cli_app.app,
        ["profile", "cprofle", "--", sys.executable, "-c", "pass"],
    )
    assert unknown.exit_code == 2
    assert "Did you mean 'cprofile'" in unknown.output

    bad_opt = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "--opt",
            "not_a_pair",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
    )
    assert bad_opt.exit_code == 2

    fail_out = tmp_path / "failing_run"
    failed = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(fail_out),
            "--",
            sys.executable,
            "-c",
            "import sys; sys.exit(5)",
        ],
    )
    assert failed.exit_code == 5
    assert not fail_out.exists()


def test_bad_format_is_rejected_before_the_command_runs(
    tmp_path: pathlib.Path,
) -> None:
    marker = tmp_path / "ran"
    result = cli_runner.invoke(
        cli_app.app,
        [
            "profile",
            "cprofile",
            "-o",
            str(tmp_path / "out"),
            "--format",
            "xml",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w')",
        ],
    )
    assert result.exit_code == 2
    assert not marker.exists()
    assert not (tmp_path / "out").exists()
