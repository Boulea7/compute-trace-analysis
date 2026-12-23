"""Regression tests for the CLI and the SDK entry points behind it.

Covers gate parsing and unknown-gate handling, version reporting, the `list`
command, machine-readable JSON output, exports, manifest overrides, cache
hits for copied traces, group immutability, and DAG cycle warnings.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import pytest
from typer import testing

import cta
from cta import gating
from cta.cli import app as cli_app
from tests._fixtures import chakra

cli_runner = testing.CliRunner()

# Baseline run directory, candidate run directory and cache directory.
ChakraPair = tuple[pathlib.Path, pathlib.Path, pathlib.Path]


@pytest.fixture(scope="module")
def chakra_pair(tmp_path_factory: pytest.TempPathFactory) -> ChakraPair:
    """Writes two 4-rank Chakra-ET runs shared by the tests of this module.

    Args:
        tmp_path_factory: Pytest's factory for module-scoped temp dirs.

    Returns:
        The baseline run directory, the candidate run directory (twice the
        all-reduce traffic and a straggler on rank 2) and a cache directory.
    """
    root = tmp_path_factory.mktemp("review")
    baseline_dir, candidate_dir = root / "a", root / "b"
    chakra.write_run(
        baseline_dir, world_size=4, compute_us=800, allreduce_bytes=400_000
    )
    chakra.write_run(
        candidate_dir,
        world_size=4,
        compute_us=800,
        allreduce_bytes=800_000,
        straggler_rank=2,
        straggler_factor=1.8,
    )
    return baseline_dir, candidate_dir, root / "cache"


def test_parse_gate_spec_rejects_non_numeric() -> None:
    with pytest.raises(ValueError, match="not a number"):
        gating.parse_gate_spec("p99:abc%")


def test_unknown_gate_metric_fails_unless_allowed(
    chakra_pair: ChakraPair,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    with pytest.raises(ValueError, match="no_such_metric"):
        cta.compare(
            baseline_dir,
            candidate_dir,
            gates={"no_such_metric": 5.0},
            cache_dir=cache_dir,
        )
    report = cta.compare(
        baseline_dir,
        candidate_dir,
        gates={"no_such_metric": 5.0},
        allow_missing_gates=True,
        cache_dir=cache_dir,
    )
    assert report.violations == []

    compare_args = [
        "compare",
        str(baseline_dir),
        str(candidate_dir),
        "--cache-dir",
        str(cache_dir),
        "--gate",
        "no_such_metric:+5%",
    ]
    assert cli_runner.invoke(cli_app.app, compare_args).exit_code == 2
    allowed = cli_runner.invoke(
        cli_app.app, [*compare_args, "--allow-missing-gates"]
    )
    assert allowed.exit_code == 0
    bad_gate = cli_runner.invoke(
        cli_app.app,
        ["compare", str(baseline_dir), str(candidate_dir), "--gate", "oops"],
    )
    assert bad_gate.exit_code == 2
    assert "Traceback" not in bad_gate.output


def test_version_and_module_entry() -> None:
    result = cli_runner.invoke(cli_app.app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"cta {cta.__version__}"
    assert (pathlib.Path(cta.__file__).parent / "__main__.py").exists()


def test_version_single_sourced() -> None:
    repo_root = pathlib.Path(cta.__file__).resolve().parents[2]
    pyproject = (repo_root / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in pyproject
    citation = (repo_root / "CITATION.cff").read_text()
    assert f'version: "{cta.__version__}"' in citation
    codemeta = json.loads((repo_root / "codemeta.json").read_text())
    assert codemeta["version"] == cta.__version__


def test_list_shows_export_formats_and_plot_kinds() -> None:
    result = cli_runner.invoke(cli_app.app, ["list"])
    assert result.exit_code == 0
    compact_output = re.sub(r"\s+", "", result.output)
    for token in ("Exportformats", "markdown", "Plotkinds", "breakdown"):
        assert token in compact_output


def test_list_includes_plugin_export_formats_and_plot_kinds() -> None:
    from cta.export import writers
    from cta.viz import registry as viz_registry

    @writers.register_writer("zz_test_format")
    def _writer(report: Any, out_dir: Any) -> dict[str, Any]:
        return {}

    @viz_registry.register_plot(
        "zz_test_kind", group="overview", title="ZZ test kind"
    )
    def _kind(ctx: Any, opts: Any) -> Any:
        raise NotImplementedError

    try:
        result = cli_runner.invoke(cli_app.app, ["list"])
    finally:
        del writers.WRITERS._items["zz_test_format"]
        del viz_registry.PLOT_KINDS._items["zz_test_kind"]

    compact_output = re.sub(r"\s+", "", result.output)
    assert "zz_test_format" in compact_output
    assert "zz_test_kind" in compact_output


def test_list_shows_formats_and_aspects() -> None:
    result = cli_runner.invoke(cli_app.app, ["list"])
    assert result.exit_code == 0
    # Rich tables may wrap long names, so also search with whitespace removed.
    compact_output = re.sub(r"\s+", "", result.output)
    for token in ("chakra", "goal", "latency", "kernels"):
        assert token in compact_output or token in result.output


def test_format_json_stdout_is_pure_json(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    runner_split = testing.CliRunner()
    result = runner_split.invoke(
        cli_app.app,
        [
            "compare",
            str(baseline_dir),
            str(candidate_dir),
            "--cache-dir",
            str(cache_dir),
            "--format",
            "json",
            "-o",
            str(tmp_path),
            "--export",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert {"mode", "groups", "aspects", "details", "scalars"} <= set(payload)


@pytest.mark.parametrize("command", ["analyze", "compare"])
@pytest.mark.parametrize("output_format", ["rich", "json"])
@pytest.mark.parametrize("out_dir", ["out[/v1]", "out[red]x"])
def test_cli_export_paths_render_literally(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    output_format: str,
    out_dir: str,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    monkeypatch.chdir(tmp_path)
    traces = [str(baseline_dir)]
    if command == "compare":
        traces.append(str(candidate_dir))
    result = cli_runner.invoke(
        cli_app.app,
        [
            command,
            *traces,
            "--cache-dir",
            str(cache_dir),
            "--format",
            output_format,
            "--out-dir",
            out_dir,
            "--export",
            "markdown",
        ],
    )
    assert result.exit_code == 0, result.output
    exported = pathlib.Path(out_dir) / "report.md"
    assert exported.is_file()
    status = result.stderr if output_format == "json" else result.stdout
    plain_status = re.sub(r"\x1b\[[0-9;]*m", "", status)
    assert f"Exported markdown: {exported}" in plain_status
    if output_format == "json":
        assert json.loads(result.stdout)["mode"] == (
            "single" if command == "analyze" else "pair"
        )


def test_export_writes_every_applicable_plot_kind(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    baseline_dir, candidate_dir, cache_dir = chakra_pair
    report = cta.compare(baseline_dir, candidate_dir, cache_dir=cache_dir)
    written = report.export(tmp_path, formats=("pdf", "json"))
    pdf_keys = {key for key in written if key.startswith("pdf:")}
    assert len(pdf_keys) >= 2
    assert all(written[key].exists() for key in pdf_keys)
    exported = json.loads(written["json"].read_text())
    assert exported["details"] and exported["scalars"]


def test_manifest_mode_honors_cli_overrides(tmp_path: pathlib.Path) -> None:
    run_a_dir, run_b_dir = tmp_path / "a", tmp_path / "b"
    chakra.write_run(
        run_a_dir, world_size=2, compute_us=500, allreduce_bytes=100_000
    )
    chakra.write_run(
        run_b_dir, world_size=2, compute_us=500, allreduce_bytes=200_000
    )
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "groups:\n"
        "  - {id: a, label: A, path: a}\n"
        "  - {id: b, label: B, path: b}\n"
        "config:\n"
        "  collective_algorithm: ring\n"
    )
    result = cli_runner.invoke(
        cli_app.app,
        [
            "compare",
            "--manifest",
            str(manifest_path),
            "--collective-algorithm",
            "tree",
            "--cache-dir",
            str(tmp_path / "c"),
            str(run_a_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "ignored when --manifest" in result.output


@pytest.mark.parametrize("command", ["analyze", "compare", "plot"])
@pytest.mark.parametrize(
    ("option", "value"), [("--max-steps", "0"), ("--warmup-steps", "-1")]
)
def test_step_limits_out_of_range_are_usage_errors(
    chakra_pair: ChakraPair, command: str, option: str, value: str
) -> None:
    baseline_dir, candidate_dir, _ = chakra_pair
    traces = [str(baseline_dir)]
    if command == "compare":
        traces.append(str(candidate_dir))
    result = cli_runner.invoke(cli_app.app, [command, *traces, option, value])
    assert result.exit_code == 2
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert f"Invalid value for '{option}'" in plain_output


def test_cache_hits_for_copied_trace(
    chakra_pair: ChakraPair,
    tmp_path: pathlib.Path,
) -> None:
    import os
    import shutil

    from cta.ingest import cache
    from cta.ingest import discovery

    original_dir, _, _ = chakra_pair
    copy_dir = tmp_path / "copy"
    shutil.copytree(original_dir, copy_dir)
    for path in copy_dir.rglob("*"):
        if path.is_file():
            # A different mtime, but identical content.
            os.utime(path, ns=(1, 1))
    original = discovery.resolve_bundle(original_dir).artifacts["chakra"]
    copied = discovery.resolve_bundle(copy_dir).artifacts["chakra"]
    original_digest = cache.compute_artifact_digest(original, "1.0")
    copied_digest = cache.compute_artifact_digest(copied, "1.0")
    assert original_digest == copied_digest


def test_compare_does_not_mutate_caller_groups(
    chakra_pair: ChakraPair,
) -> None:
    baseline_dir, _, cache_dir = chakra_pair
    first_group = cta.resolve_trial_group(baseline_dir, label="same")
    second_group = cta.resolve_trial_group(baseline_dir, label="same")
    report = cta.compare(first_group, second_group, cache_dir=cache_dir)
    assert (first_group.label, second_group.label) == ("same", "same")
    assert [group.label for group in report.groups] == ["same_0", "same_1"]


def test_dag_cycle_warns() -> None:
    import polars as pl

    from cta.analysis import dag

    nodes = pl.DataFrame(
        {
            "rank": [0, 0],
            "node_id": [1, 2],
            "op_class": ["compute", "compute"],
            "src_rank": [0, 0],
            "dst_rank": [0, 0],
            "message_tag": [0, 0],
            "duration_ns": [10.0, 10.0],
            "size_bytes": [0, 0],
        }
    )
    edges = pl.DataFrame({"rank": [0, 0], "src_id": [1, 2], "dst_id": [2, 1]})
    with pytest.warns(RuntimeWarning, match="cycle"):
        dag.solve_distributed_dag(nodes, edges)
