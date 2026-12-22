"""The ``profile`` command: wraps a profiler and emits a CTA RunBundle."""

from __future__ import annotations

import pathlib
from typing import Annotated

import orjson
from rich import table
from rich import text
import typer

from cta.cli import output


def _emit_profile_result(result: object, output_format: str) -> None:
    """Prints a profiling result as Rich tables or JSON."""
    from cta.profiling import base

    assert isinstance(result, base.ProfileResult)
    if output_format == "json":
        payload = {
            "bundle_dir": str(result.bundle_dir),
            "label": result.bundle.label,
            "profiler": result.profiler,
            "sidecar": result.sidecar,
            "duration_s": round(result.duration_s, 6),
            "exit_code": result.exit_code,
            "tables": {
                name: str(path) for name, path in sorted(result.tables.items())
            },
            "raw_paths": [str(path) for path in result.raw_paths],
        }
        typer.echo(
            orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8")
        )
        return

    import polars as pl

    summary = table.Table(
        title=text.Text(
            f"CTA Profile Bundle: {result.bundle.label}", style="table.title"
        )
    )
    summary.add_column("table")
    summary.add_column("rows", justify="right")
    summary.add_column("path")
    for name, table_path in sorted(result.tables.items()):
        rows = int(
            pl.scan_parquet(table_path, glob=False)
            .select(pl.len())
            .collect()
            .item()
        )
        summary.add_row(text.Text(name), str(rows), text.Text(str(table_path)))
    profilers = result.profiler
    if result.sidecar:
        profilers += f" + {result.sidecar}"
    output.console.print(
        text.Text.assemble(
            (
                f"✓ Captured with {profilers} in {result.duration_s:.3f}s:",
                "green",
            ),
            f" {result.bundle_dir}",
        )
    )
    output.console.print(summary)
    if result.raw_paths:
        output.console.print(
            text.Text(
                f"Raw files kept under {result.bundle_dir / 'raw'} "
                f"({len(result.raw_paths)} file(s))."
            )
        )


def profile_command(
    profiler: Annotated[
        str,
        typer.Argument(
            help="Registered profiler name (see 'cta list'), e.g. nsys, "
            "cprofile, perf."
        ),
    ],
    command: Annotated[
        list[str],
        typer.Argument(help="Target command to profile (precede with '--')."),
    ],
    out_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--out-dir",
            "-o",
            help=(
                "Output CTA RunBundle directory (default: "
                "./cta_profiles/<label_or_profiler>_<timestamp>/)."
            ),
        ),
    ] = None,
    label: Annotated[
        str | None,
        typer.Option("--label", "-l", help="Run label stored in bundle.yaml."),
    ] = None,
    sidecar: Annotated[
        str | None,
        typer.Option(
            "--sidecar",
            help="Optional background sidecar profiler (e.g. jtop).",
        ),
    ] = None,
    keep_raw: Annotated[
        bool,
        typer.Option(
            "--keep-raw",
            help="Preserve raw profiler artifacts under <out-dir>/raw/.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Allow overwriting an existing non-empty output directory.",
        ),
    ] = False,
    opt: Annotated[
        list[str] | None,
        typer.Option(
            "--opt",
            help="Profiler option as KEY=VALUE (repeatable).",
        ),
    ] = None,
    sidecar_opt: Annotated[
        list[str] | None,
        typer.Option(
            "--sidecar-opt",
            help="Sidecar profiler option as KEY=VALUE (repeatable).",
        ),
    ] = None,
    arg: Annotated[
        list[str] | None,
        typer.Option(
            "--arg",
            help="Extra raw CLI flag forwarded to the profiler (repeatable).",
        ),
    ] = None,
    output_format: Annotated[
        str, typer.Option("--format", help=output.FORMAT_HELP)
    ] = "rich",
) -> None:
    """Runs a command under a profiler and converts output to a CTA bundle."""
    from cta.profiling import base
    from cta.profiling import runner

    # Checked before the run: a typo here must not cost a whole capture.
    if output_format not in ("rich", "json"):
        raise typer.BadParameter(
            f"Unknown --format '{output_format}' (expected 'rich' or 'json')."
        )

    try:
        parsed_opts = base.parse_options(opt)
        parsed_sidecar_opts = base.parse_options(sidecar_opt)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--opt") from exc

    try:
        result = runner.profile_command(
            profiler,
            command,
            out_dir=out_dir,
            label=label,
            sidecar=sidecar,
            keep_raw=keep_raw,
            overwrite=overwrite,
            options=parsed_opts,
            sidecar_options=parsed_sidecar_opts,
            profiler_args=tuple(arg or ()),
        )
    except base.ProfileCommandError as exc:
        output.print_error(exc)
        raise typer.Exit(code=exc.exit_code) from exc
    except KeyboardInterrupt as exc:
        raise typer.Exit(code=130) from exc
    except (
        KeyError,
        ValueError,
        FileExistsError,
        FileNotFoundError,
        RuntimeError,
        ImportError,
    ) as exc:
        output.print_error(exc)
        raise typer.Exit(code=2) from exc

    _emit_profile_result(result, output_format)


def register(app: typer.Typer) -> None:
    """Adds ``cta profile`` to the application."""
    app.command("profile")(profile_command)
