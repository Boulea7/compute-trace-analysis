"""The ``plot`` command."""

from __future__ import annotations

import pathlib
from typing import Annotated

from rich import markup as rich_markup
from rich import table
import typer

from cta.cli import output


def _parse_options(pairs: list[str] | None) -> dict[str, str]:
    """Parses repeated ``--opt key=value`` values into a dict."""
    options: dict[str, str] = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise typer.BadParameter(
                f"expected key=value, got {pair!r}", param_hint="--opt"
            )
        options[key.strip()] = value
    return options


def _print_kinds() -> None:
    """Prints the table of plot kinds with their data needs and options."""
    from cta.viz import registry as viz_registry

    kinds_table = table.Table(
        title="Plot kinds (cta plot --kind NAME; options via --opt key=value)",
        show_lines=False,
    )
    for column in ("kind", "group", "needs", "options"):
        kinds_table.add_column(column, overflow="fold")
    for kind_info in viz_registry.kind_catalog():
        alias = (
            f" ({', '.join(kind_info.aliases)})" if kind_info.aliases else ""
        )
        option_defaults = ", ".join(
            f"{option_name}={option.default}"
            if option.default is not None
            else option_name
            for option_name, option in kind_info.options.items()
        )
        kinds_table.add_row(
            kind_info.name + alias,
            kind_info.group,
            kind_info.needs,
            option_defaults,
        )
    output.console.print(kinds_table)
    output.console.print(
        "[dim]Every kind also accepts: "
        + ", ".join(viz_registry.COMMON_OPTIONS)
        + "[/dim]"
    )


def plot_command(
    traces: Annotated[
        list[str] | None,
        typer.Argument(
            help="One (single-trace) or more (comparative) trace files/bundles."
        ),
    ] = None,
    manifest: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--manifest",
            "-m",
            help="Declarative YAML/TOML sweep manifest.",
        ),
    ] = None,
    kind: Annotated[
        str | None,
        typer.Option(
            "--kind",
            "-k",
            help=(
                "Comma-separated plot kinds, or 'all' for every applicable "
                "kind (see --list-kinds). Default: breakdown."
            ),
        ),
    ] = None,
    opt: Annotated[
        list[str] | None,
        typer.Option(
            "--opt",
            "-O",
            help="Plot option key=value, repeatable (e.g. -O top_k=20).",
        ),
    ] = None,
    out_dir: Annotated[
        pathlib.Path,
        typer.Option(
            "--out-dir", "-o", help="Output directory for generated figures."
        ),
    ] = pathlib.Path("figures"),
    fmt: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Static figure file extension: pdf, svg, or png.",
        ),
    ] = "pdf",
    metric: Annotated[
        str | None,
        typer.Option(
            "--metric",
            help="Shortcut for -O metric=... (e.g. scaling).",
        ),
    ] = None,
    theme: Annotated[
        str | None, typer.Option("--theme", help="light or dark.")
    ] = None,
    palette: Annotated[
        str | None,
        typer.Option(
            "--palette",
            help="okabe_ito, tableau, pastel, or comma-separated colours.",
        ),
    ] = None,
    title: Annotated[
        str | None, typer.Option("--title", help="Override the figure title.")
    ] = None,
    style: Annotated[
        str,
        typer.Option(
            "--style",
            help=(
                "Static size preset (paper_single_col, paper_double_col, "
                "presentation, web)."
            ),
        ),
    ] = "paper_single_col",
    dpi: Annotated[
        int, typer.Option("--dpi", help="Raster resolution for png.")
    ] = 300,
    warmup_steps: Annotated[
        int,
        typer.Option(
            "--warmup-steps",
            min=0,
            help=(
                "Skip initial warmup steps/iterations (ignored with "
                "--manifest)."
            ),
        ),
    ] = 0,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            min=1,
            help="Max steps/iterations to analyze (ignored with --manifest).",
        ),
    ] = None,
    cache_dir: Annotated[
        pathlib.Path, typer.Option("--cache-dir")
    ] = pathlib.Path(".cta_cache"),
    list_kinds: Annotated[
        bool,
        typer.Option(
            "--list-kinds",
            help=(
                "List every plot kind with its data needs and options, then "
                "exit."
            ),
        ),
    ] = False,
) -> None:
    """Renders static Matplotlib plots (PDF, SVG, or PNG)."""
    from cta import api
    from cta import engine
    from cta.ingest import manifest as ingest_manifest
    from cta.viz import context
    from cta.viz import plots
    from cta.viz import registry as viz_registry

    if list_kinds:
        _print_kinds()
        return

    extension = fmt.lstrip(".").lower()
    if extension not in ("pdf", "svg", "png"):
        raise typer.BadParameter(
            f"Unknown --format '{fmt}' (expected 'pdf', 'svg' or 'png')."
        )

    try:
        if manifest is not None:
            groups, config = ingest_manifest.load_manifest(manifest)
            report = engine.run_comparison(groups, config)
        elif traces:
            if len(traces) == 1:
                report = api.analyze(
                    traces[0],
                    warmup_steps=warmup_steps,
                    max_steps=max_steps,
                    cache_dir=cache_dir,
                )
            else:
                report = api.compare(
                    traces[0],
                    traces[1],
                    *traces[2:],
                    warmup_steps=warmup_steps,
                    max_steps=max_steps,
                    cache_dir=cache_dir,
                )
        else:
            raise typer.BadParameter(
                "Provide at least one trace path/directory or --manifest."
            )
        ctx = context.DataContext(report)

        shortcut_options = {
            "metric": metric,
            "theme": theme,
            "palette": palette,
            "title": title,
        }
        shared_options: dict[str, str] = {
            key: value
            for key, value in shortcut_options.items()
            if value is not None
        }
        shared_options.update(_parse_options(opt))

        kinds = [
            name.strip() for name in (kind or "").split(",") if name.strip()
        ]
        is_all_requested = "all" in kinds
        if is_all_requested:
            target_kinds = [info.name for info in viz_registry.kind_catalog()]
            is_explicit = False
        else:
            target_kinds = kinds or ["breakdown"]
            is_explicit = True
            unused_options = [
                key
                for key in shared_options
                if not any(
                    key in viz_registry.get_kind(name).all_options()
                    for name in target_kinds
                )
            ]
            if unused_options:
                raise ValueError(
                    f"option(s) {unused_options} are not accepted by any "
                    "selected plot kind (see --list-kinds)"
                )

        drawn_count = 0
        for kind_name in target_kinds:
            plot_kind = viz_registry.get_kind(kind_name)
            declared = plot_kind.all_options()
            kind_opts = {
                key: value
                for key, value in shared_options.items()
                if key in declared
            }
            figure_path = out_dir / f"{kind_name}.{extension}"
            try:
                chart, resolved = plots.build_chart(ctx, kind_name, kind_opts)
                plots.render_chart(
                    chart, resolved, figure_path, style=style, dpi=dpi
                )
            except viz_registry.NotApplicableError as exc:
                if is_explicit:
                    raise
                output.console.print(
                    f"[dim]  skipped {rich_markup.escape(plot_kind.name)}: "
                    f"{rich_markup.escape(str(exc))}[/dim]"
                )
                continue
            drawn_count += 1
            output.console.print(
                f"[green]✓ Saved figure:[/green] "
                f"{rich_markup.escape(str(figure_path))}"
            )
        if not drawn_count:
            raise ValueError("no plot could be drawn for these traces")
    except (ValueError, ImportError, FileNotFoundError) as exc:
        output.print_error(exc)
        raise typer.Exit(code=2) from exc


def register(app: typer.Typer) -> None:
    """Adds ``cta plot`` to the application."""
    app.command("plot")(plot_command)
