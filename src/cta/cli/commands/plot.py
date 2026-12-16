"""The ``plot`` command."""

from __future__ import annotations

import pathlib
from typing import Annotated, TYPE_CHECKING

from rich import table
import typer

from cta.cli import output

if TYPE_CHECKING:
    from cta.viz import spec as viz_spec


def _parse_options(pairs: list[str] | None) -> dict[str, str]:
    """Parses repeated ``--opt key=value`` values into a dict.

    Args:
        pairs: The raw ``key=value`` strings; ``None`` means none were given.

    Returns:
        The values by stripped key; later pairs override earlier ones.

    Raises:
        typer.BadParameter: If a pair has no ``=`` or an empty key.
    """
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
        title=(
            "Plot kinds (cta plot --kind NAME; options via --opt key=value or "
            "a --spec file)"
        ),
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


def _with_shared_options(
    plot_spec: viz_spec.PlotSpec, shared_options: dict[str, str]
) -> viz_spec.PlotSpec:
    """Returns a copy of a plot spec with the shared options it accepts.

    Args:
        plot_spec: The plot spec to extend.
        shared_options: Options given once for every plot (``--opt``,
            ``--theme``, ...); those the spec's kind does not declare are
            left out.

    Returns:
        A new spec whose own options override the shared ones.
    """
    from cta.viz import registry as viz_registry
    from cta.viz import spec as viz_spec

    declared = viz_registry.get_kind(plot_spec.kind).all_options()
    accepted_shared_options = {
        key: value for key, value in shared_options.items() if key in declared
    }
    return viz_spec.PlotSpec(
        plot_spec.kind,
        {**accepted_shared_options, **plot_spec.options},
        plot_spec.name,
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
            help=(
                "Declarative YAML/TOML sweep manifest (its `plots:` block is "
                "used when no --kind/--spec is given)."
            ),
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
    spec: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--spec",
            help="YAML file of plot specs (a list, or a `plots:` list).",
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
    history: Annotated[
        str | None,
        typer.Option(
            "--history",
            help=(
                "Glob of saved report.json files for --kind history, e.g. "
                "'reports/*/report.json'."
            ),
        ),
    ] = None,
    metric: Annotated[
        str | None,
        typer.Option(
            "--metric",
            help="Shortcut for -O metric=... (history, sweep, scaling).",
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
    from cta.viz import spec as viz_spec

    if list_kinds:
        _print_kinds()
        return

    manifest_plots: list[dict[str, object]] = []
    report = None
    try:
        if manifest is not None:
            groups, config = ingest_manifest.load_manifest(manifest)
            manifest_plots = config.plots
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
        elif not history:
            raise typer.BadParameter(
                "Provide at least one trace path/directory, --manifest, or "
                "--history GLOB."
            )
        ctx = context.DataContext(report, history=history)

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
        if history:
            shared_options.setdefault("history", history)

        specs: list[viz_spec.PlotSpec] = []
        if spec is not None:
            specs += viz_spec.load_specs(spec)
        kinds = [
            name.strip() for name in (kind or "").split(",") if name.strip()
        ]
        is_all_requested = "all" in kinds
        if not is_all_requested:
            specs += [viz_spec.PlotSpec(name) for name in kinds]
        if not specs and not is_all_requested:
            default_kind = "breakdown" if not history else "history"
            specs = [
                viz_spec.PlotSpec.from_dict(plot) for plot in manifest_plots
            ] or [viz_spec.PlotSpec(default_kind)]

        unused_options = [
            key
            for key in shared_options
            if specs
            and not any(
                key in viz_registry.get_kind(plot_spec.kind).all_options()
                for plot_spec in specs
            )
        ]
        if unused_options:
            raise ValueError(
                f"option(s) {unused_options} are not accepted by any selected "
                "plot kind (see --list-kinds)"
            )
        specs = [
            _with_shared_options(plot_spec, shared_options)
            for plot_spec in specs
        ]

        is_explicit = bool(specs)
        if specs:
            specs_to_draw = specs
        elif is_all_requested:
            specs_to_draw = [
                _with_shared_options(plot_spec, shared_options)
                for plot_spec in plots.default_specs(ctx)
            ]
        else:
            specs_to_draw = []
        extension = fmt.lstrip(".").lower()
        drawn_count = 0
        for plot_spec in specs_to_draw:
            figure_path = out_dir / f"{plot_spec.stem}.{extension}"
            try:
                plots.render_spec(
                    ctx, plot_spec, figure_path, style=style, dpi=dpi
                )
            except viz_registry.NotApplicableError as exc:
                if is_explicit:
                    raise
                output.console.print(
                    f"[dim]  skipped {plot_spec.stem}: {exc}[/dim]"
                )
                continue
            drawn_count += 1
            output.console.print(
                f"[green]✓ Saved figure:[/green] {figure_path}"
            )
        if not drawn_count:
            raise ValueError("no plot could be drawn for these traces")
    except (ValueError, ImportError, FileNotFoundError) as exc:
        output.print_error(exc)
        raise typer.Exit(code=2) from exc


def register(app: typer.Typer) -> None:
    """Adds ``cta plot`` to the application."""
    app.command("plot")(plot_command)
