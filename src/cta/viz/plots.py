"""Entry points: build the chart of a plot kind or spec, then render it.

Matplotlib renders static PDF, SVG, and PNG files.
"""

from __future__ import annotations

from collections.abc import Mapping
import pathlib
from typing import Any, TYPE_CHECKING

from cta.viz import context
from cta.viz import registry as viz_registry
from cta.viz import spec as viz_spec

# Re-exported for backwards compatibility.
from cta.viz import theme as theme

if TYPE_CHECKING:
    from matplotlib import figure

    from cta import models
    from cta.viz import ir


def default_specs(ctx: context.DataContext) -> list[viz_spec.PlotSpec]:
    """Returns a spec for every registered kind that needs no user input.

    Leaves out ``history`` unless the context has a history glob.

    Args:
        ctx: Data the plots draw from.

    Returns:
        One spec with default options per kind, in catalog order.
    """
    return [
        viz_spec.PlotSpec(kind=kind.name)
        for kind in viz_registry.kind_catalog()
        if not (kind.name == "history" and not ctx.history)
    ]


def build_chart(
    ctx: context.DataContext,
    kind: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[ir.Chart, dict[str, Any]]:
    """Builds the chart IR of a plot kind.

    Args:
        ctx: Data the plot draws from.
        kind: Plot kind name or alias.
        options: The kind's options as given; defaults fill the rest.

    Returns:
        The chart and the resolved options. A ``title`` option replaces the
        chart title (and the panel title of a single-panel chart).

    Raises:
        ValueError: If the kind or an option is unknown, or an option value
            cannot be coerced.
        NotApplicableError: If the kind cannot be drawn from this data.
    """
    plot_kind = viz_registry.get_kind(kind)
    resolved = viz_registry.resolve_options(plot_kind, options or {})
    chart = plot_kind.build(ctx, resolved)
    if resolved.get("title"):
        chart.title = resolved["title"]
        if len(chart.panels) == 1:
            chart.panels[0].title = resolved["title"]
    return chart, resolved


def to_matplotlib(
    chart: ir.Chart, options: Mapping[str, Any], style: str = "paper_single_col"
) -> figure.Figure:
    """Draws a chart as a Matplotlib figure.

    Args:
        chart: The chart to draw.
        options: Resolved options; ``theme``, ``palette``, ``width`` and
            ``height`` are used.
        style: Size preset from ``theme.STYLE_SIZES``.

    Returns:
        The figure.
    """
    from cta.viz.backends import matplotlib as mpl_backend

    return mpl_backend.render(
        chart,
        style=style,
        theme=options.get("theme") or "light",
        palette=options.get("palette"),
        width=options.get("width"),
        height=options.get("height"),
    )


def render_chart(
    chart: ir.Chart,
    options: Mapping[str, Any],
    path: pathlib.Path | None,
    *,
    style: str = "paper_single_col",
    dpi: int = 300,
) -> figure.Figure:
    """Draws a built chart with Matplotlib and writes it to ``path``, if given.

    Args:
        chart: The chart to draw.
        options: Resolved options (theme, palette, width, height).
        path: Output file; None only returns the Matplotlib figure.
        style: Size preset for Matplotlib output.
        dpi: Resolution of raster Matplotlib output.

    Returns:
        The Matplotlib figure (already closed when it was written to a file).
    """
    import matplotlib.pyplot as plt

    fig = to_matplotlib(chart, options, style)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig


def render_plot(
    report: models.Report,
    *,
    kind: str = "breakdown",
    path: pathlib.Path | None = None,
    style: str = "paper_single_col",
    dpi: int = 300,
    **options: Any,
) -> figure.Figure:
    """Renders one plot kind of a report (see ``cta plot --list-kinds``).

    Args:
        report: The report to plot.
        kind: Plot kind name or alias.
        path: Output file (PDF, SVG, or PNG); None returns the figure only.
        style: Size preset for Matplotlib output.
        dpi: Resolution of raster Matplotlib output.
        **options: The kind's declared options.

    Returns:
        The rendered Matplotlib figure (see :func:`render_chart`).

    Raises:
        ValueError: If the kind or an option is invalid.
        NotApplicableError: If the kind cannot be drawn for this report.
    """
    chart, resolved = build_chart(context.DataContext(report), kind, options)
    return render_chart(chart, resolved, path, style=style, dpi=dpi)


def render_spec(
    ctx: context.DataContext,
    spec: viz_spec.PlotSpec,
    path: pathlib.Path | None,
    *,
    style: str = "paper_single_col",
    dpi: int = 300,
) -> figure.Figure:
    """Renders one declarative plot spec.

    Args:
        ctx: Data the plot draws from.
        spec: The plot spec.
        path: Output file (PDF, SVG, or PNG); None returns the figure only.
        style: Size preset for Matplotlib output.
        dpi: Resolution of raster Matplotlib output.

    Returns:
        The rendered Matplotlib figure (see :func:`render_chart`).

    Raises:
        ValueError: If the kind or an option is invalid.
        NotApplicableError: If the kind cannot be drawn from this data.
    """
    chart, resolved = build_chart(ctx, spec.kind, spec.options)
    return render_chart(chart, resolved, path, style=style, dpi=dpi)
