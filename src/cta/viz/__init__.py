"""Visualisation: static Matplotlib plot kinds over report and trace tables.

Importing this package does not import Matplotlib; it loads when a plot is
drawn.
"""

from cta.viz.plots import build_chart
from cta.viz.plots import render_chart
from cta.viz.plots import render_plot
from cta.viz.plots import render_spec
from cta.viz.registry import kind_catalog
from cta.viz.registry import register_plot
from cta.viz.spec import load_specs
from cta.viz.spec import PlotSpec

__all__ = [
    "PlotSpec",
    "build_chart",
    "kind_catalog",
    "load_specs",
    "register_plot",
    "render_chart",
    "render_plot",
    "render_spec",
]
