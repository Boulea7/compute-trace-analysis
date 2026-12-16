"""Visualisation: static Matplotlib plot kinds over report and trace tables.

Importing this package does not import Matplotlib; it loads when a plot is
drawn (requires the optional ``[viz]`` extra).
"""

from cta.viz.plots import build_chart
from cta.viz.plots import render_chart
from cta.viz.plots import render_plot
from cta.viz.registry import kind_catalog
from cta.viz.registry import register_plot

__all__ = [
    "build_chart",
    "kind_catalog",
    "register_plot",
    "render_chart",
    "render_plot",
]
