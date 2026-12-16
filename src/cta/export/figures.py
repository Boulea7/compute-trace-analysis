"""Export formats that draw static Matplotlib plots: ``pdf``, ``svg``, ``png``.

The static formats draw every plot kind marked ``exported`` that applies to
the report.
"""

from __future__ import annotations

import functools
import pathlib

from cta import _optional
from cta import models
from cta.export import writers
from cta.viz import registry


def _write_figures(
    report: models.Report, out_dir: pathlib.Path, extension: str
) -> dict[str, pathlib.Path]:
    """Writes one ``<kind>.<extension>`` per exported kind that applies."""
    _optional.require("matplotlib", extra="viz", purpose="exporting figures")
    written: dict[str, pathlib.Path] = {}
    for kind in registry.exported_kinds():
        figure_path = out_dir / f"{kind}.{extension}"
        try:
            report.plot(kind, path=figure_path)
        except ValueError:
            continue  # the kind does not apply to this report
        written[f"{extension}:{kind}"] = figure_path
    return written


for _extension in ("pdf", "svg", "png"):
    writers.register_writer(_extension)(
        functools.partial(_write_figures, extension=_extension)
    )
