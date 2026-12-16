"""CTA: multi-trace, multi-aspect performance comparison for AI/HPC runs.

Public names are resolved lazily (PEP 562) so ``import cta`` and
``cta --version`` do not pay for polars, matplotlib or optional reader
libraries until a feature that needs them is used.
"""

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING

# Single source of truth: read by hatch (see [tool.hatch.version] in
# pyproject.toml).
__version__ = "1.0.0"

# Public name -> (module, attribute in that module).
_LAZY: dict[str, tuple[str, str]] = {
    # Entry points.
    "analyze": ("cta.api", "analyze"),
    "compare": ("cta.api", "compare"),
    "inspect_trace": ("cta.api", "inspect_trace"),
    "profile": ("cta.profiling.runner", "profile"),
    "profile_command": ("cta.profiling.runner", "profile_command"),
    "run_comparison": ("cta.engine", "run_comparison"),
    "verify_chakra_goal_equivalence": (
        "cta.aspects.distributed.equivalence",
        "verify_chakra_goal_equivalence",
    ),
    # Inputs.
    "detect_format": ("cta.ingest.discovery", "detect_format"),
    "resolve_bundle": ("cta.ingest.discovery", "resolve_bundle"),
    "resolve_trial_group": ("cta.ingest.discovery", "resolve_trial_group"),
    "load_manifest": ("cta.ingest.manifest", "load_manifest"),
    # Data model.
    "AnalysisConfig": ("cta.models", "AnalysisConfig"),
    "AspectResult": ("cta.models", "AspectResult"),
    "BottleneckShift": ("cta.models", "BottleneckShift"),
    "EquivalenceVerdict": (
        "cta.aspects.distributed.equivalence",
        "EquivalenceVerdict",
    ),
    "GateViolation": ("cta.models", "GateViolation"),
    "ProfileCommandError": ("cta.profiling.base", "ProfileCommandError"),
    "ProfileResult": ("cta.profiling.base", "ProfileResult"),
    "ProfilerContext": ("cta.profiling.base", "ProfilerContext"),
    "Report": ("cta.models", "Report"),
    "RunBundle": ("cta.models", "RunBundle"),
    "TraceArtifact": ("cta.models", "TraceArtifact"),
    "TraceRecorder": ("cta.profiling.recorder", "TraceRecorder"),
    "TrialGroup": ("cta.models", "TrialGroup"),
    # Extension points (see cta.plugins).
    "register_adapter": ("cta.plugins", "register_adapter"),
    "register_aspect": ("cta.plugins", "register_aspect"),
    "register_plot": ("cta.viz.registry", "register_plot"),
    "register_profiler": ("cta.plugins", "register_profiler"),
    "register_writer": ("cta.export.writers", "register_writer"),
}

__all__ = [
    "__version__",
    "analyze",
    "compare",
    "inspect_trace",
    "profile",
    "profile_command",
    "run_comparison",
    "verify_chakra_goal_equivalence",
    "detect_format",
    "resolve_bundle",
    "resolve_trial_group",
    "load_manifest",
    "AnalysisConfig",
    "AspectResult",
    "BottleneckShift",
    "EquivalenceVerdict",
    "GateViolation",
    "ProfileCommandError",
    "ProfileResult",
    "ProfilerContext",
    "Report",
    "RunBundle",
    "TraceArtifact",
    "TraceRecorder",
    "TrialGroup",
    "register_adapter",
    "register_aspect",
    "register_plot",
    "register_profiler",
    "register_writer",
]

if TYPE_CHECKING:
    from cta.api import analyze
    from cta.api import compare
    from cta.api import inspect_trace
    from cta.aspects.distributed.equivalence import EquivalenceVerdict
    from cta.aspects.distributed.equivalence import (
        verify_chakra_goal_equivalence,
    )
    from cta.engine import run_comparison
    from cta.export.writers import register_writer
    from cta.ingest.discovery import detect_format
    from cta.ingest.discovery import resolve_bundle
    from cta.ingest.discovery import resolve_trial_group
    from cta.ingest.manifest import load_manifest
    from cta.models import AnalysisConfig
    from cta.models import AspectResult
    from cta.models import BottleneckShift
    from cta.models import GateViolation
    from cta.models import Report
    from cta.models import RunBundle
    from cta.models import TraceArtifact
    from cta.models import TrialGroup
    from cta.plugins import register_adapter
    from cta.plugins import register_aspect
    from cta.plugins import register_profiler
    from cta.profiling.base import ProfileCommandError
    from cta.profiling.base import ProfilerContext
    from cta.profiling.base import ProfileResult
    from cta.profiling.recorder import TraceRecorder
    from cta.profiling.runner import profile
    from cta.profiling.runner import profile_command
    from cta.viz.registry import register_plot


def __getattr__(name: str) -> Any:
    """Imports and returns a public name on first access (PEP 562).

    Args:
        name: The attribute looked up on the ``cta`` module.

    Returns:
        The object that ``_LAZY`` maps ``name`` to.

    Raises:
        AttributeError: ``name`` is not a public name of ``cta``.
    """
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(
            f"module 'cta' has no attribute {name!r}"
        ) from None
    value = getattr(importlib.import_module(module), attr)
    # Cache the value so __getattr__ runs once per name.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Returns the module's names, including lazy ones not yet imported."""
    return sorted([*globals(), *_LAZY])
