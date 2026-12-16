"""NVIDIA Nsight Systems (``nsys``) wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import os
import pathlib
import shutil

from cta import plugins
from cta.profiling import base


def _find_nsys(ctx: base.ProfilerContext) -> str:
    """Returns the ``nsys`` executable path or raises ``RuntimeError``."""
    exe = (
        ctx.options.get("executable")
        or shutil.which("nsys")
        or os.environ.get("NSYS_PATH")
        or os.environ.get("NSYS")
    )
    if not exe:
        raise RuntimeError(
            "Cannot run 'nsys' profiler: 'nsys' executable not found on PATH "
            "(set NSYS_PATH or pass --opt executable=/path/to/nsys)."
        )
    return str(exe)


@plugins.register_profiler("nsys")
class NsysProfiler:
    """Wraps ``nsys profile`` and converts its capture via ``NsysAdapter``.

    Options (``--opt key=value``):
        trace: Comma-separated trace domains (default ``"cuda,nvtx,osrt"``).
        export_sqlite: Whether to pass ``--export=sqlite`` (default ``True``).
        sample: Optional CPU sampling mode (e.g. ``"none"``).
        gpu_metrics: Optional ``--gpu-metrics-device`` value (e.g. ``"all"``).
        cuda_memory: If ``True``, pass ``--cuda-memory-usage=true``.
        executable: Explicit path to the ``nsys`` binary.
    """

    name = "nsys"
    version = "1.0"
    modes = ("subprocess",)
    description = "NVIDIA Nsight Systems timeline profiler (nsys profile)"

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Builds the ``nsys profile`` command wrapping ``command``."""
        nsys_exe = _find_nsys(ctx)
        out_prefix = ctx.raw_dir / "trace"
        trace = str(ctx.options.get("trace", "cuda,nvtx,osrt"))
        cmd = [
            nsys_exe,
            "profile",
            f"--trace={trace}",
            "--force-overwrite=true",
            "-o",
            str(out_prefix),
        ]
        if ctx.options.get("export_sqlite", True):
            cmd.append("--export=sqlite")
        sample = ctx.options.get("sample")
        if sample is not None:
            cmd.append(f"--sample={sample}")
        gpu_metrics = ctx.options.get("gpu_metrics")
        if gpu_metrics is not None:
            cmd.append(f"--gpu-metrics-device={gpu_metrics}")
        if ctx.options.get("cuda_memory"):
            cmd.append("--cuda-memory-usage=true")
        cmd.extend(ctx.profiler_args)
        cmd.extend(command)
        return cmd

    def convert(self, ctx: base.ProfilerContext) -> dict[str, base.TableOutput]:
        """Converts captured ``.sqlite`` or ``.nsys-rep`` files via CTA."""
        sqlite_files = sorted(ctx.raw_dir.rglob("*.sqlite"))
        rep_files = sorted(ctx.raw_dir.rglob("*.nsys-rep"))
        sqlite_stems = {p.with_suffix("") for p in sqlite_files}
        selected: list[pathlib.Path] = list(sqlite_files)
        for rep in rep_files:
            if rep.with_suffix("") not in sqlite_stems:
                selected.append(rep)
        if not selected:
            raise FileNotFoundError(
                f"nsys produced no .sqlite or .nsys-rep files in {ctx.raw_dir}"
            )
        return dict(base.ingest_with_adapter("nsys", selected, ctx.tables_dir))
