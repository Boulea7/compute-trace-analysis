"""NVIDIA TensorRT (``trtexec``) wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import os
import pathlib
import shutil
import subprocess

import orjson

from cta import plugins
from cta.profiling import base

_TRTEXEC_NAMES = frozenset({"trtexec", "trtexec.exe"})
_EXPORT_PATHS_FILE = "_tensorrt_export_paths.json"
_EXPORT_FLAGS = ("--exportTimes", "--exportProfile", "--exportLayerInfo")
_HELP_TIMEOUT_S = 10


def _find_trtexec(ctx: base.ProfilerContext) -> str:
    """Returns the ``trtexec`` executable path or raises ``RuntimeError``."""
    exe = (
        ctx.options.get("executable")
        or shutil.which("trtexec")
        or os.environ.get("TRTEXEC_PATH")
    )
    if not exe:
        raise RuntimeError(
            "Cannot run 'tensorrt' profiler: 'trtexec' executable not found "
            "on PATH (set TRTEXEC_PATH or pass --opt "
            "executable=/path/to/trtexec)."
        )
    return str(exe)


def _needs_separate_profile_run(exe: str, ctx: base.ProfilerContext) -> bool:
    """Checks whether this trtexec still requires the separate-profile flag."""
    try:
        completed = subprocess.run(
            [exe, "--help"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=_HELP_TIMEOUT_S,
            env=dict(ctx.env) if ctx.env is not None else None,
            cwd=ctx.cwd,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Cannot determine whether trtexec needs --separateProfileRun "
            "from --help. Supply the flag explicitly if supported, or use "
            "--opt separate_profile_run=false if it is not needed."
        ) from exc
    for line in completed.stdout.splitlines():
        parts = line.split(maxsplit=1)
        if parts and parts[0] == "--separateProfileRun":
            return "[deprecated]" not in line.casefold()
    return False


def _has_flag(args: Sequence[str], flag: str) -> bool:
    """Returns whether ``flag`` (or ``flag=...``) appears in ``args``."""
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in args)


def _extract_flag_value(args: Sequence[str], flag: str) -> str | None:
    """Returns the value passed to ``flag=VAL`` or ``flag VAL``, else None."""
    prefix = f"{flag}="
    for idx, arg in enumerate(args):
        if arg.startswith(prefix):
            return arg[len(prefix) :]
        if arg == flag and idx + 1 < len(args):
            return args[idx + 1]
    return None


@plugins.register_profiler("tensorrt", aliases=("trtexec", "trt"))
class TensorRTProfiler:
    """Wraps TensorRT's ``trtexec`` profiler with CTA-ready export flags.

    Injects ``--exportTimes``, ``--exportProfile``, ``--exportLayerInfo``,
    ``--profilingVerbosity=detailed`` (required so engine layer info carries
    layer types, precisions and tactics), and ``--separateProfileRun`` (so
    per-layer CUDA synchronizations do not skew end-to-end latency timings)
    when trtexec requires it.

    Options (``--opt key=value``):
        times: Inject ``--exportTimes`` (default ``True``).
        profile: Inject ``--exportProfile`` (default ``True``).
        layer_info: Inject ``--exportLayerInfo`` (default ``True``).
        profiling_verbosity: Value for ``--profilingVerbosity`` when
            ``layer_info`` is enabled (default ``"detailed"``).
        separate_profile_run: Inject ``--separateProfileRun`` when both
            ``times`` and ``profile`` are enabled and trtexec lists the
            flag without deprecation (default ``True``).
        executable: Explicit path to the ``trtexec`` binary (used when
            ``command`` passes only flags rather than starting with
            ``trtexec``).
    """

    name = "tensorrt"
    version = "1.0"
    modes = ("subprocess",)
    description = (
        "NVIDIA TensorRT profiler via trtexec (timings, layers & fusion)"
    )

    def build_command(
        self, command: Sequence[str], ctx: base.ProfilerContext
    ) -> list[str]:
        """Injects CTA profiling and JSON export flags into ``trtexec``.

        Args:
            command: Either ``trtexec`` flags (e.g. ``["--onnx=model.onnx"]``)
                or a full invocation starting with ``trtexec`` (or a path to
                ``trtexec``).
            ctx: Profiler execution context.

        Returns:
            The complete ``trtexec`` argv.

        Raises:
            ValueError: ``command`` begins with a non-``trtexec`` executable
                (such as ``python``) instead of ``trtexec`` or model flags.
            RuntimeError: ``trtexec`` cannot be located or its help cannot
                be read to determine whether separate profiling is needed.
        """
        args = list(command)
        if not args or args[0].startswith("-"):
            exe = _find_trtexec(ctx)
            cmd = [exe, *args]
        elif pathlib.Path(args[0]).name.lower() in _TRTEXEC_NAMES:
            cmd = args
        else:
            raise ValueError(
                "The 'tensorrt' profiler invokes NVIDIA's 'trtexec' runner "
                "with model/engine flags (e.g. '--onnx=model.onnx' or "
                "'--loadEngine=model.plan'), not an arbitrary command like "
                f"{args[0]!r}. To profile a Python or C++ TensorRT "
                "application, use 'cta profile nsys -- <command>'."
            )

        existing = [*cmd, *ctx.profiler_args]
        want_times = bool(ctx.options.get("times", True))
        want_profile = bool(ctx.options.get("profile", True))
        want_layer_info = bool(ctx.options.get("layer_info", True))

        injected: list[str] = []
        if want_times and not _has_flag(existing, "--exportTimes"):
            injected.append(f"--exportTimes={ctx.raw_dir / 'times.json'}")
        if want_profile and not _has_flag(existing, "--exportProfile"):
            injected.append(f"--exportProfile={ctx.raw_dir / 'profile.json'}")
        if want_layer_info and not _has_flag(existing, "--exportLayerInfo"):
            injected.append(
                f"--exportLayerInfo={ctx.raw_dir / 'layer_info.json'}"
            )

        has_layer_export = want_layer_info or _has_flag(
            existing, "--exportLayerInfo"
        )
        if has_layer_export and not _has_flag(existing, "--profilingVerbosity"):
            verbosity = str(ctx.options.get("profiling_verbosity", "detailed"))
            injected.append(f"--profilingVerbosity={verbosity}")

        has_times = want_times or _has_flag(existing, "--exportTimes")
        has_profile = want_profile or _has_flag(existing, "--exportProfile")
        if (
            has_times
            and has_profile
            and bool(ctx.options.get("separate_profile_run", True))
            and not _has_flag(existing, "--separateProfileRun")
            and _needs_separate_profile_run(cmd[0], ctx)
        ):
            injected.append("--separateProfileRun")

        # Record any user-specified export paths so convert() finds them even
        # when they live outside ctx.raw_dir.
        user_exports: list[str] = []
        for flag in _EXPORT_FLAGS:
            val = _extract_flag_value(existing, flag)
            if val:
                user_exports.append(str(pathlib.Path(val).resolve()))
        if user_exports:
            ctx.tables_dir.mkdir(parents=True, exist_ok=True)
            (ctx.tables_dir / _EXPORT_PATHS_FILE).write_bytes(
                orjson.dumps(user_exports)
            )

        return [*cmd, *injected, *ctx.profiler_args]

    def convert(self, ctx: base.ProfilerContext) -> dict[str, base.TableOutput]:
        """Converts captured TensorRT JSON files via CTA's trtexec adapters."""
        candidates: dict[pathlib.Path, pathlib.Path] = {
            path.resolve(): path for path in sorted(ctx.raw_dir.rglob("*.json"))
        }
        exports_record = ctx.tables_dir / _EXPORT_PATHS_FILE
        if exports_record.is_file():
            for raw_path in orjson.loads(exports_record.read_bytes()):
                ext_path = pathlib.Path(raw_path).resolve()
                if ext_path.is_file() and ext_path not in candidates:
                    candidates[ext_path] = ext_path
                    if ctx.keep_raw:
                        dst = ctx.raw_dir / ext_path.name
                        if not dst.exists():
                            shutil.copy2(ext_path, dst)

        json_files = sorted(candidates.values())
        if not json_files:
            raise FileNotFoundError(
                f"tensorrt (trtexec) produced no JSON exports in {ctx.raw_dir}"
            )
        merged: dict[str, base.TableOutput] = {}
        for adapter_name in (
            "trtexec_timing",
            "trtexec_profile",
            "trtexec_engine",
        ):
            adapter = plugins.ADAPTERS[adapter_name]
            matched = [path for path in json_files if adapter.detect(path)]
            if matched:
                sub_dir = ctx.tables_dir / adapter_name
                tables = base.ingest_with_adapter(
                    adapter_name, matched, sub_dir
                )
                merged.update(tables)
        if not merged:
            raise ValueError(
                "No recognized TensorRT trtexec JSON exports found in "
                f"{ctx.raw_dir}"
            )
        return merged
