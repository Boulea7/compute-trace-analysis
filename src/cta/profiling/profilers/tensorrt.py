"""NVIDIA TensorRT (``trtexec``) wrapper profiler."""

from __future__ import annotations

from collections.abc import Sequence
import os
import pathlib
import shutil
import subprocess
import warnings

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
    """Returns False only if trtexec's help deprecates or drops the flag."""
    try:
        help_text = subprocess.run(
            [exe, "--help"],
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_HELP_TIMEOUT_S,
            env=dict(ctx.env) if ctx.env is not None else None,
            cwd=ctx.cwd,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    for line in help_text.splitlines():
        if line.split(maxsplit=1)[:1] == ["--separateProfileRun"]:
            return "[deprecated]" not in line.casefold()
    # Without a known flag this is not trtexec's help, so it proves nothing.
    return "--exportProfile" not in help_text


def _file_stamp(path: pathlib.Path) -> list[int] | None:
    """Returns the modification time and size of a file, None without one."""
    if not path.is_file():
        return None
    info = path.stat()
    return [info.st_mtime_ns, info.st_size]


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
    layer types, precisions and tactics), and ``--separateProfileRun`` to
    preserve timing exports on older TensorRT versions.

    Options (``--opt key=value``):
        times: Inject ``--exportTimes`` (default ``True``). With a layer
            profile, TensorRT 10 and older write this file only if
            ``--separateProfileRun`` is passed too.
        profile: Inject ``--exportProfile`` (default ``True``).
        layer_info: Inject ``--exportLayerInfo`` (default ``True``).
        profiling_verbosity: Value for ``--profilingVerbosity`` when
            ``layer_info`` is enabled (default ``"detailed"``).
        separate_profile_run: Inject ``--separateProfileRun`` when both
            ``times`` and ``profile`` are enabled, unless trtexec's help
            confirms it is deprecated or absent (default ``True``).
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
            RuntimeError: ``trtexec`` executable cannot be located.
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
        # when they live outside ctx.raw_dir, and can tell old files from new.
        user_exports: dict[str, tuple[str, list[int] | None]] = {}
        for flag in _EXPORT_FLAGS:
            val = _extract_flag_value(existing, flag)
            if val:
                path = (pathlib.Path(ctx.cwd or ".") / val).resolve()
                user_exports[flag] = (str(path), _file_stamp(path))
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
        user_exports: dict[str, tuple[str, list[int] | None]] = {}
        if exports_record.is_file():
            user_exports = orjson.loads(exports_record.read_bytes())
        for flag, (raw_path, stamp_before) in user_exports.items():
            ext_path = pathlib.Path(raw_path).resolve()
            stamp = _file_stamp(ext_path)
            if stamp is not None and stamp == stamp_before:
                warnings.warn(
                    f"trtexec did not write {flag}={ext_path}. The file there "
                    "is older than this run, so it was ignored.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif stamp is not None and ext_path not in candidates:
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
        wants_times = ctx.options.get("times", True) or (
            "--exportTimes" in user_exports
        )
        if wants_times and "steps" not in merged:
            warnings.warn(
                "trtexec exported no timings, so this bundle has no steps or "
                "kernels. With a layer profile, TensorRT 10 and older write "
                "--exportTimes only if --separateProfileRun is passed too.",
                RuntimeWarning,
                stacklevel=2,
            )
        return merged
