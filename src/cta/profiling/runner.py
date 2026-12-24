"""Core profiling orchestrator: ``profile()`` context manager and CLI runner."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import pathlib
import subprocess
import tempfile
import time
from typing import Any

from cta import plugins
from cta.ingest import discovery
from cta.profiling import base
from cta.profiling import bundle as bundle_mod
from cta.profiling import recorder as recorder_mod


def resolve_profiler(
    profiler: str | plugins.Profiler,
) -> plugins.Profiler:
    """Resolves a profiler name from ``cta.plugins.PROFILERS`` or returns it."""
    if isinstance(profiler, str):
        return plugins.PROFILERS[profiler]
    return profiler


def _profiler_name(profiler: plugins.Profiler) -> str:
    """Returns a display name for a registered or ad-hoc profiler instance."""
    return getattr(profiler, "name", None) or type(profiler).__name__


def _profiler_modes(profiler: plugins.Profiler) -> tuple[str, ...]:
    """Returns the execution modes supported by ``profiler``."""
    modes = getattr(profiler, "modes", None)
    if modes:
        return tuple(modes)
    inferred: list[str] = []
    if hasattr(profiler, "build_command"):
        inferred.append("subprocess")
    if hasattr(profiler, "start") and hasattr(profiler, "stop"):
        inferred.append("inprocess")
    return tuple(inferred)


def _merge_tables(
    primary_tables: Mapping[str, base.TableOutput],
    recorder_tables: Mapping[str, base.TableOutput],
    sidecar_tables: Mapping[str, base.TableOutput],
) -> dict[str, base.TableOutput]:
    """Merges primary, recorder and sidecar tables without losing data."""
    merged: dict[str, base.TableOutput] = dict(primary_tables)
    for name, value in recorder_tables.items():
        if name not in merged:
            merged[name] = value
    for name, value in sidecar_tables.items():
        if name not in merged:
            merged[name] = value
    return merged


class ProfileSession:
    """Context manager for in-process and sidecar profiling captures.

    Use ``with cta.profile(...) as prof:`` to profile a Python block, optionally
    marking iterations with ``with prof.step(i):`` and nested regions with
    ``with prof.scope("forward"):``. After the block exits cleanly,
    ``prof.result`` holds the :class:`cta.profiling.base.ProfileResult`.
    """

    def __init__(
        self,
        profiler: str | plugins.Profiler,
        *,
        out_dir: str | pathlib.Path | None = None,
        label: str | None = None,
        sidecar: str | plugins.Profiler | None = None,
        keep_raw: bool = False,
        overwrite: bool = False,
        options: Mapping[str, Any] | None = None,
        sidecar_options: Mapping[str, Any] | None = None,
        profiler_args: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Configures a profiling session without starting it yet."""
        self._primary_spec = profiler
        self._sidecar_spec = sidecar
        self._out_dir_arg = out_dir
        self._label_arg = label
        self._keep_raw = keep_raw
        self._overwrite = overwrite
        self._options = dict(options or {})
        self._sidecar_options = dict(sidecar_options or {})
        self._profiler_args = tuple(str(arg) for arg in profiler_args)
        self._metadata = dict(metadata or {})

        self._primary: plugins.Profiler | None = None
        self._sidecar: plugins.Profiler | None = None
        self._primary_ctx: base.ProfilerContext | None = None
        self._sidecar_ctx: base.ProfilerContext | None = None
        self._primary_state: Any = None
        self._sidecar_state: Any = None
        self._stage_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._out_dir: pathlib.Path | None = None
        self._existed_before = False
        self._label = ""
        self._start_ns = 0
        self._next_step = 0
        self._result: base.ProfileResult | None = None

    @property
    def recorder(self) -> recorder_mod.TraceRecorder:
        """Returns the session's :class:`TraceRecorder`."""
        if self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.recorder is only available inside the "
                "'with cta.profile(...):' block."
            )
        return self._primary_ctx.recorder

    @property
    def result(self) -> base.ProfileResult | None:
        """Returns the completed :class:`ProfileResult`, or None."""
        return self._result

    def __enter__(self) -> ProfileSession:
        """Starts the primary profiler (and optional sidecar)."""
        primary = resolve_profiler(self._primary_spec)
        primary_modes = _profiler_modes(primary)
        if "inprocess" not in primary_modes and "sidecar" not in primary_modes:
            raise ValueError(
                f"Profiler '{_profiler_name(primary)}' only supports modes "
                f"{primary_modes} and cannot be used as a Python context "
                "manager; use cta.profile_command() instead."
            )

        sidecar: plugins.Profiler | None = None
        if self._sidecar_spec is not None:
            sidecar = resolve_profiler(self._sidecar_spec)
            if "sidecar" not in _profiler_modes(sidecar):
                raise ValueError(
                    f"Profiler '{_profiler_name(sidecar)}' does not support "
                    "sidecar mode."
                )

        primary_name = _profiler_name(primary)
        out_dir, existed_before = bundle_mod.resolve_out_dir(
            self._out_dir_arg,
            profiler=primary_name,
            label=self._label_arg,
            overwrite=self._overwrite,
        )
        label = self._label_arg or out_dir.name

        stage_tmp = tempfile.TemporaryDirectory(prefix="cta_profile_")
        stage_root = pathlib.Path(stage_tmp.name)
        primary_raw = stage_root / "raw"
        primary_raw.mkdir(parents=True, exist_ok=True)
        primary_tables = stage_root / "tables"
        primary_tables.mkdir(parents=True, exist_ok=True)

        primary_ctx = base.ProfilerContext(
            raw_dir=primary_raw,
            tables_dir=primary_tables,
            options=self._options,
            profiler_args=self._profiler_args,
            recorder=recorder_mod.TraceRecorder(),
            keep_raw=self._keep_raw,
            label=label,
        )
        sidecar_ctx: base.ProfilerContext | None = None
        if sidecar is not None:
            sc_raw = stage_root / "sidecar_raw"
            sc_raw.mkdir(parents=True, exist_ok=True)
            sc_tables = stage_root / "sidecar_tables"
            sc_tables.mkdir(parents=True, exist_ok=True)
            sidecar_ctx = base.ProfilerContext(
                raw_dir=sc_raw,
                tables_dir=sc_tables,
                options=self._sidecar_options,
                profiler_args=(),
                recorder=recorder_mod.TraceRecorder(),
                keep_raw=self._keep_raw,
                label=label,
            )

        self._primary = primary
        self._sidecar = sidecar
        self._primary_ctx = primary_ctx
        self._sidecar_ctx = sidecar_ctx
        self._stage_tmp = stage_tmp
        self._out_dir = out_dir
        self._existed_before = existed_before
        self._label = label
        self._next_step = 0
        self._result = None

        sidecar_started = False
        try:
            if sidecar is not None and sidecar_ctx is not None:
                self._sidecar_state = sidecar.start(sidecar_ctx)  # type: ignore[attr-defined]
                sidecar_started = True
            self._primary_state = primary.start(primary_ctx)  # type: ignore[attr-defined]
            self._start_ns = time.perf_counter_ns()
        except BaseException:
            if sidecar_started and sidecar is not None and sidecar_ctx:
                with contextlib.suppress(Exception):
                    sidecar.stop(self._sidecar_state, sidecar_ctx)  # type: ignore[attr-defined]
            stage_tmp.cleanup()
            self._stage_tmp = None
            raise
        return self

    @contextlib.contextmanager
    def step(self, step_id: int | None = None) -> Iterator[int]:
        """Marks one step/iteration inside the profiling session.

        Delegates to ``profiler.on_step`` if the profiler provides it; always
        records wall-clock timing if the profiler does not manage steps itself.

        Args:
            step_id: Explicit step number, or None to auto-increment from 0.

        Yields:
            The resolved integer step id.
        """
        if self._primary is None or self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.step() must be called inside the 'with' block."
            )
        resolved_id = self._next_step if step_id is None else int(step_id)
        self._next_step = max(self._next_step, resolved_id + 1)

        hook = getattr(self._primary, "on_step", None)
        if callable(hook):
            with hook(self._primary_state, resolved_id, self._primary_ctx):
                yield resolved_id
            return

        t0 = time.perf_counter_ns()
        try:
            yield resolved_id
        finally:
            t1 = time.perf_counter_ns()
            self._primary_ctx.recorder.add_step(resolved_id, t0, t1)

    @contextlib.contextmanager
    def scope(self, name: str) -> Iterator[None]:
        """Marks a named nested range inside the profiling session."""
        if self._primary is None or self._primary_ctx is None:
            raise RuntimeError(
                "ProfileSession.scope() must be called inside the 'with' block."
            )
        hook = getattr(self._primary, "on_scope", None)
        if callable(hook):
            with hook(self._primary_state, name, self._primary_ctx):
                yield
            return
        yield

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Stops profilers, then converts on success or discards on failure."""
        assert self._primary is not None
        assert self._primary_ctx is not None
        assert self._out_dir is not None
        sc_raw = self._sidecar_ctx.raw_dir if self._sidecar_ctx else None

        duration_s = (time.perf_counter_ns() - self._start_ns) / 1e9
        stop_error: BaseException | None = None
        try:
            try:
                self._primary.stop(self._primary_state, self._primary_ctx)  # type: ignore[attr-defined]
            except BaseException as exc:
                stop_error = exc
            finally:
                if self._sidecar is not None and self._sidecar_ctx is not None:
                    try:
                        self._sidecar.stop(  # type: ignore[attr-defined]
                            self._sidecar_state, self._sidecar_ctx
                        )
                    except BaseException as exc:
                        if stop_error is None:
                            stop_error = exc

            if exc_type is not None or stop_error is not None:
                bundle_mod.cleanup_failed_run(
                    self._out_dir,
                    existed_before=self._existed_before,
                    raw_dir=self._primary_ctx.raw_dir,
                    keep_raw=self._keep_raw,
                    sidecar_raw_dir=sc_raw,
                )
                if exc_type is None and stop_error is not None:
                    raise stop_error
                return

            primary_tables = self._primary.convert(  # type: ignore[attr-defined]
                self._primary_ctx, self._primary_state
            )
            sidecar_tables: Mapping[str, base.TableOutput] = {}
            if self._sidecar is not None and self._sidecar_ctx is not None:
                sidecar_tables = self._sidecar.convert(  # type: ignore[attr-defined]
                    self._sidecar_ctx, self._sidecar_state
                )
            merged = base.tag_rank(
                _merge_tables(
                    primary_tables,
                    self._primary_ctx.recorder.to_tables(),
                    sidecar_tables,
                )
            )
            primary_name = _profiler_name(self._primary)
            sidecar_name = (
                _profiler_name(self._sidecar)
                if self._sidecar is not None
                else None
            )
            written, raw_paths, bundle_meta = bundle_mod.write_canonical_bundle(
                self._out_dir,
                merged,
                label=self._label,
                profiler=primary_name,
                sidecar=sidecar_name,
                command=None,
                duration_s=duration_s,
                options=self._options,
                profiler_args=self._profiler_args,
                metadata=self._metadata,
                raw_dir=self._primary_ctx.raw_dir,
                keep_raw=self._keep_raw,
                sidecar_raw_dir=sc_raw,
                world_size=base.launcher_rank()[1],
            )
            resolved_bundle = discovery.resolve_bundle(self._out_dir)
            self._result = base.ProfileResult(
                bundle_dir=self._out_dir,
                bundle=resolved_bundle,
                tables=written,
                raw_paths=raw_paths,
                profiler=primary_name,
                sidecar=sidecar_name,
                duration_s=duration_s,
                exit_code=0,
                metadata=bundle_meta,
            )
            return
        except BaseException:
            if exc_type is None:
                bundle_mod.cleanup_failed_run(
                    self._out_dir,
                    existed_before=self._existed_before,
                    raw_dir=self._primary_ctx.raw_dir,
                    keep_raw=self._keep_raw,
                    sidecar_raw_dir=sc_raw,
                )
            raise
        finally:
            if self._stage_tmp is not None:
                self._stage_tmp.cleanup()
                self._stage_tmp = None


def profile(
    profiler: str | plugins.Profiler,
    *,
    out_dir: str | pathlib.Path | None = None,
    label: str | None = None,
    sidecar: str | plugins.Profiler | None = None,
    keep_raw: bool = False,
    overwrite: bool = False,
    options: Mapping[str, Any] | None = None,
    sidecar_options: Mapping[str, Any] | None = None,
    profiler_args: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> ProfileSession:
    """Returns a context manager that profiles a Python block into a CTA bundle.

    Args:
        profiler: Registered profiler name (e.g. ``"cprofile"``, ``"kineto"``,
            ``"jax"``, ``"chakra"``, ``"jtop"``) or a custom profiler instance.
        out_dir: Destination RunBundle directory; defaults to
            ``./cta_profiles/<label_or_profiler>_<YYYYMMDD_HHMMSS>/``.
        label: Run label stored in ``bundle.yaml``.
        sidecar: Optional sidecar profiler name or instance (e.g. ``"jtop"``).
        keep_raw: If True, keep raw profiler files under ``<out_dir>/raw/``.
        overwrite: If True, allow overwriting an existing non-empty directory.
        options: Profiler-specific structured options.
        sidecar_options: Options passed to the sidecar profiler.
        profiler_args: Extra raw arguments passed through to the profiler.
        metadata: Extra key/value metadata written into ``bundle.yaml``.

    Returns:
        A :class:`ProfileSession` context manager whose ``.result`` attribute
        holds the :class:`cta.profiling.base.ProfileResult` after a clean exit.
    """
    return ProfileSession(
        profiler,
        out_dir=out_dir,
        label=label,
        sidecar=sidecar,
        keep_raw=keep_raw,
        overwrite=overwrite,
        options=options,
        sidecar_options=sidecar_options,
        profiler_args=profiler_args,
        metadata=metadata,
    )


def profile_command(
    profiler: str | plugins.Profiler,
    command: Sequence[str],
    *,
    out_dir: str | pathlib.Path | None = None,
    label: str | None = None,
    sidecar: str | plugins.Profiler | None = None,
    keep_raw: bool = False,
    overwrite: bool = False,
    options: Mapping[str, Any] | None = None,
    sidecar_options: Mapping[str, Any] | None = None,
    profiler_args: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | pathlib.Path | None = None,
) -> base.ProfileResult:
    """Runs an external command under a CTA wrapper profiler.

    Supports subprocess profilers (``nsys``, ``ncu``, ``tensorrt``, ``perf``,
    ``cprofile``, ``kineto``, ``jax``, ``chakra``), standalone sidecar
    profilers (``jtop``), and custom hooks registered via
    :func:`cta.register_profiler`.

    On non-zero exit code or ``KeyboardInterrupt``, skips conversion, cleans
    up the output directory (preserving ``raw/`` only if ``keep_raw=True``),
    and raises :class:`cta.profiling.base.ProfileCommandError` (or re-raises
    ``KeyboardInterrupt``).

    Args:
        profiler: Registered profiler name or profiler instance.
        command: Target command argv to profile (must be non-empty).
        out_dir: Destination RunBundle directory, or None for timestamped
            default under ``./cta_profiles/``.
        label: Display label stored in ``bundle.yaml``.
        sidecar: Optional sidecar profiler to co-record alongside primary.
        keep_raw: If True, keep raw profiler files under ``<out_dir>/raw/``.
        overwrite: If True, allow overwriting an existing non-empty directory.
        options: Structured profiler options (``--opt key=value``).
        sidecar_options: Options passed to the sidecar profiler.
        profiler_args: Extra raw CLI flags passed through to the profiler.
        metadata: Extra key/value metadata written into ``bundle.yaml``.
        env: Optional environment mapping for the child process.
        cwd: Optional working directory for the child process.

    Returns:
        The :class:`cta.profiling.base.ProfileResult` of the captured bundle.

    Raises:
        ValueError: ``command`` is empty or the profiler mode is unsupported.
        FileExistsError: Explicit ``out_dir`` is non-empty without overwrite.
        ProfileCommandError: The wrapped command exited non-zero.
    """
    cmd_tuple = tuple(str(part) for part in command)
    if not cmd_tuple:
        raise ValueError("profile_command requires a non-empty command.")

    primary = resolve_profiler(profiler)
    primary_name = _profiler_name(primary)
    primary_modes = _profiler_modes(primary)
    is_subprocess = "subprocess" in primary_modes
    is_sidecar_only = not is_subprocess and "sidecar" in primary_modes
    if not is_subprocess and not is_sidecar_only:
        raise ValueError(
            f"Profiler '{primary_name}' only supports modes {primary_modes} "
            "and cannot wrap a subprocess command; use 'with cta.profile(...)'."
        )

    sidecar_obj: plugins.Profiler | None = None
    if sidecar is not None:
        sidecar_obj = resolve_profiler(sidecar)
        if "sidecar" not in _profiler_modes(sidecar_obj):
            raise ValueError(
                f"Profiler '{_profiler_name(sidecar_obj)}' does not support "
                "sidecar mode."
            )

    resolved_out_dir, existed_before = bundle_mod.resolve_out_dir(
        out_dir,
        profiler=primary_name,
        label=label,
        overwrite=overwrite,
    )
    run_label = label or resolved_out_dir.name
    opts = dict(options or {})
    sc_opts = dict(sidecar_options or {})
    extra_args = tuple(str(arg) for arg in profiler_args)

    with tempfile.TemporaryDirectory(prefix="cta_profile_") as stage_name:
        stage_root = pathlib.Path(stage_name)
        raw_dir = stage_root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tables_dir = stage_root / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        primary_ctx = base.ProfilerContext(
            raw_dir=raw_dir,
            tables_dir=tables_dir,
            options=opts,
            profiler_args=extra_args,
            recorder=recorder_mod.TraceRecorder(),
            keep_raw=keep_raw,
            label=run_label,
            env=env,
            cwd=cwd,
        )
        sidecar_ctx: base.ProfilerContext | None = None
        sc_raw = stage_root / "sidecar_raw"
        if sidecar_obj is not None:
            sc_raw.mkdir(parents=True, exist_ok=True)
            sc_tables = stage_root / "sidecar_tables"
            sc_tables.mkdir(parents=True, exist_ok=True)
            sidecar_ctx = base.ProfilerContext(
                raw_dir=sc_raw,
                tables_dir=sc_tables,
                options=sc_opts,
                profiler_args=(),
                recorder=recorder_mod.TraceRecorder(),
                keep_raw=keep_raw,
                label=run_label,
            )

        primary_state: Any = None
        sidecar_state: Any = None
        primary_started = False
        sidecar_started = False

        try:
            if is_subprocess:
                prepare = getattr(primary, "prepare", None)
                if callable(prepare):
                    prepare(primary_ctx)
                wrapped_cmd = primary.build_command(cmd_tuple, primary_ctx)  # type: ignore[attr-defined]
            else:
                wrapped_cmd = list(cmd_tuple)

            if sidecar_obj is not None and sidecar_ctx is not None:
                sidecar_state = sidecar_obj.start(sidecar_ctx)  # type: ignore[attr-defined]
                sidecar_started = True
            if is_sidecar_only:
                primary_state = primary.start(primary_ctx)  # type: ignore[attr-defined]
                primary_started = True

            t0 = time.perf_counter_ns()
            completed = subprocess.run(
                wrapped_cmd,
                check=False,
                env=dict(env) if env is not None else None,
                cwd=str(cwd) if cwd is not None else None,
            )
            duration_s = (time.perf_counter_ns() - t0) / 1e9
        except BaseException:
            if primary_started:
                with contextlib.suppress(Exception):
                    primary.stop(primary_state, primary_ctx)  # type: ignore[attr-defined]
            if sidecar_started and sidecar_obj is not None and sidecar_ctx:
                with contextlib.suppress(Exception):
                    sidecar_obj.stop(sidecar_state, sidecar_ctx)  # type: ignore[attr-defined]
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise

        stop_error: BaseException | None = None
        if primary_started:
            try:
                primary.stop(primary_state, primary_ctx)  # type: ignore[attr-defined]
            except BaseException as exc:
                stop_error = exc
        if sidecar_started and sidecar_obj is not None and sidecar_ctx:
            try:
                sidecar_obj.stop(sidecar_state, sidecar_ctx)  # type: ignore[attr-defined]
            except BaseException as exc:
                if stop_error is None:
                    stop_error = exc

        if completed.returncode != 0:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise base.ProfileCommandError(
                completed.returncode, cmd_tuple, primary_name
            )
        if stop_error is not None:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise stop_error

        try:
            if is_subprocess:
                primary_tables = primary.convert(primary_ctx)  # type: ignore[attr-defined]
            else:
                primary_tables = primary.convert(primary_ctx, primary_state)  # type: ignore[attr-defined]
            sidecar_tables: Mapping[str, base.TableOutput] = {}
            if sidecar_obj is not None and sidecar_ctx is not None:
                sidecar_tables = sidecar_obj.convert(sidecar_ctx, sidecar_state)  # type: ignore[attr-defined]
            merged = base.tag_rank(
                _merge_tables(
                    primary_tables,
                    primary_ctx.recorder.to_tables(),
                    sidecar_tables,
                )
            )
            sidecar_name = (
                _profiler_name(sidecar_obj) if sidecar_obj is not None else None
            )
            written, raw_paths, bundle_meta = bundle_mod.write_canonical_bundle(
                resolved_out_dir,
                merged,
                label=run_label,
                profiler=primary_name,
                sidecar=sidecar_name,
                command=cmd_tuple,
                duration_s=duration_s,
                options=opts,
                profiler_args=extra_args,
                metadata=metadata,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
                world_size=base.launcher_rank()[1],
            )
            resolved_bundle = discovery.resolve_bundle(resolved_out_dir)
            return base.ProfileResult(
                bundle_dir=resolved_out_dir,
                bundle=resolved_bundle,
                tables=written,
                raw_paths=raw_paths,
                profiler=primary_name,
                sidecar=sidecar_name,
                duration_s=duration_s,
                exit_code=0,
                metadata=bundle_meta,
            )
        except BaseException:
            bundle_mod.cleanup_failed_run(
                resolved_out_dir,
                existed_before=existed_before,
                raw_dir=raw_dir,
                keep_raw=keep_raw,
                sidecar_raw_dir=sc_raw,
            )
            raise
