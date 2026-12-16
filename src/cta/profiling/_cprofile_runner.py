"""Stdlib-only ``cProfile`` runner, executed by path in the target interpreter.

``python -m cProfile`` swallows ``SystemExit``, so a script ending in
``sys.exit(3)`` exits 0 and the capture looks like a success. This runner lets
the exit code through. The target interpreter does not need CTA installed, so
keep this file free of third-party and CTA imports.

usage: python _cprofile_runner.py <out.pstats> <builtins:0|1> <target...>
"""

from __future__ import annotations

import cProfile
import os
import runpy
import sys


def _set_import_root(root: str) -> None:
    """Puts ``root`` on ``sys.path`` as plain ``python <target>`` would."""
    own_dir = os.path.dirname(os.path.abspath(__file__))
    if sys.path and sys.path[0] == own_dir:
        sys.path[0] = root  # else this package's modules shadow the target's
    else:
        sys.path.insert(0, root)


def main() -> None:
    """Profiles the target and dumps the stats, however the target ends."""
    out_path, builtins_flag = sys.argv[1], sys.argv[2]
    target = sys.argv[3:]
    if target[0] == "-m":
        sys.argv = [target[1], *target[2:]]
        _set_import_root(os.getcwd())

        def run() -> None:
            runpy.run_module(target[1], run_name="__main__", alter_sys=True)

    elif target[0] == "-c":
        code = compile(target[1], "<string>", "exec")
        sys.argv = ["-c", *target[2:]]
        _set_import_root("")

        def run() -> None:
            exec(code, {"__name__": "__main__"})

    else:
        sys.argv = list(target)
        _set_import_root(os.path.dirname(os.path.abspath(target[0])))

        def run() -> None:
            runpy.run_path(target[0], run_name="__main__")

    profiler = cProfile.Profile(builtins=builtins_flag == "1")
    profiler.enable()
    try:
        run()
    finally:
        profiler.disable()
        profiler.dump_stats(out_path)


if __name__ == "__main__":
    main()
