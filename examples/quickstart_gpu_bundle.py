"""Quickstart: multi-artifact GPU RunBundle comparison.

Compares two GPU RunBundle directories (for example Nsight Systems + TensorRT
+ Jetson jtop), prints the Markdown report, and exports reports and figures.
"""

from __future__ import annotations

import pathlib
import sys

import cta


def main(
    baseline_bundle: pathlib.Path,
    candidate_bundle: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    """Runs the GPU bundle quickstart on the given RunBundle directories.

    Args:
        baseline_bundle: Baseline trace file or RunBundle directory.
        candidate_bundle: Candidate trace file or RunBundle directory.
        out_dir: Directory for the Parquet cache and exported artifacts.
    """
    report = cta.compare(
        baseline_bundle,
        candidate_bundle,
        labels=["Baseline", "Candidate"],
        warmup_steps=2,
        cache_dir=out_dir / ".cta_cache",
    )
    print(report.to_markdown())

    artifacts_dir = out_dir / "artifacts"
    paths_by_format = report.export(
        artifacts_dir,
        formats=("markdown", "csv", "json", "pdf"),
    )
    report.plot(kind="tornado", path=artifacts_dir / "tornado.pdf")
    print(f"Exported {len(paths_by_format) + 1} report & figure files.")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: quickstart_gpu_bundle.py "
            "<baseline_bundle> <candidate_bundle> <out_dir>"
        )
    main(
        pathlib.Path(sys.argv[1]),
        pathlib.Path(sys.argv[2]),
        pathlib.Path(sys.argv[3]),
    )
