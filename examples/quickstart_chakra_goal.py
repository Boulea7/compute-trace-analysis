"""Quickstart: distributed Chakra-ET and GOAL schedule comparison.

Checks that a Chakra-ET run matches a compiled GOAL schedule, compares two
distributed runs, prints the Markdown report, and writes PDF figures.
"""

from __future__ import annotations

import pathlib
import sys

import cta


def main(
    baseline_chakra: pathlib.Path,
    candidate_chakra: pathlib.Path,
    goal_schedule: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    """Runs the distributed quickstart on the given trace paths.

    Args:
        baseline_chakra: Directory or file of the baseline Chakra-ET run.
        candidate_chakra: Directory or file of the candidate Chakra-ET run.
        goal_schedule: GOAL ``.goal`` or ``.bin`` schedule to verify against
            ``baseline_chakra``.
        out_dir: Directory for the Parquet cache and generated figures.
    """
    cache_dir = out_dir / ".cta_cache"
    verdict = cta.verify_chakra_goal_equivalence(
        baseline_chakra,
        goal_schedule,
        collective_algorithm="ring",
        cache_dir=cache_dir,
    )
    print(f"Chakra-ET <-> GOAL equivalent: {verdict.equivalent}")
    print(verdict.checks)

    report = cta.compare(
        baseline_chakra,
        candidate_chakra,
        labels=["Baseline", "Candidate"],
        cache_dir=cache_dir,
    )
    print("\n" + report.to_markdown())

    figures_dir = out_dir / "figures"
    for kind in ("breakdown", "skew", "traffic_delta"):
        report.plot(kind=kind, path=figures_dir / f"{kind}.pdf")
    print(f"Generated vector PDF figures in {figures_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(
            "Usage: quickstart_chakra_goal.py "
            "<baseline_chakra> <candidate_chakra> <goal_schedule> <out_dir>"
        )
    main(
        pathlib.Path(sys.argv[1]),
        pathlib.Path(sys.argv[2]),
        pathlib.Path(sys.argv[3]),
        pathlib.Path(sys.argv[4]),
    )
