"""Tests for interval nesting and overlap (``cta.analysis.intervals``)."""

from __future__ import annotations

import numpy as np

from cta.analysis import _intervals
from cta.analysis import intervals


def test_nesting_parents_match_a_plain_loop() -> None:
    rng = np.random.default_rng(3)
    starts = np.sort(rng.integers(0, 1000, size=500)).astype(np.int64)
    ends = starts + rng.integers(1, 200, size=500)
    order = np.lexsort((-ends, starts))
    starts, ends = starts[order], ends[order]
    expected: list[int] = []
    open_ranges: list[int] = []
    for i in range(len(starts)):
        while open_ranges and ends[open_ranges[-1]] <= starts[i]:
            open_ranges.pop()
        expected.append(open_ranges[-1] if open_ranges else -1)
        open_ranges.append(i)
    assert _intervals.nesting_parents(starts, ends).tolist() == expected
    assert _intervals.nesting_parents(starts[:0], ends[:0]).tolist() == []


def test_timeline_overlap_matches_naive_reference() -> None:
    def naive_overlap(
        cs: np.ndarray,
        ce: np.ndarray,
        ms: np.ndarray,
        me: np.ndarray,
        w0: int | None,
        w1: int | None,
    ) -> tuple[int, int, int, int, int]:
        vc = [(int(s), int(e)) for s, e in zip(cs, ce, strict=True) if e > s]
        vm = [(int(s), int(e)) for s, e in zip(ms, me, strict=True) if e > s]
        if not vc and not vm:
            w = max(0, w1 - w0) if (w0 is not None and w1 is not None) else 0
            return (w, 0, 0, 0, w)
        lo = w0 if w0 is not None else min(s for s, _ in vc + vm)
        hi = w1 if w1 is not None else max(e for _, e in vc + vm)
        if hi <= lo:
            return (0, 0, 0, 0, 0)
        pts = sorted(
            {lo, hi} | {min(max(x, lo), hi) for seg in vc + vm for x in seg}
        )
        c_only = m_only = both = 0
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            mid = 0.5 * (a + b)
            in_c = any(s <= mid <= e for s, e in vc)
            in_m = any(s <= mid <= e for s, e in vm)
            if in_c and in_m:
                both += b - a
            elif in_c:
                c_only += b - a
            elif in_m:
                m_only += b - a
        win = hi - lo
        return (win, c_only, m_only, both, win - (c_only + m_only + both))

    rng = np.random.default_rng(123)
    for _ in range(30):
        nc = int(rng.integers(0, 60))
        nm = int(rng.integers(0, 60))
        cs = rng.integers(0, 200, nc, dtype=np.int64)
        ce = cs + rng.integers(-5, 40, nc, dtype=np.int64)
        ms = rng.integers(0, 200, nm, dtype=np.int64)
        me = ms + rng.integers(-5, 40, nm, dtype=np.int64)
        for w0, w1 in ((None, None), (20, 150), (150, 20), (0, 300)):
            ref = naive_overlap(cs, ce, ms, me, w0, w1)
            bd = intervals.compute_timeline_overlap(
                cs, ce, ms, me, window_start=w0, window_end=w1
            )
            assert (
                bd.window_ns,
                bd.compute_only_ns,
                bd.comm_only_ns,
                bd.overlap_ns,
                bd.idle_ns,
            ) == ref


def test_missing_launch_uses_exact_gpu_start_across_threads() -> None:
    start = 1_712_345_678_901_234_500
    threads = {1: intervals.build_thread_ranges([(start, start + 1, 0)])}
    # The representable float just before start must not match the thread.
    before = start - 68
    for launches in (
        np.array([-1, -1, before]),
        np.array([np.nan, np.nan, float(before)]),
    ):
        ids = intervals.assign_ranges(
            threads,
            np.array([start]),
            launches,
            np.array([-1, -1, 1]),
            np.array([start, start - 1, start]),
        )
        assert ids.tolist() == [0, -1, -1]
