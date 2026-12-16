"""Unit tests for the zero-C++ fast optimizations and math replacements."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import polars as pl
import pytest

from cta._fast import _arrow
from cta._fast import analysis as fast_analysis
from cta.adapters import common
from cta.analysis import _stats_math
from cta.analysis import alignment
from cta.analysis import intervals
from cta.ingest import cache


def test_arrow_capsule_zero_copy_roundtrip_without_pyarrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    for texts in (
        [],
        [""],
        ["", "alpha", "beta_123", "日本語🚀", ""],
        [f"kernel_{i}" for i in range(5000)],
    ):
        buf = bytearray()
        ends: list[int] = []
        for text in texts:
            buf.extend(text.encode("utf-8"))
            ends.append(len(buf))
        series = common.strings_from_ends(
            np.asarray(ends, dtype=np.uint64),
            np.frombuffer(buf, dtype=np.uint8),
        )
        assert series.dtype == pl.String
        assert series.to_list() == texts

    with pytest.raises(ValueError, match="offsets"):
        _arrow.LargeStringArray(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)
        )


def test_stats_math_student_t_welch_mwu_theil_sen_and_kendall() -> None:
    # Known exact Student-t 97.5% critical values.
    assert _stats_math.student_t_ppf(0.975, df=1) == pytest.approx(
        12.7062047364, rel=1e-9
    )
    assert _stats_math.student_t_ppf(0.975, df=10) == pytest.approx(
        2.2281388519, rel=1e-9
    )
    assert _stats_math.student_t_ppf(0.975, df=100) == pytest.approx(
        1.9839715184, rel=1e-9
    )
    assert _stats_math.student_t_ppf(0.5, df=5) == 0.0

    # Welch t-test & Mann-Whitney U on clearly separated vs identical samples.
    a = np.array([10.0, 10.2, 9.8, 10.1, 9.9])
    b = np.array([15.0, 15.3, 14.7, 15.1, 14.9])
    assert _stats_math.welch_ttest_pvalue(a, b) < 1e-6
    assert _stats_math.mannwhitneyu_pvalue(a, b) == pytest.approx(
        2.0 / 252.0, rel=1e-9
    )
    assert _stats_math.welch_ttest_pvalue(a, a) == pytest.approx(1.0)
    assert _stats_math.mannwhitneyu_pvalue(a, a) == pytest.approx(1.0)

    # Larger tied Mann-Whitney U (asymptotic path).
    rng = np.random.default_rng(7)
    x = np.round(rng.normal(0.0, 1.0, 30), 1)
    y = np.round(rng.normal(1.5, 1.0, 30), 1)
    assert _stats_math.mannwhitneyu_pvalue(x, y) < 1e-4

    # Theil-Sen exact linear recovery and Kendall tau significance.
    xs = np.arange(20, dtype=np.float64)
    ys = 3.0 * xs + 7.0
    slope, intercept = _stats_math.theil_sen(xs, ys)
    assert slope == pytest.approx(3.0)
    assert intercept == pytest.approx(7.0)
    assert _stats_math.kendall_tau_pvalue(xs, ys) < 1e-6


def test_cython_timeline_overlap_matches_naive_reference() -> None:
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
            got = fast_analysis.timeline_overlap(
                cs, ce, ms, me, window_start=w0, window_end=w1
            )
            ref = naive_overlap(cs, ce, ms, me, w0, w1)
            assert got == ref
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


def test_unique_alignment_matches_polars_op_family_expr() -> None:
    sample_names = [
        "ncclKernel_AllReduce_RING",
        "ncclAllGather",
        "c10d::reduce_scatter_",
        "all_to_all_v",
        "ncclBroadcast",
        "ncclSend",
        "flash_fwd_kernel",
        "cudnn_conv2d_fprop",
        "ampere_sgemm_128x128",
        "rmsnorm_fwd",
        "softmax_warp_forward",
        "Memcpy HtoD",
        "Memcpy DtoH",
        "Memcpy DtoD",
        "cudaMemsetAsync",
        "embedding_gather",
        "triton_red_fused_sum",
        "vectorized_elementwise_gelu",
        "mystery_custom_op",
    ] * 10
    df = pl.DataFrame({"name": sample_names})
    enriched = alignment.enrich_ops_df(df)
    expected = df.select(alignment.op_family_expr("name").alias("op_family"))[
        "op_family"
    ]
    assert enriched["op_family"].to_list() == expected.to_list()


def test_table_session_serves_ingested_tables_from_ram(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})
    read_calls = 0
    real_read = pl.read_parquet

    def counting_read(*args: object, **kwargs: object) -> pl.DataFrame:
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "read_parquet", counting_read)

    with cache.table_session():
        paths = common.write_tables(tmp_path / "t", {"demo": df})
        # Served directly from RAM without calling pl.read_parquet!
        loaded = cache.read_table(paths["demo"])
        assert loaded.equals(df)
        assert read_calls == 0

    # Outside session, reading hits disk once; inside a new session, once total.
    with cache.table_session():
        loaded1 = cache.read_table(paths["demo"])
        loaded2 = cache.read_table(paths["demo"])
        assert loaded1.equals(df) and loaded2.equals(df)
        assert read_calls == 1
