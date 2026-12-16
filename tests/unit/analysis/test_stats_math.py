"""Tests for statistical routines in ``cta.analysis._stats_math``."""

from __future__ import annotations

import numpy as np
import pytest

from cta.analysis import _stats_math


def test_student_t_welch_mwu_theil_sen_and_kendall() -> None:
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
