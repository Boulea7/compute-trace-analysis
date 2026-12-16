"""Exact lightweight statistics helpers replacing ``scipy.stats``.

Implements the five statistical routines used by CTA (Student-t PPF, Welch's
two-sample t-test, Mann-Whitney U test, Theil-Sen median slope, and Kendall's
tau-b p-value) using only Python's standard ``math`` module and NumPy.
"""

from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluates the continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf_two_sided(t_abs: float, df: float) -> float:
    """Two-sided survival function ``P(|T| >= t_abs)`` for Student-t."""
    if not math.isfinite(t_abs) or df <= 0.0:
        return 0.0 if math.isinf(t_abs) else 1.0
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, betainc(0.5 * df, 0.5, x)))


def student_t_ppf(q: float, df: float) -> float:
    """Quantile (inverse CDF) of Student's t-distribution at ``q`` in (0, 1)."""
    if q <= 0.0 or q >= 1.0 or df <= 0.0:
        raise ValueError("student_t_ppf requires 0 < q < 1 and df > 0")
    if q == 0.5:
        return 0.0
    sign = 1.0 if q > 0.5 else -1.0
    target_two_sided = 2.0 * (1.0 - q) if q > 0.5 else 2.0 * q
    # Bracket [lo, hi] where student_t_sf_two_sided(hi, df) <= target_two_sided
    lo = 0.0
    hi = 1.0
    while student_t_sf_two_sided(hi, df) > target_two_sided:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_sf_two_sided(mid, df) > target_two_sided:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return sign * 0.5 * (lo + hi)


def welch_ttest_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Welch's unequal-variance t-test p-value."""
    na = len(a)
    nb = len(b)
    if na < 2 or nb < 2:
        return 1.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    sa = va / na
    sb = vb / nb
    se2 = sa + sb
    if se2 <= 0.0:
        return 1.0 if float(np.mean(a)) == float(np.mean(b)) else 0.0
    t_val = abs(float(np.mean(a)) - float(np.mean(b))) / math.sqrt(se2)
    denom = (sa * sa) / (na - 1) + (sb * sb) / (nb - 1)
    if denom <= 0.0:
        return 1.0
    df = (se2 * se2) / denom
    return student_t_sf_two_sided(t_val, df)


def _rankdata_average(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes 1-based average ranks and tie group counts."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    return ranks, np.asarray(tie_counts, dtype=np.int64)


def _mwu_exact_cdf(u: int, n1: int, n2: int) -> float:
    """Exact CDF P(U <= u) for Mann-Whitney U without ties."""
    total = math.comb(n1 + n2, n1)
    # dp[k][s] = number of subsets of size k from {0..n2} summing to s
    max_u = min(u, n1 * n2)
    dp = [[0] * (max_u + 1) for _ in range(n1 + 1)]
    dp[0][0] = 1
    for step in range(1, n1 + n2 + 1):
        upper_k = min(step, n1)
        for k in range(upper_k, 0, -1):
            row = dp[k]
            prev = dp[k - 1]
            # Choosing item `step` adds (step - k) to U
            add = step - k
            if add <= max_u:
                for s in range(max_u, add - 1, -1):
                    row[s] += prev[s - add]
    return sum(dp[n1]) / total


def mannwhitneyu_pvalue(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Mann-Whitney U p-value (exact when small & untied)."""
    n1 = len(x)
    n2 = len(y)
    if n1 == 0 or n2 == 0:
        return 1.0
    combined = np.concatenate([x, y])
    ranks, ties = _rankdata_average(combined)
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    u2 = n1 * n2 - u1
    u_min = min(u1, u2)

    if len(ties) == 0 and n1 <= 8 and n2 <= 8:
        p = 2.0 * _mwu_exact_cdf(int(round(u_min)), n1, n2)
        return min(1.0, max(0.0, p))

    n = n1 + n2
    tie_term = float(np.sum(ties * (ties * ties - 1))) if len(ties) else 0.0
    sigma2 = (n1 * n2 / 12.0) * ((n + 1) - tie_term / (n * (n - 1)))
    if sigma2 <= 0.0:
        return 1.0
    mean_u = 0.5 * n1 * n2
    z = (abs(u1 - mean_u) - 0.5) / math.sqrt(sigma2)
    if z <= 0.0:
        return 1.0
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))


def theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Returns Theil-Sen median ``(slope, intercept)`` for ``y`` vs ``x``."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    dx = xv[:, None] - xv[None, :]
    dy = yv[:, None] - yv[None, :]
    i_idx, j_idx = np.triu_indices(len(xv), k=1)
    dx_u = dx[i_idx, j_idx]
    dy_u = dy[i_idx, j_idx]
    valid = dx_u != 0.0
    if not np.any(valid):
        return 0.0, float(np.median(yv))
    slope = float(np.median(dy_u[valid] / dx_u[valid]))
    intercept = float(np.median(yv) - slope * np.median(xv))
    return slope, intercept


def kendall_tau_pvalue(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided p-value for Kendall's tau-b rank correlation."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = len(xv)
    if n < 2:
        return 1.0
    i_idx, j_idx = np.triu_indices(n, k=1)
    sx = np.sign(xv[j_idx] - xv[i_idx])
    sy = np.sign(yv[j_idx] - yv[i_idx])
    prod = sx * sy
    concordant = int(np.sum(prod > 0))
    discordant = int(np.sum(prod < 0))
    s_stat = concordant - discordant

    _, tx_counts = np.unique(xv, return_counts=True)
    _, ty_counts = np.unique(yv, return_counts=True)
    tx_ties = tx_counts[tx_counts > 1]
    ty_ties = ty_counts[ty_counts > 1]

    v0 = n * (n - 1) * (2 * n + 5)
    vt = int(np.sum(tx_ties * (tx_ties - 1) * (2 * tx_ties + 5)))
    vu = int(np.sum(ty_ties * (ty_ties - 1) * (2 * ty_ties + 5)))
    v1 = int(np.sum(tx_ties * (tx_ties - 1))) * int(
        np.sum(ty_ties * (ty_ties - 1))
    )
    v2 = int(np.sum(tx_ties * (tx_ties - 1) * (tx_ties - 2))) * int(
        np.sum(ty_ties * (ty_ties - 1) * (ty_ties - 2))
    )
    var_s = (
        (v0 - vt - vu) / 18.0
        + v1 / (2.0 * n * (n - 1))
        + (v2 / (9.0 * n * (n - 1) * (n - 2)) if n > 2 else 0.0)
    )
    if var_s <= 0.0:
        return 1.0
    z = abs(s_stat) / math.sqrt(var_s)
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))
