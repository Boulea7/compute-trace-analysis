# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Interval nesting, ancestor walking, and timeline overlap sweep-line."""

from libc.stdint cimport int8_t, int64_t
from libc.stdlib cimport free, malloc

import numpy as np
cimport numpy as cnp

cnp.import_array()

def innermost_range_walk(
    const int64_t[::1] parent,
    const int64_t[::1] ends,
    const int64_t[::1] range_ids,
    const int64_t[::1] miss_query_ns,
    const int64_t[::1] latest,
    const int64_t[::1] miss_indices,
    int64_t[::1] out_range_ids,
) -> None:
    """Walks enclosing parents for queries whose latest-starting range ended."""
    cdef Py_ssize_t k, n_miss = miss_indices.shape[0]
    cdef Py_ssize_t n = parent.shape[0], m = out_range_ids.shape[0]
    if ends.shape[0] != n or range_ids.shape[0] != n:
        raise ValueError("parent, ends and range_ids must have the same length")
    if latest.shape[0] != m:
        raise ValueError("latest and out_range_ids must have the same length")
    if miss_query_ns.shape[0] != n_miss:
        raise ValueError(
            "miss_indices and miss_query_ns must have the same length"
        )
    cdef int64_t idx, cur, anc, q
    cdef bint bad = False
    with nogil:
        for k in range(n_miss):
            idx = miss_indices[k]
            if idx < 0 or idx >= m:
                bad = True
                break
            cur = latest[idx]
            if cur < 0 or cur >= n:
                bad = True
                break
            q = miss_query_ns[k]
            anc = parent[cur]
            while anc >= 0 and anc < cur and q > ends[anc]:
                cur = anc
                anc = parent[cur]
            if anc < -1 or anc >= cur:
                bad = True
                break
            if anc >= 0:
                out_range_ids[idx] = range_ids[anc]
    if bad:
        raise ValueError(
            "miss_indices, latest or parent points outside the ranges"
        )


def nesting_parents(
    const int64_t[::1] starts,
    const int64_t[::1] ends,
) -> cnp.ndarray:
    """Returns the enclosing range index for each sorted range, or -1."""
    cdef Py_ssize_t n = starts.shape[0]
    if ends.shape[0] != n:
        raise ValueError("starts and ends must have the same length")
    cdef cnp.ndarray[int64_t, ndim=1] result = np.empty(n, dtype=np.int64)
    if n == 0:
        return result
    cdef int64_t[::1] out = result
    cdef Py_ssize_t* stack = <Py_ssize_t*>malloc(<size_t>n * sizeof(Py_ssize_t))
    if stack == NULL:
        raise MemoryError()
    cdef Py_ssize_t i, top = 0
    cdef int64_t s_i
    try:
        with nogil:
            for i in range(n):
                s_i = starts[i]
                while top > 0 and ends[stack[top - 1]] <= s_i:
                    top -= 1
                if top > 0:
                    out[i] = <int64_t>stack[top - 1]
                else:
                    out[i] = -1
                stack[top] = i
                top += 1
    finally:
        free(stack)
    return result


# ---------------------------------------------------------------------------
# Sweep-line for compute/comm timeline overlap.

cdef struct _OverlapEvent:
    int64_t time
    int8_t dc
    int8_t dm


cdef inline void _ov_sift_down(
    _OverlapEvent* a, Py_ssize_t root, Py_ssize_t end
) noexcept nogil:
    cdef Py_ssize_t child, swap_idx
    cdef _OverlapEvent tmp
    while True:
        child = 2 * root + 1
        if child >= end:
            break
        swap_idx = root
        if a[swap_idx].time < a[child].time:
            swap_idx = child
        if child + 1 < end and a[swap_idx].time < a[child + 1].time:
            swap_idx = child + 1
        if swap_idx == root:
            break
        tmp = a[root]
        a[root] = a[swap_idx]
        a[swap_idx] = tmp
        root = swap_idx


cdef void _ov_sort(_OverlapEvent* a, Py_ssize_t n) noexcept nogil:
    """In-place nogil introsort (quicksort + insertion + heapsort fallback)."""
    cdef Py_ssize_t stack_lo[64]
    cdef Py_ssize_t stack_hi[64]
    cdef int stack_depth[64]
    cdef int sp = 0
    cdef Py_ssize_t lo, hi, i, j, mid, sz
    cdef int depth_lim
    cdef int64_t pivot
    cdef _OverlapEvent key, tmp

    if n < 2:
        return
    depth_lim = 0
    sz = n
    while sz > 1:
        sz >>= 1
        depth_lim += 2

    stack_lo[0] = 0
    stack_hi[0] = n
    stack_depth[0] = depth_lim
    sp = 1

    while sp > 0:
        sp -= 1
        lo = stack_lo[sp]
        hi = stack_hi[sp]
        depth_lim = stack_depth[sp]
        sz = hi - lo
        if sz <= 24:
            for i in range(lo + 1, hi):
                key = a[i]
                j = i - 1
                while j >= lo and a[j].time > key.time:
                    a[j + 1] = a[j]
                    j -= 1
                a[j + 1] = key
            continue
        if depth_lim <= 0:
            # Heapsort on slice [lo, hi)
            for i in range(sz // 2 - 1, -1, -1):
                _ov_sift_down(a + lo, i, sz)
            for i in range(sz - 1, 0, -1):
                tmp = a[lo]
                a[lo] = a[lo + i]
                a[lo + i] = tmp
                _ov_sift_down(a + lo, 0, i)
            continue

        # Median-of-three pivot.
        mid = lo + (sz >> 1)
        if a[mid].time < a[lo].time:
            tmp = a[lo]; a[lo] = a[mid]; a[mid] = tmp
        if a[hi - 1].time < a[lo].time:
            tmp = a[lo]; a[lo] = a[hi - 1]; a[hi - 1] = tmp
        if a[hi - 1].time < a[mid].time:
            tmp = a[mid]; a[mid] = a[hi - 1]; a[hi - 1] = tmp
        pivot = a[mid].time

        i = lo
        j = hi - 1
        while True:
            while a[i].time < pivot:
                i += 1
            while a[j].time > pivot:
                j -= 1
            if i >= j:
                break
            tmp = a[i]; a[i] = a[j]; a[j] = tmp
            i += 1
            j -= 1

        # Push larger half first so stack stays O(log n).
        if (j + 1 - lo) > (hi - (j + 1)):
            if j + 1 - lo > 1:
                stack_lo[sp] = lo; stack_hi[sp] = j + 1
                stack_depth[sp] = depth_lim - 1; sp += 1
            if hi - (j + 1) > 1:
                stack_lo[sp] = j + 1; stack_hi[sp] = hi
                stack_depth[sp] = depth_lim - 1; sp += 1
        else:
            if hi - (j + 1) > 1:
                stack_lo[sp] = j + 1; stack_hi[sp] = hi
                stack_depth[sp] = depth_lim - 1; sp += 1
            if j + 1 - lo > 1:
                stack_lo[sp] = lo; stack_hi[sp] = j + 1
                stack_depth[sp] = depth_lim - 1; sp += 1


def timeline_overlap(
    const int64_t[::1] compute_starts,
    const int64_t[::1] compute_ends,
    const int64_t[::1] comm_starts,
    const int64_t[::1] comm_ends,
    bint has_w0,
    int64_t w0,
    bint has_w1,
    int64_t w1,
) -> tuple[int, int, int, int, int]:
    """Computes ``(window, compute_only, comm_only, overlap, idle)`` in C."""
    cdef Py_ssize_t nc = compute_starts.shape[0]
    cdef Py_ssize_t nm = comm_starts.shape[0]
    cdef Py_ssize_t i, vc = 0, vm = 0, n_ev = 0, k = 0
    cdef int64_t s, e, min_s = 0, max_e = 0, start_ns, end_ns, window_ns
    cdef int64_t active_c = 0, active_m = 0, cur_t, next_t, dt
    cdef int64_t overlap_ns = 0, compute_only_ns = 0, comm_only_ns = 0, idle_ns
    cdef bint have_bounds = False
    cdef _OverlapEvent* evs = NULL
    if compute_ends.shape[0] != nc:
        raise ValueError(
            "compute_starts and compute_ends must have the same length"
        )
    if comm_ends.shape[0] != nm:
        raise ValueError("comm_starts and comm_ends must have the same length")

    with nogil:
        for i in range(nc):
            s = compute_starts[i]
            e = compute_ends[i]
            if e > s:
                vc += 1
                if not have_bounds:
                    min_s = s; max_e = e; have_bounds = True
                else:
                    if s < min_s: min_s = s
                    if e > max_e: max_e = e
        for i in range(nm):
            s = comm_starts[i]
            e = comm_ends[i]
            if e > s:
                vm += 1
                if not have_bounds:
                    min_s = s; max_e = e; have_bounds = True
                else:
                    if s < min_s: min_s = s
                    if e > max_e: max_e = e

    if vc == 0 and vm == 0:
        if has_w0 and has_w1 and w1 > w0:
            window_ns = w1 - w0
            return (int(window_ns), 0, 0, 0, int(window_ns))
        return (0, 0, 0, 0, 0)

    start_ns = w0 if has_w0 else min_s
    end_ns = w1 if has_w1 else max_e
    if end_ns <= start_ns:
        return (0, 0, 0, 0, 0)

    n_ev = 2 * (vc + vm)
    evs = <_OverlapEvent*>malloc(n_ev * sizeof(_OverlapEvent))
    if evs == NULL:
        raise MemoryError()
    try:
        with nogil:
            k = 0
            for i in range(nc):
                s = compute_starts[i]
                e = compute_ends[i]
                if e > s:
                    if s < start_ns: s = start_ns
                    elif s > end_ns: s = end_ns
                    if e < start_ns: e = start_ns
                    elif e > end_ns: e = end_ns
                    if e > s:
                        evs[k].time = s; evs[k].dc = 1; evs[k].dm = 0; k += 1
                        evs[k].time = e; evs[k].dc = -1; evs[k].dm = 0; k += 1
            for i in range(nm):
                s = comm_starts[i]
                e = comm_ends[i]
                if e > s:
                    if s < start_ns: s = start_ns
                    elif s > end_ns: s = end_ns
                    if e < start_ns: e = start_ns
                    elif e > end_ns: e = end_ns
                    if e > s:
                        evs[k].time = s; evs[k].dc = 0; evs[k].dm = 1; k += 1
                        evs[k].time = e; evs[k].dc = 0; evs[k].dm = -1; k += 1

            n_ev = k
            if n_ev >= 2:
                _ov_sort(evs, n_ev)
                i = 0
                while i < n_ev:
                    cur_t = evs[i].time
                    while i < n_ev and evs[i].time == cur_t:
                        active_c += evs[i].dc
                        active_m += evs[i].dm
                        i += 1
                    if i < n_ev:
                        next_t = evs[i].time
                        dt = next_t - cur_t
                        if dt > 0:
                            if active_c > 0 and active_m > 0:
                                overlap_ns += dt
                            elif active_c > 0:
                                compute_only_ns += dt
                            elif active_m > 0:
                                comm_only_ns += dt

            window_ns = end_ns - start_ns
            idle_ns = window_ns - (overlap_ns + compute_only_ns + comm_only_ns)
            if idle_ns < 0:
                idle_ns = 0
    finally:
        free(evs)

    return (
        int(window_ns),
        int(compute_only_ns),
        int(comm_only_ns),
        int(overlap_ns),
        int(idle_ns),
    )
