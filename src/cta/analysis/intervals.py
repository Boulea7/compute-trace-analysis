"""Interval arithmetic: compute/comm overlap and NVTX-style range nesting."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import Protocol

import numpy as np

from cta._fast import analysis as fast_analysis


class _NameLookup(Protocol):
    """Anything that gives the name of a range id: a list or a lazy lookup."""

    def __getitem__(self, index: int, /) -> str:
        """Returns the name of one range."""
        ...


class CodedNames:
    """Range names looked up through a code array, without a list of them.

    ``names`` are the distinct strings; range ``i`` is called
    ``names[codes[i]]``.
    """

    __slots__ = ("names", "codes")

    def __init__(self, names: Sequence[str], codes: np.ndarray) -> None:
        """Holds the distinct names and the name code of each range."""
        self.names = names
        self.codes = codes

    def __len__(self) -> int:
        """Returns the number of ranges."""
        return len(self.codes)

    def __getitem__(self, index: int) -> str:
        """Returns the name of range ``index``."""
        return self.names[int(self.codes[index])]


@dataclasses.dataclass(slots=True, frozen=True)
class OverlapBreakdown:
    """How a time window splits into compute, comm, overlap and idle time.

    Attributes:
        window_ns: Length of the analysed window.
        compute_only_ns: Time with compute active and no comm.
        comm_only_ns: Time with comm active and no compute.
        overlap_ns: Time with compute and comm both active.
        idle_ns: Time with neither active.
    """

    window_ns: int
    compute_only_ns: int
    comm_only_ns: int
    overlap_ns: int
    idle_ns: int

    @property
    def compute_total_ns(self) -> int:
        """The total time with compute active, overlapped or not."""
        return self.compute_only_ns + self.overlap_ns

    @property
    def comm_total_ns(self) -> int:
        """The total time with comm active, overlapped or not."""
        return self.comm_only_ns + self.overlap_ns

    @property
    def comm_overlap_ratio(self) -> float:
        """The fraction of comm time hidden behind compute (0 if no comm)."""
        comm_total_ns = self.comm_total_ns
        return (self.overlap_ns / comm_total_ns) if comm_total_ns > 0 else 0.0

    @property
    def gpu_busy_ratio(self) -> float:
        """The fraction of the window that is not idle (0 if empty)."""
        return (
            ((self.window_ns - self.idle_ns) / self.window_ns)
            if self.window_ns > 0
            else 0.0
        )


def compute_timeline_overlap(
    compute_starts: np.ndarray,
    compute_ends: np.ndarray,
    comm_starts: np.ndarray,
    comm_ends: np.ndarray,
    *,
    window_start: int | None = None,
    window_end: int | None = None,
) -> OverlapBreakdown:
    """Splits a window into compute-only, comm-only, overlap and idle time.

    An exact, vectorised sweep line in O((N + M) log(N + M)). Intervals may
    overlap within a class; empty or inverted intervals are ignored and the
    rest are clipped to the window.

    Args:
        compute_starts: Start times of the compute intervals (ns).
        compute_ends: End times of the compute intervals (ns).
        comm_starts: Start times of the comm/memcpy intervals (ns).
        comm_ends: End times of the comm/memcpy intervals (ns).
        window_start: Start of the window; defaults to the earliest start.
        window_end: End of the window; defaults to the latest end.

    Returns:
        The breakdown. Without valid intervals, the whole window (0 unless
        both bounds are given) is idle; an empty window gives all zeros.
    """
    compute_start = np.asarray(compute_starts, dtype=np.int64)
    compute_end = np.asarray(compute_ends, dtype=np.int64)
    comm_start = np.asarray(comm_starts, dtype=np.int64)
    comm_end = np.asarray(comm_ends, dtype=np.int64)

    is_valid_compute = compute_end > compute_start
    compute_start = compute_start[is_valid_compute]
    compute_end = compute_end[is_valid_compute]
    is_valid_comm = comm_end > comm_start
    comm_start = comm_start[is_valid_comm]
    comm_end = comm_end[is_valid_comm]

    num_compute, num_comm = len(compute_start), len(comm_start)
    if num_compute == 0 and num_comm == 0:
        idle_window_ns = (
            max(0, (window_end - window_start))
            if (window_start is not None and window_end is not None)
            else 0
        )
        return OverlapBreakdown(idle_window_ns, 0, 0, 0, idle_window_ns)

    if num_compute and num_comm:
        all_starts = np.concatenate([compute_start, comm_start])
        all_ends = np.concatenate([compute_end, comm_end])
    elif num_compute:
        all_starts, all_ends = compute_start, compute_end
    else:
        all_starts, all_ends = comm_start, comm_end
    start_ns = (
        int(np.min(all_starts)) if window_start is None else int(window_start)
    )
    end_ns = int(np.max(all_ends)) if window_end is None else int(window_end)
    if end_ns <= start_ns:
        return OverlapBreakdown(0, 0, 0, 0, 0)

    if num_compute:
        compute_start = np.clip(compute_start, start_ns, end_ns)
        compute_end = np.clip(compute_end, start_ns, end_ns)
    if num_comm:
        comm_start = np.clip(comm_start, start_ns, end_ns)
        comm_end = np.clip(comm_end, start_ns, end_ns)

    # Each boundary is an event that opens (+1) or closes (-1) an interval
    # of one class; the running sum is the number of active intervals.
    times = np.concatenate([compute_start, compute_end, comm_start, comm_end])
    compute_delta = np.concatenate(
        [
            np.ones(num_compute, dtype=np.int32),
            -np.ones(num_compute, dtype=np.int32),
            np.zeros(2 * num_comm, dtype=np.int32),
        ]
    )
    comm_delta = np.concatenate(
        [
            np.zeros(2 * num_compute, dtype=np.int32),
            np.ones(num_comm, dtype=np.int32),
            -np.ones(num_comm, dtype=np.int32),
        ]
    )

    order = np.argsort(times, kind="mergesort")
    segment_ns = np.diff(times[order])
    is_compute_active = np.cumsum(compute_delta[order])[:-1] > 0
    is_comm_active = np.cumsum(comm_delta[order])[:-1] > 0

    overlap_ns = int(np.sum(segment_ns[is_compute_active & is_comm_active]))
    compute_only_ns = int(
        np.sum(segment_ns[is_compute_active & ~is_comm_active])
    )
    comm_only_ns = int(np.sum(segment_ns[~is_compute_active & is_comm_active]))
    window_ns = end_ns - start_ns
    idle_ns = max(0, window_ns - (overlap_ns + compute_only_ns + comm_only_ns))
    return OverlapBreakdown(
        window_ns, compute_only_ns, comm_only_ns, overlap_ns, idle_ns
    )


@dataclasses.dataclass(slots=True)
class ThreadRanges:
    """NVTX ranges of one thread, sorted by start, linked to their parents.

    Attributes:
        starts: Start time of each range, ascending.
        ends: End time of each range.
        range_ids: Global id of each range.
        parent: Index (into these arrays) of the enclosing range, or -1.
    """

    starts: np.ndarray
    ends: np.ndarray
    range_ids: np.ndarray
    parent: np.ndarray


def _link_parents(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Returns each range's enclosing range, for ranges sorted by start.

    Args:
        starts: Range starts, ascending, longer range first on equal starts.
        ends: Range ends.

    Returns:
        The index of the latest earlier range that has not ended by a
        range's start, or -1 for a range with none.
    """
    return fast_analysis.nesting_parents(
        np.ascontiguousarray(starts, dtype=np.int64),
        np.ascontiguousarray(ends, dtype=np.int64),
    )


def build_thread_ranges(rows: list[tuple[int, int, int]]) -> ThreadRanges:
    """Sorts one thread's ranges and links each to its enclosing range.

    Ranges are sorted by start, longer first on equal starts, so a parent
    precedes its children. A range's parent is the latest earlier range
    that has not ended by the range's start.

    Args:
        rows: ``(start, end, global id)`` per range. Sorted in place.

    Returns:
        The thread's ranges.
    """
    if not rows:
        empty = np.empty(0, dtype=np.int64)
        return ThreadRanges(empty, empty, empty, empty)
    rows.sort(key=lambda row: (row[0], -row[1]))
    arr = np.asarray(rows, dtype=np.int64)
    starts = np.ascontiguousarray(arr[:, 0])
    ends = np.ascontiguousarray(arr[:, 1])
    gids = np.ascontiguousarray(arr[:, 2])
    return ThreadRanges(starts, ends, gids, _link_parents(starts, ends))


def build_thread_ranges_arrays(
    starts: np.ndarray, ends: np.ndarray, gids: np.ndarray
) -> ThreadRanges:
    """Does what ``build_thread_ranges`` does, for ranges held in arrays.

    Args:
        starts: Start of each range.
        ends: End of each range.
        gids: Global id of each range.

    Returns:
        The thread's ranges. Ranges with equal start and end keep the order
        they have in the input.
    """
    order = np.lexsort((-ends, starts))
    sorted_starts = starts[order].astype(np.int64, copy=False)
    sorted_ends = ends[order].astype(np.int64, copy=False)
    return ThreadRanges(
        sorted_starts,
        sorted_ends,
        gids[order].astype(np.int64, copy=False),
        _link_parents(sorted_starts, sorted_ends),
    )


def innermost_range(
    thread_ranges: ThreadRanges, query_ns: np.ndarray
) -> np.ndarray:
    """Returns the innermost range of a thread containing each query time.

    ``searchsorted`` finds the latest-starting range; if that one has
    already ended, walk up to the enclosing range. (A plain "latest start"
    lookup gets this wrong when a sibling range ended before the query time
    but the outer range is still open.)

    Args:
        thread_ranges: The thread's ranges.
        query_ns: Query times.

    Returns:
        The global id of the innermost containing range per query time, or
        -1 where no range contains it.
    """
    range_ids = np.full(len(query_ns), -1, dtype=np.int64)
    latest = np.searchsorted(thread_ranges.starts, query_ns, side="right") - 1
    has_latest = latest >= 0
    safe_latest = np.where(has_latest, latest, 0)
    is_inside = has_latest & (query_ns <= thread_ranges.ends[safe_latest])
    range_ids[is_inside] = thread_ranges.range_ids[latest[is_inside]]
    miss_mask = has_latest & ~is_inside
    if np.issubdtype(query_ns.dtype, np.floating):
        miss_mask &= ~np.isnan(query_ns)
    miss = np.flatnonzero(miss_mask)
    if len(miss):
        miss_query_i64 = np.ascontiguousarray(query_ns[miss], dtype=np.int64)
        fast_analysis.innermost_range_walk(
            thread_ranges.parent,
            thread_ranges.ends,
            thread_ranges.range_ids,
            miss_query_i64,
            latest,
            miss,
            range_ids,
        )
    return range_ids


def _parent_by_gid(threads: dict[int, ThreadRanges]) -> np.ndarray:
    """Returns the enclosing range of every global range id (-1 for none)."""
    size = max(
        (
            int(t.range_ids.max()) + 1
            for t in threads.values()
            if len(t.range_ids)
        ),
        default=0,
    )
    parent_array = np.full(size, -1, dtype=np.int64)
    for thread in threads.values():
        if not len(thread.range_ids):
            continue
        has_parent = thread.parent >= 0
        enclosing = thread.range_ids[np.where(has_parent, thread.parent, 0)]
        parent_array[thread.range_ids] = np.where(has_parent, enclosing, -1)
    return parent_array


def _coded_range_paths(
    parent_array: np.ndarray,
    range_ids: np.ndarray,
    names: CodedNames,
    separator: str,
) -> np.ndarray:
    """Builds the chains of range names without a Python call per range.

    Ranges are numbered by chain, level by level from the outermost: two
    ranges share a chain number when their parents do and their names are the
    same. Only the distinct chains become strings.
    """
    # Ranges that no thread lists have no parent: they are chains of one.
    size = max(len(parent_array), len(names.codes))
    parent_array = np.concatenate(
        (parent_array, np.full(size - len(parent_array), -1, dtype=np.int64))
    )
    # How many ranges enclose each range.
    depth = np.zeros(size, dtype=np.int64)
    ancestor = parent_array.copy()
    while True:
        enclosed = ancestor >= 0
        if not enclosed.any():
            break
        depth[enclosed] += 1
        ancestor[enclosed] = parent_array[ancestor[enclosed]]

    codes = np.asarray(names.codes[:size], dtype=np.int64)
    width = len(names.names) + 1
    chain = np.full(size, -1, dtype=np.int64)
    chain_parent: list[np.ndarray] = []
    chain_name: list[np.ndarray] = []
    chain_count = 0
    for level in range(int(depth.max()) + 1 if size else 0):
        members = np.flatnonzero(depth == level)
        if not len(members):
            continue
        parent = parent_array[members]
        parent_chain = np.where(parent >= 0, chain[np.maximum(parent, 0)], -1)
        key = (parent_chain + 1) * width + codes[members]
        distinct, inverse = np.unique(key, return_inverse=True)
        chain_parent.append(distinct // width - 1)
        chain_name.append(distinct % width)
        chain[members] = chain_count + inverse
        chain_count += len(distinct)

    paths: list[str] = []
    if chain_count:
        for parent_id, name_code in zip(
            np.concatenate(chain_parent).tolist(),
            np.concatenate(chain_name).tolist(),
            strict=True,
        ):
            name = names.names[name_code]
            paths.append(
                name
                if parent_id < 0
                else f"{paths[parent_id]}{separator}{name}"
            )
    paths.append("")  # the path of range id -1
    chain_of_request = np.where(
        range_ids >= 0, chain[np.maximum(range_ids, 0)] if size else -1, -1
    )
    lookup = np.array(paths, dtype=object)
    return lookup[
        np.where(chain_of_request < 0, len(paths) - 1, chain_of_request)
    ]


def range_paths(
    threads: dict[int, ThreadRanges],
    range_ids: np.ndarray,
    names: _NameLookup,
    separator: str = " > ",
) -> np.ndarray:
    """Returns the outermost-to-innermost chain of range names per range id.

    Args:
        threads: Ranges per thread id; they define the nesting.
        range_ids: Range ids to describe; -1 means no range.
        names: Range name per global range id. Names held as a
            ``CodedNames`` are chained without a Python call per range.
        separator: Separator between the names in a chain.

    Returns:
        An object array of strings, ``""`` where ``range_ids`` is -1.
    """
    parent_array = _parent_by_gid(threads)
    if isinstance(names, CodedNames):
        return _coded_range_paths(parent_array, range_ids, names, separator)
    size = len(parent_array)
    parent_by_gid = parent_array.tolist()
    path_by_gid: dict[int, str] = {-1: ""}

    def path_of(range_id: int) -> str:
        """Returns (and memoises) the name chain of one range id."""
        if range_id not in path_by_gid:
            parent_id = parent_by_gid[range_id] if range_id < size else -1
            path_by_gid[range_id] = (
                f"{path_of(parent_id)}{separator}{names[range_id]}"
                if parent_id >= 0
                else names[range_id]
            )
        return path_by_gid[range_id]

    distinct, inverse = np.unique(range_ids, return_inverse=True)
    distinct_paths = np.array(
        [path_of(int(range_id)) for range_id in distinct.tolist()],
        dtype=object,
    )
    return distinct_paths[inverse]


def assign_ranges(
    threads: dict[int, ThreadRanges],
    gpu_start_ns: np.ndarray,
    launch_ns: np.ndarray,
    launch_thread_id: np.ndarray,
    gpu_ns: np.ndarray,
) -> np.ndarray:
    """Returns the range each GPU activity belongs to.

    That is the innermost range on the *launching* thread at launch time.
    Launches are asynchronous, so the GPU start time says nothing about
    which CPU range issued the work. When the launch is unknown (no runtime
    row) or its thread has no enclosing range, fall back to the
    latest-starting containing range on any thread (queried at launch time
    if known, else at GPU start time).

    Args:
        threads: Ranges per thread id.
        gpu_start_ns: Start time per global range id.
        launch_ns: Launch time per activity; NaN when unknown.
        launch_thread_id: Launching thread id per activity.
        gpu_ns: GPU start time per activity.

    Returns:
        The global range id per activity, or -1 when no range contains it.
    """
    range_ids = np.full(len(gpu_ns), -1, dtype=np.int64)
    for thread_id, thread in threads.items():
        is_on_thread = launch_thread_id == thread_id
        if is_on_thread.any():
            range_ids[is_on_thread] = innermost_range(
                thread, launch_ns[is_on_thread]
            )
    is_unassigned = range_ids < 0
    if is_unassigned.any() and threads:
        query_t = np.where(
            np.isnan(launch_ns[is_unassigned]),
            gpu_ns[is_unassigned],
            launch_ns[is_unassigned],
        ).astype(np.int64)
        best_range = np.full(len(query_t), -1, dtype=np.int64)
        best_start = np.full(len(query_t), -1, dtype=np.int64)
        for thread in threads.values():
            candidate = innermost_range(thread, query_t)
            is_hit = candidate >= 0
            candidate_start = np.where(
                is_hit, gpu_start_ns[np.where(is_hit, candidate, 0)], -1
            )
            is_better = is_hit & (candidate_start > best_start)
            best_range[is_better] = candidate[is_better]
            best_start[is_better] = candidate_start[is_better]
        range_ids[np.flatnonzero(is_unassigned)] = best_range
    return range_ids
