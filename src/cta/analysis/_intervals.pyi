"""Type stub for interval nesting and timeline overlap routines."""

import numpy as np

def innermost_range_walk(
    parent: np.ndarray,
    ends: np.ndarray,
    range_ids: np.ndarray,
    query_ns: np.ndarray,
    latest: np.ndarray,
    miss_indices: np.ndarray,
    out_range_ids: np.ndarray,
) -> None: ...
def nesting_parents(starts: np.ndarray, ends: np.ndarray) -> np.ndarray: ...
def timeline_overlap(
    compute_starts: np.ndarray,
    compute_ends: np.ndarray,
    comm_starts: np.ndarray,
    comm_ends: np.ndarray,
    has_w0: bool,
    w0: int,
    has_w1: bool,
    w1: int,
) -> tuple[int, int, int, int, int]: ...
