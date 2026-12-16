"""Type stub for compiled Cython analysis kernels."""

from typing import Any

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

class VertexIndex:
    def __init__(self, rank: np.ndarray, node_id: np.ndarray) -> None: ...
    def lookup_block(
        self,
        begin: int,
        end: int,
        e_rank: np.ndarray,
        e_src: np.ndarray,
        e_dst: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]: ...

def link_point_to_point(
    is_send: np.ndarray,
    is_recv: np.ndarray,
    src_rank: np.ndarray,
    dst_rank: np.ndarray,
    tag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]: ...
def solve_dag(
    weights: np.ndarray,
    is_comm: np.ndarray,
    is_compute: np.ndarray,
    size_bytes: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
) -> dict[str, Any]: ...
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
