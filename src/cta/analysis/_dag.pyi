"""Type stub for execution-graph DAG edge indexing and solving."""

from typing import Any

import numpy as np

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
    matched_send: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
) -> dict[str, Any]: ...
