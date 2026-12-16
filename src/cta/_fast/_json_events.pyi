"""Type stubs for the Cython nogil Chrome JSON event parser."""

from typing import Any

import numpy as np

def parse_kineto_chunk(chunk_bytes: bytes) -> dict[str, Any]: ...
def resolve_kineto_launches(
    l_corr_arr: np.ndarray,
    l_start_arr: np.ndarray,
    l_thread_arr: np.ndarray,
    gpu_corr_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]: ...
def resolve_launches_first(
    l_corr_arr: np.ndarray,
    l_start_arr: np.ndarray,
    op_corr_arr: np.ndarray,
) -> np.ndarray: ...
def parse_jax_json_chunk(chunk_bytes: bytes) -> dict[str, Any]: ...
