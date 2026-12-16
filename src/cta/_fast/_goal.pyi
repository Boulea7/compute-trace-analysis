"""Type stub for compiled Cython GOAL text scanner and parser."""

import numpy as np

def find_rank_splits(
    data: memoryview | bytes | bytearray,
    chunk_bytes: int,
) -> list[tuple[int, int]]: ...
def parse_piece(
    data: memoryview | bytes | bytearray,
    begin: int,
    end: int,
) -> dict[str, np.ndarray]: ...
