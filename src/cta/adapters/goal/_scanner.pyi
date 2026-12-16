"""Type stub for the GOAL text schedule scanner."""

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
