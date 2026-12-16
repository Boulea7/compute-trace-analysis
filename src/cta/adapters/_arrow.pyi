"""Type stubs for the Arrow C Data Interface string buffer exporter."""

from typing import Any

import numpy as np

class LargeStringArray:
    def __init__(
        self, offsets_i64: np.ndarray, data_u8: np.ndarray
    ) -> None: ...
    def __arrow_c_array__(
        self, requested_schema: Any = None
    ) -> tuple[Any, Any]: ...

def large_string_from_ends(
    ends: np.ndarray, byte_buf: np.ndarray
) -> LargeStringArray: ...
