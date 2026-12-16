"""Type stub for compiled Cython Chakra protobuf decoder."""

from typing import Any

def parse_file(
    data: memoryview | bytes | bytearray,
    rank: int,
    path: str,
) -> dict[str, Any]: ...
