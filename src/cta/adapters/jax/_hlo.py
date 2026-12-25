"""Collectives of the HLO modules that an XPlane capture embeds.

The profiler stores the ``HloProto`` of every program it saw in the
``/host:metadata`` plane. It holds what the trace events leave out: the opcode,
operand shapes and replica groups of each collective.
Field numbers are those of ``xla/service/hlo.proto``, ``xla/xla_data.proto``
and ``tsl/profiler/protobuf/xplane.proto``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import math
import pathlib

import numpy as np

from cta.adapters import _stream
from cta.adapters.jax import _proto

_METADATA_PLANE = b"/host:metadata"

# HLO opcode -> logical operation of the network_ops table.
_OPS = {
    "all-reduce": "allreduce",
    "all-gather": "allgather",
    "reduce-scatter": "reducescatter",
    "all-to-all": "alltoall",
    "collective-permute": "collectivepermute",
    "collective-broadcast": "broadcast",
    "collective-reduce": "reduce",
}

# Operations with a use_global_device_ids field.
_GLOBAL_ID_OPS = ("allreduce", "allgather", "reducescatter", "reduce")

# xla.PrimitiveType -> (name, bits).
_TYPES = {
    1: ("bool", 8),
    2: ("int8", 8),
    3: ("int16", 16),
    4: ("int32", 32),
    5: ("int64", 64),
    6: ("uint8", 8),
    7: ("uint16", 16),
    8: ("uint32", 32),
    9: ("uint64", 64),
    10: ("float16", 16),
    11: ("float32", 32),
    12: ("float64", 64),
    15: ("complex64", 64),
    16: ("bfloat16", 16),
    18: ("complex128", 128),
    19: ("float8_e5m2", 8),
    20: ("float8_e4m3fn", 8),
    21: ("int4", 4),
    22: ("uint4", 4),
}


@dataclasses.dataclass(frozen=True, slots=True)
class Collective:
    """One collective instruction of an HLO module.

    Attributes:
        op: Logical operation, as in the ``network_ops`` table.
        dtype: Element type of the operands; "" if they differ or it is
            unknown.
        sizes: Message size in bytes of each operand, counted as nccl-tests
            does; empty if unknown.
        groups: Global device ids of each replica group, sorted; empty if
            unknown. A permute's groups are the devices its pairs connect.
    """

    op: str
    dtype: str
    sizes: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]


class _Message:
    """Fields of a decoded protobuf message by number."""

    __slots__ = ("_fields",)

    def __init__(self, payload: bytes) -> None:
        self._fields: dict[int, list[int | bytes]] = {}
        for number, value in _proto.message_fields(payload):
            self._fields.setdefault(number, []).append(value)

    def __contains__(self, number: int) -> bool:
        return number in self._fields

    def messages(self, number: int) -> list[bytes]:
        return [v for v in self._fields.get(number, ()) if isinstance(v, bytes)]

    def message(self, number: int) -> bytes:
        found = self.messages(number)
        return found[-1] if found else b""

    def text(self, number: int) -> str:
        return self.message(number).decode("utf-8", "surrogateescape")

    def ints(self, number: int) -> list[int]:
        """Values of a repeated integer field, packed or not."""
        out: list[int] = []
        for value in self._fields.get(number, ()):
            if isinstance(value, int):
                out.append(value)
            else:
                out += _unpack_varints(value)
        return out

    def int(self, number: int) -> int:
        found = self.ints(number)
        return found[-1] if found else 0


def _unpack_varints(payload: bytes) -> list[int]:
    out: list[int] = []
    value = shift = 0
    for byte in payload:
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            out.append(value)
            value = shift = 0
    if shift:
        raise ValueError("invalid protobuf message")
    return out


def read_collectives(path: pathlib.Path) -> dict[tuple[str, str], Collective]:
    """Reads the collectives of all programs in an ``.xplane.pb[.gz]`` file.

    Args:
        path: The XPlane file.

    Returns:
        The collectives by (module name, instruction name). A jitted function
        that was compiled more than once has several modules of one name; an
        instruction on which they disagree is left out, since trace events do
        not say which program they ran.

    Raises:
        ValueError: If the file is not a valid protobuf.
    """
    splitter = _proto.ProtoFrameSplitter(1)
    found: dict[tuple[str, str], Collective] = {}
    conflicts: set[tuple[str, str]] = set()
    for block in _stream.iter_blocks(str(path), 1 << 20):
        for plane in splitter.feed(block):
            for module in _hlo_modules(plane):
                name = module.text(1)
                for instruction, collective in _module_collectives(module):
                    key = (name, instruction)
                    if found.setdefault(key, collective) != collective:
                        conflicts.add(key)
    splitter.finish()
    return {key: c for key, c in found.items() if key not in conflicts}


def _hlo_modules(plane_payload: bytes) -> Iterator[_Message]:
    """Yields the ``HloModuleProto`` messages of a metadata plane."""
    # Skips the event planes, which can be large, without decoding them.
    if _METADATA_PLANE not in plane_payload[:256]:
        return
    plane = _Message(plane_payload)
    if plane.message(2) != _METADATA_PLANE:
        return
    for entry in plane.messages(4):
        for stat in _Message(_Message(entry).message(2)).messages(5):
            hlo_proto = _Message(stat).message(6)
            if hlo_proto:
                module = _Message(hlo_proto).message(1)
                if module:
                    yield _Message(module)


def _module_collectives(
    module: _Message,
) -> Iterator[tuple[str, Collective]]:
    """Yields the name and description of each collective in a module."""
    devices = _device_assignment(module.message(15))
    by_computation: dict[int, list[Collective]] = {}
    async_starts: list[_Message] = []
    for payload in module.messages(3):
        computation = _Message(payload)
        instructions = [_Message(p) for p in computation.messages(2)]
        by_id = {instr.int(35): instr for instr in instructions}
        for instr in instructions:
            opcode = instr.text(2)
            if opcode == "async-start":
                async_starts.append(instr)
                continue
            op = _OPS.get(opcode.removesuffix("-start"))
            if op is None:
                continue
            operands = [by_id.get(i) for i in instr.ints(36)]
            collective = _collective(op, instr, operands, devices)
            by_computation.setdefault(computation.int(5), []).append(collective)
            yield instr.text(1), collective
    for instr in async_starts:
        wrapped = [c for i in instr.ints(38) for c in by_computation.get(i, ())]
        if len(wrapped) == 1:
            yield instr.text(1), wrapped[0]


def _collective(
    op: str,
    instr: _Message,
    operands: Sequence[_Message | None],
    devices: np.ndarray | None,
) -> Collective:
    """Describes one collective instruction."""
    groups = _replica_groups(op, instr, devices)
    shapes = [_array_type(o.message(3)) if o else None for o in operands]
    known = [shape for shape in shapes if shape is not None]
    if len(known) < len(shapes):
        return Collective(op, "", (), groups)
    scale = 1
    if op == "allgather":
        # Every group gathers the same shape, so all have the same size.
        scale = len(groups[0]) if groups else 0
    sizes = tuple(size * scale for _, size in known) if scale else ()
    dtypes = {dtype for dtype, _ in known}
    return Collective(
        op, dtypes.pop() if len(dtypes) == 1 else "", sizes, groups
    )


def _array_type(payload: bytes) -> tuple[str, int] | None:
    """Returns (element type, bytes) of a ``ShapeProto``, None if no array."""
    shape = _Message(payload)
    element = _TYPES.get(shape.int(2))
    if element is None:
        return None
    dtype, bits = element
    dims = shape.ints(3)
    if any(dim >> 63 for dim in dims):  # Negative: the size is dynamic.
        return None
    return dtype, (math.prod(dims) * bits + 7) // 8


def _device_assignment(payload: bytes) -> np.ndarray | None:
    """Returns the global device id of each (replica, partition)."""
    assignment = _Message(payload)
    shape = (assignment.int(2), assignment.int(1))
    ids = [_Message(p).ints(1) for p in assignment.messages(3)]
    if (
        not ids
        or shape != (len(ids), len(ids[0]))
        or len(set(map(len, ids))) > 1
        or any(device >> 31 for replicas in ids for device in replicas)
    ):
        return None
    return np.array(ids, dtype=np.int64).T


def _replica_groups(
    op: str, instr: _Message, devices: np.ndarray | None
) -> tuple[tuple[int, ...], ...]:
    """Returns the global device ids of each group, () if unknown.

    The ids in the proto are replicas, partitions or flattened (replica,
    partition) indices, depending on the opcode and two of its fields; see
    ``GetCollectiveOpGroupMode`` in XLA.
    """
    if devices is None:
        return ()
    # Rows are the units the proto numbers; a cross-replica group runs once
    # per partition and a cross-partition one once per replica.
    if instr.int(26) <= 0:
        tables = [column.reshape(-1, 1) for column in devices.T]
    elif op not in _GLOBAL_ID_OPS:
        tables = [row.reshape(-1, 1) for row in devices]
    elif instr.int(71):
        tables = [devices.reshape(-1, 1)]
    else:
        tables = [devices]
    unit_count = len(tables[0])
    groups = _unit_groups(op, instr, unit_count)
    if any(not 0 <= unit < unit_count for group in groups for unit in group):
        return ()
    return tuple(
        tuple(sorted(table[group].ravel().tolist()))
        for table in tables
        for group in groups
    )


def _unit_groups(op: str, instr: _Message, unit_count: int) -> list[list[int]]:
    """Decodes the replica groups as the proto numbers them, [] if unknown."""
    if op == "collectivepermute":
        pairs = [_Message(p) for p in instr.messages(52)]
        return _connected([(pair.int(1), pair.int(2)) for pair in pairs])
    if 93 in instr:
        return _mesh_groups(_Message(instr.message(93)))
    if 92 in instr:
        return _iota_groups(_Message(instr.message(92)))
    if 87 in instr:
        device_list = _Message(instr.message(87))
        if 2 in device_list:
            return _iota_groups(_Message(device_list.message(2)))
        groups = device_list.messages(1)
        if not groups:
            return [list(range(unit_count))]
    else:
        groups = instr.messages(49)
    return [_Message(group).ints(1) for group in groups]


def _connected(pairs: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Returns the sets of units that (source, target) pairs connect."""
    group_of: dict[int, set[int]] = {}
    for pair in pairs:
        merged = set(pair).union(*(group_of.get(unit, ()) for unit in pair))
        for unit in merged:
            group_of[unit] = merged
    return sorted({min(g): sorted(g) for g in group_of.values()}.values())


def _iota(dims: Sequence[int], permutation: Sequence[int]) -> np.ndarray:
    """Returns 0..n-1 reshaped to ``dims`` and transposed."""
    ids = np.arange(math.prod(dims)).reshape(dims)
    return ids.transpose(permutation) if permutation else ids


def _iota_groups(proto: _Message) -> list[list[int]]:
    ids = _iota(proto.ints(3), proto.ints(4))
    groups: list[list[int]] = ids.reshape(proto.int(1), proto.int(2)).tolist()
    return groups


def _mesh_groups(proto: _Message) -> list[list[int]]:
    """Expands groups given as axes, or parts of axes, of a device mesh."""
    mesh = _Message(proto.message(1))
    axis_sizes = [_Message(axis).int(2) for axis in mesh.messages(1)]
    parts: dict[int, list[tuple[int, int]]] = {}
    for payload in proto.messages(2):
        axis = _Message(payload)
        index = axis.int(1)
        if 2 in axis:
            sub_axis = _Message(axis.message(2))
            part = (sub_axis.int(1), sub_axis.int(2))
        else:
            part = (1, axis_sizes[index])
        parts.setdefault(index, []).append(part)

    # Splits each axis into its grouped parts and what lies between them.
    dims: list[int] = []
    grouped: list[int] = []
    for index, axis_size in enumerate(axis_sizes):
        done = 1
        for before, size in sorted(parts.get(index, ())):
            if before != done:
                dims.append(before // done)
            grouped.append(len(dims))
            dims.append(size)
            done = before * size
        if done != axis_size:
            dims.append(axis_size // done)

    if 2 in mesh:
        ids = np.array(mesh.ints(2), dtype=np.int64)
    elif 3 in mesh:
        transform = _Message(mesh.message(3))
        ids = _iota(transform.ints(1), transform.ints(2))
    else:
        ids = np.arange(math.prod(axis_sizes))
    group_size = math.prod(dims[axis] for axis in grouped)
    ids = np.moveaxis(ids.reshape(dims), grouped, range(-len(grouped), 0))
    groups: list[list[int]] = ids.reshape(-1, group_size).tolist()
    return groups
