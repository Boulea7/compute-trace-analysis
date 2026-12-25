"""Collectives of the HLO modules that an XPlane capture embeds.

The profiler stores the ``HloProto`` of every program it saw in the
``/host:metadata`` plane. It holds what the trace events leave out: the opcode,
operand shapes and replica groups of each collective.

Replica groups name devices by their global id, but GPU traces number the
devices of each process from 0. XLA's ``AcquireClique`` events tell which is
which: they have the local number and rank of a device that joins a clique, and
the global ids of its members.

Field numbers are those of ``xla/service/hlo.proto``, ``xla/xla_data.proto``
and ``tsl/profiler/protobuf/xplane.proto``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
import dataclasses
import math
import pathlib
import re

import numpy as np

from cta.adapters import _stream
from cta.adapters.jax import _proto

_METADATA_PLANE = b"/host:metadata"
_CLIQUE_EVENT = b"AcquireClique"
# XLA shortens a long list to its first and last ids: ``[0,1,2...126,127]``.
_CLIQUE_KEY_RE = re.compile(r"devices=(\d+):\[([\d,]+)(?:\.\.\.([\d,]+))?\]")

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


@dataclasses.dataclass(frozen=True, slots=True)
class Programs:
    """What an XPlane file says about the collectives of its programs.

    Attributes:
        collectives: Collectives by (module name, instruction name).
        device_ids: Global device id by local device number, where XLA
            logged it; None if the trace numbers devices globally.
    """

    collectives: dict[tuple[str, str], Collective]
    device_ids: dict[int, int] | None

    def groups(
        self, collective: Collective, devices: Collection[int]
    ) -> dict[int, tuple[int, ...]]:
        """Finds the replica group of each device that ran a collective.

        Args:
            collective: One of ``collectives``.
            devices: The device numbers that the trace has it on.

        Returns:
            The group by device number, without the devices whose global id
            is unknown.
        """
        group_of = {i: group for group in collective.groups for i in group}
        ids = self.device_ids
        if ids is None or (not ids and set(devices) == set(group_of)):
            ids = {device: device for device in devices}
        elif len(collective.groups) == 1:
            return dict.fromkeys(devices, collective.groups[0])
        return {
            device: group_of[ids[device]]
            for device in devices
            if ids.get(device) in group_of
        }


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


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def read_programs(path: pathlib.Path) -> Programs:
    """Reads the collectives of all programs in an ``.xplane.pb[.gz]`` file.

    A jitted function that was compiled more than once, such as for a smaller
    last batch, has several modules of one name. Trace events do not say which
    one they ran, so what differs between them is left unknown.

    Args:
        path: The XPlane file.

    Returns:
        The collectives, and the global ids of the local devices.

    Raises:
        RuntimeError: If the file cannot be read.
        ValueError: If the file is not a valid protobuf.
    """
    splitter = _proto.ProtoFrameSplitter(1)
    found: dict[tuple[str, str], Collective | None] = {}
    logged: dict[int, set[int]] = {}
    has_device_plane = False
    for block in _stream.iter_blocks(str(path), 1 << 20):
        for plane in splitter.feed(block):
            has_device_plane |= b"/device:" in plane[:32]
            for local_id, global_id in _clique_device_ids(plane):
                logged.setdefault(local_id, set()).add(global_id)
            for module in _hlo_modules(plane):
                name = module.text(1)
                for instruction, collective in _module_collectives(module):
                    key = (name, instruction)
                    found[key] = _common(found.get(key, collective), collective)
    splitter.finish()
    return Programs(
        {key: c for key, c in found.items() if c is not None},
        {i: ids.pop() for i, ids in logged.items() if len(ids) == 1}
        if has_device_plane
        else None,
    )


def _common(first: Collective | None, second: Collective) -> Collective | None:
    """Returns what two collectives share, None if not even the operation."""
    if first is None or first.op != second.op:
        return None
    return Collective(
        first.op,
        first.dtype if first.dtype == second.dtype else "",
        first.sizes if first.sizes == second.sizes else (),
        first.groups if first.groups == second.groups else (),
    )


def _clique_device_ids(plane_payload: bytes) -> Iterator[tuple[int, int]]:
    """Yields the (local number, global id) of devices that join a clique."""
    if _CLIQUE_EVENT not in plane_payload:
        return
    plane = _Message(plane_payload)
    stat_names = _names_by_id(plane.messages(5))
    event_ids = [
        i
        for i, name in _names_by_id(plane.messages(4)).items()
        if name.encode() == _CLIQUE_EVENT
    ]
    # An event starts with its metadata id, so the others are not decoded.
    prefixes = tuple(b"\x08" + _varint(i) for i in event_ids)
    for line in plane.messages(3):
        for event in _Message(line).messages(4):
            if not event.startswith(prefixes):
                continue
            stats: dict[str, str] = {}
            for payload in _Message(event).messages(4):
                stat = _Message(payload)
                # Strings are stored in place or as the name of a stat.
                stats[stat_names.get(stat.int(1), "")] = (
                    stat.text(5)
                    or stat_names.get(stat.int(7), "")
                    or str(stat.int(4) or stat.int(3))
                )
            global_id = _clique_member(
                stats.get("clique_key", ""), int(stats.get("rank", -1))
            )
            if global_id is not None and "device" in stats:
                yield int(stats["device"]), global_id


def _clique_member(clique_key: str, rank: int) -> int | None:
    """Returns the global device id of a clique's rank, None if left out."""
    match = _CLIQUE_KEY_RE.search(clique_key)
    if match is None or rank < 0:
        return None
    size = int(match[1])
    first = [int(i) for i in match[2].split(",")]
    last = [int(i) for i in match[3].split(",")] if match[3] else []
    if rank < len(first):
        return first[rank]
    if size - len(last) <= rank < size:
        return last[rank - size]
    return None


def _names_by_id(entries: Sequence[bytes]) -> dict[int, str]:
    """Reads the names of an event or stat metadata map."""
    names: dict[int, str] = {}
    for payload in entries:
        entry = _Message(payload)
        names[entry.int(1)] = _Message(entry.message(2)).text(2)
    return names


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
    try:
        groups = _unit_groups(op, instr, unit_count)
    except (ValueError, LookupError, ArithmeticError):
        return ()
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
        return _mesh_groups(_Message(instr.message(93)), unit_count)
    if 92 in instr:
        return _iota_groups(_Message(instr.message(92)), unit_count)
    if 87 in instr:
        device_list = _Message(instr.message(87))
        if 2 in device_list:
            return _iota_groups(_Message(device_list.message(2)), unit_count)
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


def _iota(
    dims: Sequence[int], permutation: Sequence[int], count: int
) -> np.ndarray:
    """Returns 0..count-1 reshaped to ``dims`` and transposed."""
    ids = np.arange(count).reshape(dims)
    return ids.transpose(permutation) if permutation else ids


def _iota_groups(proto: _Message, unit_count: int) -> list[list[int]]:
    ids = _iota(proto.ints(3), proto.ints(4), unit_count)
    groups: list[list[int]] = ids.reshape(proto.int(1), proto.int(2)).tolist()
    return groups


def _mesh_groups(proto: _Message, unit_count: int) -> list[list[int]]:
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
        ids = _iota(transform.ints(1), transform.ints(2), unit_count)
    else:
        ids = np.arange(unit_count)
    group_size = math.prod(dims[axis] for axis in grouped)
    ids = np.moveaxis(ids.reshape(dims), grouped, range(-len(grouped), 0))
    groups: list[list[int]] = ids.reshape(-1, group_size).tolist()
    return groups
