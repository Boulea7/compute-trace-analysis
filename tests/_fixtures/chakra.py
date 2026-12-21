"""Pure-Python Chakra .et protobuf and host JSON test fixture writers."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import pathlib
from typing import Any

from tests._fixtures import pb

# Stable MLCommons Chakra NodeType enum wire values.
INVALID_NODE = 0
METADATA_NODE = 1
MEM_LOAD_NODE = 2
MEM_STORE_NODE = 3
COMP_NODE = 4
COMM_SEND_NODE = 5
COMM_RECV_NODE = 6
COMM_COLL_NODE = 7
STORAGE_NODE = 8
DATA_OP_NODE = 9

# AttributeProto oneof value field encoders: kwarg name -> encoder function.
_ATTR_ENCODERS: dict[str, Any] = {
    "double_val": lambda v: pb.field_fixed64(
        3, "<d", float(v), omit_zero=False
    ),
    "float_val": lambda v: pb.field_fixed32(5, "<f", float(v), omit_zero=False),
    "int32_val": lambda v: pb.field_varint(7, int(v), omit_zero=False),
    "int64_val": lambda v: pb.field_varint(9, int(v), omit_zero=False),
    "uint32_val": lambda v: pb.field_varint(11, int(v), omit_zero=False),
    "uint64_val": lambda v: pb.field_varint(13, int(v), omit_zero=False),
    "sint32_val": lambda v: pb.field_varint(
        15, pb.encode_zigzag32(int(v)), omit_zero=False
    ),
    "sint64_val": lambda v: pb.field_varint(
        17, pb.encode_zigzag64(int(v)), omit_zero=False
    ),
    "fixed32_val": lambda v: pb.field_fixed32(
        19, "<I", int(v), omit_zero=False
    ),
    "fixed64_val": lambda v: pb.field_fixed64(
        21, "<Q", int(v), omit_zero=False
    ),
    "sfixed32_val": lambda v: pb.field_fixed32(
        23, "<i", int(v), omit_zero=False
    ),
    "sfixed64_val": lambda v: pb.field_fixed64(
        25, "<q", int(v), omit_zero=False
    ),
    "bool_val": lambda v: pb.field_varint(27, 1 if v else 0, omit_zero=False),
    "string_val": lambda v: pb.field_str(29, str(v), omit_empty=False),
    "bytes_val": lambda v: pb.field_bytes(31, bytes(v), omit_empty=False),
}


@dataclasses.dataclass(slots=True)
class AttrSpec:
    """Wire-encodable Chakra ``AttributeProto`` specification."""

    name: str
    value_field: str | None = None
    value: Any = None
    doc_string: str = ""

    def encode(self) -> bytes:
        """Serializes this attribute to protobuf wire bytes."""
        parts = [
            pb.field_str(1, self.name),
            pb.field_str(2, self.doc_string),
        ]
        if self.value_field is not None:
            parts.append(_ATTR_ENCODERS[self.value_field](self.value))
        return b"".join(parts)


@dataclasses.dataclass(slots=True)
class StorageSpec:
    """Wire-encodable Chakra ``StorageInfo`` specification."""

    fs_size_bytes: int | None = None
    page_nr_pages: int | None = None
    block_nr_sectors: int | None = None

    def encode(self) -> bytes:
        """Serializes this ``StorageInfo`` to protobuf wire bytes."""
        if self.fs_size_bytes is not None:
            fs_msg = pb.field_varint(5, self.fs_size_bytes)
            return pb.field_bytes(10, fs_msg, omit_empty=False)
        if self.page_nr_pages is not None:
            page_msg = pb.field_varint(4, self.page_nr_pages)
            return pb.field_bytes(11, page_msg, omit_empty=False)
        if self.block_nr_sectors is not None:
            block_msg = pb.field_varint(5, self.block_nr_sectors)
            return pb.field_bytes(12, block_msg, omit_empty=False)
        return b""


@dataclasses.dataclass(slots=True)
class NodeSpec:
    """Wire-encodable Chakra ``Node`` specification."""

    id: int = 0
    name: str = ""
    type: int = 0
    ctrl_deps: Sequence[int] = ()
    data_deps: Sequence[int] = ()
    start_time_micros: int = 0
    duration_micros: int = 0
    attr: Sequence[AttrSpec] = ()
    storage: StorageSpec | None = None

    def encode(self) -> bytes:
        """Serializes this ``Node`` to protobuf wire bytes."""
        parts = [
            pb.field_varint(1, self.id),
            pb.field_str(2, self.name),
            pb.field_varint(3, self.type),
        ]
        if self.ctrl_deps:
            packed = b"".join(pb.encode_varint(d) for d in self.ctrl_deps)
            parts.append(pb.field_bytes(4, packed))
        if self.data_deps:
            packed = b"".join(pb.encode_varint(d) for d in self.data_deps)
            parts.append(pb.field_bytes(5, packed))
        parts.append(pb.field_varint(6, self.start_time_micros))
        parts.append(pb.field_varint(7, self.duration_micros))
        for item in self.attr:
            parts.append(pb.field_bytes(10, item.encode(), omit_empty=False))
        if self.storage is not None:
            encoded = self.storage.encode()
            if encoded:
                parts.append(pb.field_bytes(11, encoded, omit_empty=False))
        return b"".join(parts)


def make_attr(name: str, *, doc_string: str = "", **value: Any) -> AttrSpec:
    """Builds an ``AttrSpec`` from a keyword field (e.g. ``int64_val=1``)."""
    if not value:
        return AttrSpec(name=name, doc_string=doc_string)
    if len(value) != 1:
        raise ValueError(f"Expected one value field, got {list(value)}")
    key, val = next(iter(value.items()))
    if key not in _ATTR_ENCODERS:
        raise ValueError(f"Unsupported attribute field {key!r}")
    return AttrSpec(
        name=name, value_field=key, value=val, doc_string=doc_string
    )


def encode_global_metadata(version: str = "0.0.4") -> bytes:
    """Encodes a ``GlobalMetadata`` message."""
    return pb.field_str(1, version)


def write_et(
    path: pathlib.Path,
    nodes: Sequence[NodeSpec],
    version: str = "0.0.4",
) -> pathlib.Path:
    """Writes length-delimited GlobalMetadata + Node messages to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += pb.delimited(encode_global_metadata(version))
    for node in nodes:
        buf += pb.delimited(node.encode())
    path.write_bytes(bytes(buf))
    return path


def write_run(
    out_dir: pathlib.Path,
    *,
    world_size: int = 4,
    compute_us: int = 1000,
    allreduce_bytes: int = 400_000,
    steps: int = 2,
    straggler_rank: int | None = None,
    straggler_factor: float = 1.0,
) -> list[pathlib.Path]:
    """Writes ``world_size`` valid Chakra ``.et`` protobuf shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[pathlib.Path] = []
    for rank in range(world_size):
        compute_dur = (
            int(compute_us * straggler_factor)
            if rank == straggler_rank
            else compute_us
        )
        nodes: list[NodeSpec] = []
        node_id = 0
        previous: int | None = None
        for step in range(steps):
            comp_id = node_id
            node_id += 1
            nodes.append(
                NodeSpec(
                    id=comp_id,
                    name=f"aten::mm_step{step}",
                    type=COMP_NODE,
                    duration_micros=compute_dur,
                    data_deps=(previous,) if previous is not None else (),
                    attr=(
                        make_attr("num_ops", int64_val=2 * 1024 * 1024),
                        make_attr("tensor_size", int64_val=allreduce_bytes),
                    ),
                )
            )
            ar_id = node_id
            node_id += 1
            nodes.append(
                NodeSpec(
                    id=ar_id,
                    name=f"nccl:all_reduce_step{step}",
                    type=COMM_COLL_NODE,
                    duration_micros=max(10, allreduce_bytes // 1000),
                    data_deps=(comp_id,),
                    attr=(
                        make_attr("comm_type", int64_val=0),
                        make_attr("comm_size", int64_val=allreduce_bytes),
                    ),
                )
            )
            previous = ar_id
        shard = out_dir / f"trace.rank{rank}.et"
        write_et(shard, nodes)
        paths.append(shard)
    return paths


def write_memory_bound_et(path: pathlib.Path) -> pathlib.Path:
    """Writes one rank: 100 us compute, a 600 us load, a 300 us all-reduce."""
    return write_et(
        path,
        [
            NodeSpec(id=0, name="mm", type=COMP_NODE, duration_micros=100),
            NodeSpec(
                id=1,
                name="load",
                type=MEM_LOAD_NODE,
                duration_micros=600,
                data_deps=(0,),
            ),
            NodeSpec(
                id=2,
                name="all_reduce",
                type=COMM_COLL_NODE,
                duration_micros=300,
                data_deps=(1,),
                attr=(make_attr("comm_size", int64_val=1000),),
            ),
        ],
    )


def write_host_trace(
    path: pathlib.Path,
    *,
    steps: int = 2,
    compute_us: float = 500.0,
    comm_bytes: int = 200_000,
) -> pathlib.Path:
    """Writes a synthetic Chakra host execution trace JSON file."""
    nodes: list[dict[str, Any]] = []
    node_id = 1
    previous: int | None = None
    for step in range(steps):
        deps = [previous] if previous is not None else []
        comp_id = node_id
        node_id += 1
        nodes.append(
            {
                "id": comp_id,
                "name": f"aten::linear_{step}",
                "ctrl_deps": deps,
                "dur_us": compute_us,
            }
        )
        ar_id = node_id
        node_id += 1
        nodes.append(
            {
                "id": ar_id,
                "name": f"c10d::all_reduce_{step}",
                "ctrl_deps": [comp_id],
                "dur_us": comm_bytes / 1000.0,
                "comm_bytes": comm_bytes,
            }
        )
        previous = ar_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema": "1.0.2-chakra.0.0.4", "nodes": nodes}),
        encoding="utf-8",
    )
    return path


def _observer_node(
    node_id: int, name: str, parent: int, rf_id: int
) -> dict[str, Any]:
    return {
        "id": node_id,
        "name": name,
        "ctrl_deps": parent,
        "attrs": [
            {"name": "rf_id", "type": "uint64", "value": rf_id},
            {"name": "tid", "type": "uint64", "value": 1},
        ],
    }


def write_observer_trace(
    path: pathlib.Path, *, op_times: bool = True, scale: float = 1.0
) -> pathlib.Path:
    """Writes a host trace as PyTorch's ExecutionTraceObserver records it.

    ``aten::linear`` (100 us) holds ``aten::t`` (30 us) and ``aten::addmm``
    (20 us); ``aten::relu`` (50 us) follows; ``autograd_scope`` has no
    Kineto time and holds ``aten::mm`` (40 us). With ``op_times`` the
    durations, times ``scale``, are in ``cta_op_times`` as the chakra
    profiler adds them.
    """
    nodes = [
        _observer_node(1, "[pytorch|profiler|execution_trace|process]", 0, 0),
        _observer_node(2, "[pytorch|profiler|execution_trace|thread]", 1, 0),
        _observer_node(3, "aten::linear", 2, 10),
        _observer_node(4, "aten::t", 3, 11),
        _observer_node(5, "aten::addmm", 3, 12),
        _observer_node(6, "aten::relu", 2, 13),
        _observer_node(7, "autograd_scope", 2, 14),
        _observer_node(8, "aten::mm", 7, 15),
    ]
    payload: dict[str, Any] = {"schema": "1.1.1-chakra.0.0.4", "nodes": nodes}
    if op_times:
        payload["cta_op_times"] = [
            [rf_id, dur_us * scale]
            for rf_id, dur_us in (
                (10, 100),
                (11, 30),
                (12, 20),
                (13, 50),
                (15, 40),
            )
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
