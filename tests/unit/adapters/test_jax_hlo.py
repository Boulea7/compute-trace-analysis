"""Tests of the HLO collective reader (``cta.adapters.jax._hlo``)."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib

import pytest

from cta.adapters.jax import _hlo
from tests._fixtures import jax as synth_jax
from tests._fixtures import pb

_F32, _S32, _U16, _BF16, _TOKEN = 11, 4, 7, 16, 17
_ONE_REPLICA = [[device] for device in range(8)]
_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))
_EVENS_ODDS = ((0, 2, 4, 6), (1, 3, 5, 7))


def _packed(*values: int) -> bytes:
    return b"".join(pb.encode_varint(value) for value in values)


def _group_list(field: int, groups: Sequence[Sequence[int]]) -> bytes:
    return b"".join(
        pb.field_bytes(field, pb.field_bytes(1, _packed(*group)))
        for group in groups
    )


def _device_list(groups: Sequence[Sequence[int]]) -> bytes:
    return pb.field_bytes(87, _group_list(1, groups), omit_empty=False)


def _iota(
    groups: int, size: int, dims: Sequence[int], permutation: Sequence[int]
) -> bytes:
    return (
        pb.field_varint(1, groups)
        + pb.field_varint(2, size)
        + pb.field_bytes(3, _packed(*dims))
        + pb.field_bytes(4, _packed(*permutation))
    )


def _mesh(
    sizes: Sequence[int],
    axes: Sequence[tuple[int, tuple[int, int] | None]],
    layout: bytes = b"",
) -> bytes:
    mesh = b"".join(
        pb.field_bytes(1, pb.field_str(1, f"axis{i}") + pb.field_varint(2, n))
        for i, n in enumerate(sizes)
    )
    refs = b""
    for index, part in axes:
        sub_axis = pb.field_bytes(2, _packed_sub_axis(*part)) if part else b""
        refs += pb.field_bytes(
            2, pb.field_varint(1, index) + sub_axis, omit_empty=False
        )
    return pb.field_bytes(93, pb.field_bytes(1, mesh + layout) + refs)


def _packed_sub_axis(before: int, size: int) -> bytes:
    return pb.field_varint(1, before) + pb.field_varint(2, size)


def _write(path: pathlib.Path, *modules: bytes) -> pathlib.Path:
    path.write_bytes(synth_jax.hlo_metadata_plane(*modules))
    return path


def _module(
    opcode: str,
    extra: bytes,
    *,
    shapes: Sequence[bytes] = (synth_jax.hlo_shape(_F32, 4, 8),),
    device_ids: Sequence[Sequence[int]] = (),
    channel: int = 1,
    global_ids: bool = True,
) -> bytes:
    operands = [
        synth_jax.hlo_instruction(f"param.{i}", "parameter", i, shape)
        for i, shape in enumerate(shapes, start=1)
    ]
    collective = synth_jax.hlo_instruction(
        "psum.9",
        opcode,
        9,
        shapes[0],
        operands=range(1, len(shapes) + 1),
        channel=channel,
        global_ids=global_ids,
        extra=extra,
    )
    return synth_jax.hlo_module(
        "jit_f", {1: [*operands, collective]}, device_ids or _ONE_REPLICA
    )


def _read_one(path: pathlib.Path, module: bytes) -> _hlo.Collective:
    found = _hlo.read_collectives(_write(path, module))
    assert list(found) == [("jit_f", "psum.9")]
    return found["jit_f", "psum.9"]


@pytest.mark.parametrize(
    ("extra", "groups"),
    [
        (_group_list(49, _PAIRS), _PAIRS),
        (_device_list(_EVENS_ODDS), _EVENS_ODDS),
        (_device_list([]), (tuple(range(8)),)),
        (
            pb.field_bytes(87, pb.field_bytes(2, _iota(2, 4, (4, 2), (1, 0)))),
            _EVENS_ODDS,
        ),
        (pb.field_bytes(92, _iota(4, 2, (8,), ())), _PAIRS),
        (_mesh((4, 2), [(1, None)]), _PAIRS),
        (_mesh((4, 2), [(0, None)]), _EVENS_ODDS),
        (_mesh((4, 2), [(1, None), (0, None)]), (tuple(range(8)),)),
        (_mesh((8,), [(0, (4, 2))]), _PAIRS),
        (_mesh((8,), [(0, (1, 2)), (0, (4, 2))]), ((0, 1, 4, 5), (2, 3, 6, 7))),
        (
            _mesh(
                (4, 2),
                [(1, None)],
                pb.field_bytes(2, _packed(7, 6, 5, 4, 3, 2, 1, 0)),
            ),
            tuple(reversed(_PAIRS)),
        ),
        (
            _mesh(
                (4, 2),
                [(0, None)],
                pb.field_bytes(
                    3,
                    pb.field_bytes(1, _packed(2, 4))
                    + pb.field_bytes(2, _packed(1, 0)),
                ),
            ),
            ((0, 1, 2, 3), (4, 5, 6, 7)),
        ),
        (b"", ()),
        (_device_list([[0, 8]]), ()),
    ],
)
def test_replica_groups_of_every_encoding(
    tmp_path: pathlib.Path,
    extra: bytes,
    groups: tuple[tuple[int, ...], ...],
) -> None:
    collective = _read_one(
        tmp_path / "h.xplane.pb", _module("all-reduce", extra)
    )
    assert collective == _hlo.Collective("allreduce", "float32", (128,), groups)


@pytest.mark.parametrize(
    ("opcode", "channel", "global_ids", "groups"),
    [
        ("all-reduce", 1, True, ((0, 10),)),
        ("all-reduce", 1, False, ((0, 1, 10, 11),)),
        ("all-reduce", 0, False, ((0, 1), (10, 11))),
        ("all-to-all", 1, False, ((0, 10), (1, 11))),
        ("all-to-all", 0, False, ((0, 1), (10, 11))),
    ],
)
def test_group_ids_name_replicas_partitions_or_both(
    tmp_path: pathlib.Path,
    opcode: str,
    channel: int,
    global_ids: bool,
    groups: tuple[tuple[int, ...], ...],
) -> None:
    module = _module(
        opcode,
        _device_list([[0, 1]]),
        device_ids=[[0, 1], [10, 11]],
        channel=channel,
        global_ids=global_ids,
    )
    assert _read_one(tmp_path / "h.xplane.pb", module).groups == groups


def test_groups_hold_the_devices_that_partitions_are_assigned_to(
    tmp_path: pathlib.Path,
) -> None:
    module = _module(
        "all-reduce",
        _device_list([[0, 1], [2, 3]]),
        device_ids=[[5], [2048], [0], [3]],
    )
    groups = _read_one(tmp_path / "h.xplane.pb", module).groups
    assert groups == ((5, 2048), (0, 3))


def test_an_impossible_device_id_leaves_the_groups_unknown(
    tmp_path: pathlib.Path,
) -> None:
    module = _module(
        "all-reduce", _device_list([[0, 1]]), device_ids=[[0], [(1 << 64) - 1]]
    )
    collective = _read_one(tmp_path / "h.xplane.pb", module)
    assert collective == _hlo.Collective("allreduce", "float32", (128,), ())


def test_a_permute_groups_the_devices_its_pairs_connect(
    tmp_path: pathlib.Path,
) -> None:
    pairs = [(0, 2), (2, 4), (4, 0), (1, 3)]
    extra = b"".join(
        pb.field_bytes(52, pb.field_varint(1, a) + pb.field_varint(2, b))
        for a, b in pairs
    )
    module = _module("collective-permute", extra, global_ids=False)
    collective = _read_one(tmp_path / "h.xplane.pb", module)
    assert collective.op == "collectivepermute"
    assert collective.groups == ((0, 2, 4), (1, 3))


@pytest.mark.parametrize(
    ("opcode", "shapes", "dtype", "sizes"),
    [
        ("all-reduce-start", [(_BF16, 1024)], "bfloat16", (2048,)),
        ("all-gather", [(_F32, 4, 8)], "float32", (256,)),
        ("all-gather-start", [(_U16, 4)], "uint16", (16,)),
        ("reduce-scatter", [(_F32, 4, 8)], "float32", (128,)),
        ("collective-broadcast", [(_S32,)], "int32", (4,)),
        ("all-reduce", [(_F32, 4), (_F32, 2)], "float32", (16, 8)),
        ("all-reduce", [(_F32, 4), (_S32, 2)], "", (16, 8)),
        ("all-reduce", [(_F32, 4), (_TOKEN,)], "", ()),
        ("all-reduce", [(_F32, 4, 1 << 63)], "", ()),
    ],
)
def test_message_sizes_follow_nccl_tests(
    tmp_path: pathlib.Path,
    opcode: str,
    shapes: list[tuple[int, ...]],
    dtype: str,
    sizes: tuple[int, ...],
) -> None:
    module = _module(
        opcode,
        _device_list(_PAIRS),
        shapes=[synth_jax.hlo_shape(*shape) for shape in shapes],
    )
    collective = _read_one(tmp_path / "h.xplane.pb", module)
    assert (collective.dtype, collective.sizes) == (dtype, sizes)


def test_an_async_start_stands_for_the_collective_it_wraps(
    tmp_path: pathlib.Path,
) -> None:
    shape = synth_jax.hlo_shape(_F32, 16)
    wrapped = [
        synth_jax.hlo_instruction("param.1", "parameter", 1, shape),
        synth_jax.hlo_instruction(
            "reduce_scatter.2",
            "reduce-scatter",
            2,
            shape,
            operands=[1],
            extra=_device_list(_PAIRS),
        ),
    ]
    start = synth_jax.hlo_instruction(
        "reduce-scatter-start", "async-start", 3, shape, calls=[7]
    )
    path = _write(
        tmp_path / "h.xplane.pb",
        synth_jax.hlo_module("jit_f", {1: [start], 7: wrapped}, _ONE_REPLICA),
    )
    found = _hlo.read_collectives(path)
    assert found["jit_f", "reduce-scatter-start"] == _hlo.Collective(
        "reducescatter", "float32", (64,), _PAIRS
    )


def test_programs_of_one_name_that_disagree_leave_the_collective_out(
    tmp_path: pathlib.Path,
) -> None:
    small = _module("all-reduce", _device_list(_PAIRS))
    large = _module(
        "all-reduce",
        _device_list(_PAIRS),
        shapes=[synth_jax.hlo_shape(_F32, 64)],
    )
    same = _write(tmp_path / "same.xplane.pb", small, small)
    assert len(_hlo.read_collectives(same)) == 1
    differ = _write(tmp_path / "differ.xplane.pb", small, large, small)
    assert _hlo.read_collectives(differ) == {}


def test_a_damaged_module_is_rejected(tmp_path: pathlib.Path) -> None:
    path = _write(tmp_path / "h.xplane.pb", b"\x1a\x7f\x00")
    with pytest.raises(ValueError, match="invalid protobuf"):
        _hlo.read_collectives(path)
