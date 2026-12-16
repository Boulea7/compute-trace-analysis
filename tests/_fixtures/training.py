"""Pure-Python 3D-parallel training graph fixture writers (GOAL & Chakra)."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

from tests._fixtures import chakra
from tests._fixtures import goal

_K_TP_F = 0
_K_TP_B = 1
_K_MOE_F1 = 2
_K_MOE_F2 = 3
_K_MOE_B1 = 4
_K_MOE_B2 = 5
_K_PP_F = 6
_K_PP_B = 7
_K_DP = 8
_TAG_LIMIT = 1 << 31


@dataclasses.dataclass(slots=True)
class TrainingSpec:
    """Shape and costs of a synthetic 3D-parallel training graph."""

    dp: int = 2
    pp: int = 2
    tp: int = 2
    microbatches: int = 4
    layers_per_stage: int = 4
    steps: int = 2
    moe_every: int = 0
    ep_size: int = 1
    dp_buckets: int = 2
    layer_fwd_ns: int = 1_000_000
    layer_bwd_ns: int = 2_000_000
    optimizer_ns: int = 500_000
    expert_ns: int = 800_000
    tp_bytes: int = 8 << 20
    pp_bytes: int = 16 << 20
    dp_bytes: int = 64 << 20
    moe_bytes: int = 8 << 20

    def ranks(self) -> int:
        """Returns ``dp * pp * tp``."""
        return self.dp * self.pp * self.tp

    def validate(self) -> None:
        """Raises ``ValueError`` if the spec is inconsistent."""
        if self.dp < 1 or self.pp < 1 or self.tp < 1:
            raise ValueError("dp, pp and tp must be at least 1")
        if self.microbatches < 1 or self.layers_per_stage < 1 or self.steps < 1:
            raise ValueError(
                "microbatches, layers_per_stage and steps must be at least 1"
            )
        if self.dp_buckets < 1 or self.dp_buckets > self.layers_per_stage:
            raise ValueError(
                "dp_buckets must be between 1 and layers_per_stage"
            )
        if self.moe_every < 0 or self.ep_size < 1 or self.dp % self.ep_size:
            raise ValueError("ep_size must divide dp, and moe_every >= 0")
        span = 2 * max(self.dp, self.tp, self.ep_size)
        limit = (
            self.steps * self.microbatches * (self.layers_per_stage + 1) * 16
        )
        if limit * span >= _TAG_LIMIT:
            raise ValueError("graph too large for 31-bit message tags")


def _tag_of(s: TrainingSpec, step: int, mb: int, layer: int, kind: int) -> int:
    span = 2 * max(s.dp, s.tp, s.ep_size)
    slot = (step * s.microbatches + mb) * (s.layers_per_stage + 1) + layer
    return (slot * 16 + kind) * span


def _after(node_id: int) -> tuple[int, ...]:
    return (node_id,) if node_id >= 0 else ()


def _training_rank(s: TrainingSpec, rank: int, builder: Any) -> None:
    t = rank % s.tp
    p = (rank // s.tp) % s.pp
    d = rank // (s.tp * s.pp)

    def rank_of(dd: int, pp_: int, tt: int) -> int:
        return (dd * s.pp + pp_) * s.tp + tt

    tpg = [rank_of(d, p, k) for k in range(s.tp)]
    dpg = [rank_of(k, p, t) for k in range(s.dp)]
    ep_start = d - d % s.ep_size
    epg = [rank_of(ep_start + k, p, t) for k in range(s.ep_size)]
    num_layers = s.layers_per_stage
    num_mb = s.microbatches

    def is_moe(layer: int) -> bool:
        return s.moe_every > 0 and layer % s.moe_every == s.moe_every - 1

    def bucket_of(layer: int) -> int:
        return (num_layers - 1 - layer) * s.dp_buckets // num_layers

    prev = -1
    for step in range(s.steps):
        for mb in range(num_mb):
            if p > 0:
                prev = builder.recv(
                    rank_of(d, p - 1, t),
                    s.pp_bytes,
                    _tag_of(s, step, mb, num_layers, _K_PP_F),
                    _after(prev),
                )
            for layer in range(num_layers):
                prev = builder.calc(s.layer_fwd_ns, _after(prev))
                if s.tp > 1:
                    prev = builder.allreduce(
                        tpg,
                        t,
                        s.tp_bytes,
                        _tag_of(s, step, mb, layer, _K_TP_F),
                        _after(prev),
                    )
                if is_moe(layer):
                    prev = builder.alltoall(
                        epg,
                        d % s.ep_size,
                        s.moe_bytes,
                        _tag_of(s, step, mb, layer, _K_MOE_F1),
                        _after(prev),
                    )
                    prev = builder.calc(s.expert_ns, _after(prev))
                    prev = builder.alltoall(
                        epg,
                        d % s.ep_size,
                        s.moe_bytes,
                        _tag_of(s, step, mb, layer, _K_MOE_F2),
                        _after(prev),
                    )
            if p < s.pp - 1:
                builder.send(
                    rank_of(d, p + 1, t),
                    s.pp_bytes,
                    _tag_of(s, step, mb, num_layers, _K_PP_F),
                    _after(prev),
                )

        dp_done: list[int] = []
        for mb in range(num_mb - 1, -1, -1):
            if p < s.pp - 1:
                prev = builder.recv(
                    rank_of(d, p + 1, t),
                    s.pp_bytes,
                    _tag_of(s, step, mb, num_layers, _K_PP_B),
                    _after(prev),
                )
            for layer in range(num_layers - 1, -1, -1):
                prev = builder.calc(s.layer_bwd_ns, _after(prev))
                if s.tp > 1:
                    prev = builder.allreduce(
                        tpg,
                        t,
                        s.tp_bytes,
                        _tag_of(s, step, mb, layer, _K_TP_B),
                        _after(prev),
                    )
                if is_moe(layer):
                    prev = builder.alltoall(
                        epg,
                        d % s.ep_size,
                        s.moe_bytes,
                        _tag_of(s, step, mb, layer, _K_MOE_B1),
                        _after(prev),
                    )
                    prev = builder.calc(s.expert_ns, _after(prev))
                    prev = builder.alltoall(
                        epg,
                        d % s.ep_size,
                        s.moe_bytes,
                        _tag_of(s, step, mb, layer, _K_MOE_B2),
                        _after(prev),
                    )
                if (
                    mb == 0
                    and s.dp > 1
                    and (layer == 0 or bucket_of(layer - 1) != bucket_of(layer))
                ):
                    dp_done.append(
                        builder.allreduce(
                            dpg,
                            d,
                            s.dp_bytes // s.dp_buckets,
                            _tag_of(s, step, 0, bucket_of(layer), _K_DP),
                            _after(prev),
                        )
                    )
            if p > 0:
                builder.send(
                    rank_of(d, p - 1, t),
                    s.pp_bytes,
                    _tag_of(s, step, mb, num_layers, _K_PP_B),
                    _after(prev),
                )
        waits = list(dp_done)
        if prev >= 0:
            waits.append(prev)
        prev = builder.calc(s.optimizer_ns, waits)


class _GoalTextBuilder:
    __slots__ = ("lines", "next_id")

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.next_id = 0

    def _deps(self, node_id: int, dep: list[int] | tuple[int, ...]) -> None:
        for x in dep:
            self.lines.append(f"l{node_id + 1} requires l{x + 1}")

    def calc(self, ns: int, dep: list[int] | tuple[int, ...]) -> int:
        nid = self.next_id
        self.next_id += 1
        self.lines.append(f"l{nid + 1}: calc {ns} cpu 0")
        self._deps(nid, dep)
        return nid

    def send(
        self,
        peer: int,
        nbytes: int,
        msg_tag: int,
        dep: list[int] | tuple[int, ...],
    ) -> int:
        nid = self.next_id
        self.next_id += 1
        self.lines.append(
            f"l{nid + 1}: send {nbytes}b to {peer} tag {msg_tag} cpu 0 nic 0"
        )
        self._deps(nid, dep)
        return nid

    def recv(
        self,
        peer: int,
        nbytes: int,
        msg_tag: int,
        dep: list[int] | tuple[int, ...],
    ) -> int:
        nid = self.next_id
        self.next_id += 1
        self.lines.append(
            f"l{nid + 1}: recv {nbytes}b from {peer} tag {msg_tag} cpu 0 nic 0"
        )
        self._deps(nid, dep)
        return nid

    def allreduce(
        self,
        group: list[int],
        idx: int,
        nbytes: int,
        msg_tag: int,
        dep: tuple[int, ...],
    ) -> int:
        g = len(group)
        if g <= 1:
            return dep[0] if dep else -1
        chunk = nbytes // g
        nxt = group[(idx + 1) % g]
        prv = group[(idx + g - 1) % g]
        previous = dep[0] if dep else -1
        for phase in range(2 * (g - 1)):
            t = msg_tag + phase
            self.send(nxt, chunk, t, _after(previous))
            previous = self.recv(prv, chunk, t, _after(previous))
        return previous

    def alltoall(
        self,
        group: list[int],
        idx: int,
        nbytes: int,
        msg_tag: int,
        dep: tuple[int, ...],
    ) -> int:
        g = len(group)
        if g <= 1:
            return dep[0] if dep else -1
        pending: list[int] = []
        for i, peer in enumerate(group):
            if i == idx:
                continue
            pending.append(self.send(peer, nbytes, msg_tag, dep))
            pending.append(self.recv(peer, nbytes, msg_tag, dep))
        return self.calc(0, pending)


class _ChakraBuilder:
    __slots__ = ("nodes", "rank", "next_id")

    def __init__(self, rank: int) -> None:
        self.nodes: list[chakra.NodeSpec] = []
        self.rank = rank
        self.next_id = 0

    @staticmethod
    def _pg_name(group: list[int]) -> str:
        stride = group[1] - group[0] if len(group) > 1 else 1
        return f"pg_{group[0]}_{stride}_{len(group)}"

    def _emit(
        self,
        prefix: str,
        node_type: int,
        dep: list[int] | tuple[int, ...],
        *,
        duration_micros: int = 0,
        attrs: tuple[chakra.AttrSpec, ...] = (),
    ) -> int:
        nid = self.next_id
        self.next_id += 1
        self.nodes.append(
            chakra.NodeSpec(
                id=nid,
                name=f"{prefix}_{nid}",
                type=node_type,
                duration_micros=duration_micros,
                data_deps=tuple(dep),
                attr=attrs,
            )
        )
        return nid

    def calc(self, ns: int, dep: list[int] | tuple[int, ...]) -> int:
        return self._emit(
            "compute", chakra.COMP_NODE, dep, duration_micros=ns // 1000
        )

    def send(
        self,
        peer: int,
        nbytes: int,
        msg_tag: int,
        dep: list[int] | tuple[int, ...],
    ) -> int:
        return self._emit(
            "send",
            chakra.COMM_SEND_NODE,
            dep,
            attrs=(
                chakra.make_attr("comm_src", int64_val=self.rank),
                chakra.make_attr("comm_dst", int64_val=peer),
                chakra.make_attr("comm_size", int64_val=nbytes),
                chakra.make_attr("comm_tag", int64_val=msg_tag),
            ),
        )

    def recv(
        self,
        peer: int,
        nbytes: int,
        msg_tag: int,
        dep: list[int] | tuple[int, ...],
    ) -> int:
        return self._emit(
            "recv",
            chakra.COMM_RECV_NODE,
            dep,
            attrs=(
                chakra.make_attr("comm_src", int64_val=peer),
                chakra.make_attr("comm_dst", int64_val=self.rank),
                chakra.make_attr("comm_size", int64_val=nbytes),
                chakra.make_attr("comm_tag", int64_val=msg_tag),
            ),
        )

    def _collective(
        self,
        name: str,
        comm_type: int,
        nbytes: int,
        dep: tuple[int, ...],
        pg_name: str,
    ) -> int:
        return self._emit(
            name,
            chakra.COMM_COLL_NODE,
            dep,
            duration_micros=max(10, nbytes // 1000),
            attrs=(
                chakra.make_attr("comm_type", int64_val=comm_type),
                chakra.make_attr("comm_size", int64_val=nbytes),
                chakra.make_attr("pg_name", string_val=pg_name),
            ),
        )

    def allreduce(
        self,
        group: list[int],
        _idx: int,
        nbytes: int,
        _msg_tag: int,
        dep: tuple[int, ...],
    ) -> int:
        if len(group) <= 1:
            return dep[0] if dep else -1
        return self._collective(
            "all_reduce", 0, nbytes, dep, self._pg_name(group)
        )

    def alltoall(
        self,
        group: list[int],
        _idx: int,
        nbytes: int,
        _msg_tag: int,
        dep: tuple[int, ...],
    ) -> int:
        if len(group) <= 1:
            return dep[0] if dep else -1
        return self._collective(
            "all_to_all", 6, nbytes, dep, self._pg_name(group)
        )


def write_goal(path: pathlib.Path, spec: TrainingSpec | None = None) -> int:
    """Writes a 3D-parallel training schedule as GOAL text."""
    s = spec or TrainingSpec()
    s.validate()
    out = [f"num_ranks {s.ranks()}"]
    total = 0
    for rank in range(s.ranks()):
        out.append("")
        out.append(f"rank {rank} {{")
        b = _GoalTextBuilder()
        _training_rank(s, rank, b)
        out.extend(b.lines)
        total += b.next_id
        out.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return total


def write_goal_bin(path: pathlib.Path, spec: TrainingSpec | None = None) -> int:
    """Writes the 3D-parallel training schedule as a GOAL ``.bin`` file."""
    tmp_goal = path.with_suffix(".tmp.goal")
    try:
        count = write_goal(tmp_goal, spec)
        goal.compile_to_bin(tmp_goal, path)
        return count
    finally:
        if tmp_goal.exists():
            tmp_goal.unlink()


def write_chakra(
    out_dir: pathlib.Path, spec: TrainingSpec | None = None
) -> int:
    """Writes a 3D-parallel training graph as one Chakra ``.et`` per rank."""
    s = spec or TrainingSpec()
    s.validate()
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for rank in range(s.ranks()):
        b = _ChakraBuilder(rank)
        _training_rank(s, rank, b)
        chakra.write_et(out_dir / f"trace.rank{rank}.et", b.nodes)
        total += b.next_id
    return total
