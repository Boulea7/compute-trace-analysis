"""Pure-Python GOAL text and SPCL LogGOPSim .bin test fixture writers."""

from __future__ import annotations

import pathlib
import struct

import numpy as np

from cta.adapters.goal import reader

_RANK_COUNT_HEADER_BYTES = 6
_JUMP_TABLE_ENTRY_BYTES = 16
_NO_REQUIRES_APPENDIX = 999
_NO_IREQUIRES_APPENDIX = 0xFFFFFFFF


def _generate_rank_lines(
    rank: int,
    world_size: int,
    compute_ns: int,
    allreduce_bytes: int,
    steps: int,
    ring: bool,
) -> list[str]:
    """Builds the GOAL text lines inside one ``rank N { ... }`` block."""
    lines: list[str] = []
    label_count = 0
    previous = 0

    def next_label() -> int:
        nonlocal label_count
        label_count += 1
        return label_count

    for step in range(steps):
        calc = next_label()
        lines.append(f"l{calc}: calc {compute_ns} cpu 0")
        if previous:
            lines.append(f"l{calc} requires l{previous}")
        previous = calc
        if world_size <= 1:
            continue
        if ring:
            chunk = allreduce_bytes // world_size
            next_rank = (rank + 1) % world_size
            prev_rank = (rank - 1 + world_size) % world_size
            for phase in range(2 * (world_size - 1)):
                msg_tag = step * 100 + phase
                send = next_label()
                recv = next_label()
                lines.append(
                    f"l{send}: send {chunk}b to {next_rank} "
                    f"tag {msg_tag} cpu 0 nic 0"
                )
                lines.append(
                    f"l{recv}: recv {chunk}b from {prev_rank} "
                    f"tag {msg_tag} cpu 0 nic 0"
                )
                lines.append(f"l{send} requires l{previous}")
                lines.append(f"l{recv} requires l{previous}")
                previous = recv
        else:
            barrier = next_label()
            lines.append(f"l{barrier}: calc 0 cpu 0")
            for peer in range(world_size):
                if peer == rank:
                    continue
                msg_tag = step * 100 + 1
                send = next_label()
                recv = next_label()
                lines.append(
                    f"l{send}: send {allreduce_bytes}b to {peer} "
                    f"tag {msg_tag} cpu 0 nic 0"
                )
                lines.append(
                    f"l{recv}: recv {allreduce_bytes}b from {peer} "
                    f"tag {msg_tag} cpu 0 nic 0"
                )
                lines.append(f"l{send} requires l{previous}")
                lines.append(f"l{recv} requires l{previous}")
                lines.append(f"l{barrier} requires l{send}")
                lines.append(f"l{barrier} requires l{recv}")
            previous = barrier
    return lines


def write_allreduce(
    path: pathlib.Path,
    *,
    world_size: int = 4,
    compute_ns: int = 1_000_000,
    allreduce_bytes: int = 400_000,
    steps: int = 2,
    algorithm: str = "ring",
) -> pathlib.Path:
    """Writes a multi-rank ``.goal`` text schedule with an AllReduce."""
    ring = algorithm == "ring"
    out = [f"num_ranks {world_size}"]
    for rank in range(world_size):
        out.append("")
        out.append(f"rank {rank} {{")
        out.extend(
            _generate_rank_lines(
                rank, world_size, compute_ns, allreduce_bytes, steps, ring
            )
        )
        out.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def compile_to_bin(
    goal_path: pathlib.Path, bin_path: pathlib.Path
) -> pathlib.Path:
    """Compiles a ``.goal`` text schedule into a LogGOPSim ``.bin`` file."""
    nodes, edges = reader.parse_goal_text(goal_path)
    num_ranks = int(np.max(nodes["rank"].to_numpy())) + 1 if nodes.height else 1

    rank_blobs: list[bytes] = []
    for rank in range(num_ranks):
        rank_nodes = nodes.filter(nodes["rank"] == rank).sort("node_id")
        rank_edges = edges.filter(edges["rank"] == rank)
        num_nodes = rank_nodes.height
        if num_nodes == 0:
            rank_blobs.append(struct.pack("<II", 0, 0))
            continue

        in_degree = np.zeros(num_nodes, dtype=np.uint32)
        requires_succ: list[list[int]] = [[] for _ in range(num_nodes)]
        irequires_succ: list[list[int]] = [[] for _ in range(num_nodes)]
        for edge in rank_edges.iter_rows(named=True):
            src_id = int(edge["src_id"])
            dst_id = int(edge["dst_id"])
            in_degree[dst_id] += 1
            if str(edge["dep_kind"]) == "irequires":
                irequires_succ[src_id].append(dst_id)
            else:
                requires_succ[src_id].append(dst_id)

        root_ids = np.flatnonzero(in_degree == 0).astype(np.uint32)
        records = np.zeros(num_nodes, dtype=reader.GOAL_BIN_NODE_DTYPE)
        appendix: list[int] = []

        for i, node in enumerate(rank_nodes.iter_rows(named=True)):
            rec = records[i]
            op_class = str(node["op_class"])
            rec["deps_cnt"] = in_degree[i]
            if op_class == "comm_send":
                rec["op_type"] = reader.OPTYPE_SEND
                rec["peer"] = int(node["dst_rank"])
                rec["size"] = int(node["size_bytes"])
            elif op_class == "comm_recv":
                rec["op_type"] = reader.OPTYPE_RECV
                rec["peer"] = int(node["src_rank"])
                rec["size"] = int(node["size_bytes"])
            else:
                rec["op_type"] = reader.OPTYPE_CALC
                rec["peer"] = 0
                rec["size"] = int(node["duration_ns"])
            rec["tag"] = int(node["message_tag"])
            rec["proc"] = int(node["cpu"])
            rec["nic"] = int(node["nic"])

            req_ids = requires_succ[i]
            rec["num_deps"] = len(req_ids)
            rec["deps_apdx"] = (
                len(appendix) if req_ids else _NO_REQUIRES_APPENDIX
            )
            appendix.extend(req_ids)

            ireq_ids = irequires_succ[i]
            rec["num_startdeps"] = len(ireq_ids)
            rec["startdeps_apdx"] = (
                len(appendix) if ireq_ids else _NO_IREQUIRES_APPENDIX
            )
            appendix.extend(ireq_ids)

        rank_blobs.append(
            b"".join(
                [
                    struct.pack("<II", num_nodes, len(root_ids)),
                    root_ids.astype("<u4").tobytes(),
                    records.tobytes(),
                    np.asarray(appendix, dtype="<u4").tobytes(),
                ]
            )
        )

    jump_table: list[int] = []
    blob_offset = _RANK_COUNT_HEADER_BYTES + _JUMP_TABLE_ENTRY_BYTES * num_ranks
    for rank_blob in rank_blobs:
        jump_table.extend([blob_offset, blob_offset + len(rank_blob)])
        blob_offset += len(rank_blob)

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    with bin_path.open("wb") as fh:
        fh.write(
            struct.pack("<QIBB", reader.GOAL_MAGIC_COOKIE, num_ranks, 0, 0)
        )
        fh.write(np.asarray(jump_table, dtype="<u8").tobytes())
        for rank_blob in rank_blobs:
            fh.write(rank_blob)
    return bin_path


def write_allreduce_bin(
    path: pathlib.Path,
    *,
    world_size: int = 4,
    compute_ns: int = 1_000_000,
    allreduce_bytes: int = 400_000,
    steps: int = 2,
    algorithm: str = "ring",
) -> pathlib.Path:
    """Writes the ``write_allreduce`` schedule directly as a ``.bin`` file."""
    tmp_goal = path.with_suffix(".tmp.goal")
    try:
        write_allreduce(
            tmp_goal,
            world_size=world_size,
            compute_ns=compute_ns,
            allreduce_bytes=allreduce_bytes,
            steps=steps,
            algorithm=algorithm,
        )
        return compile_to_bin(tmp_goal, path)
    finally:
        if tmp_goal.exists():
            tmp_goal.unlink()
