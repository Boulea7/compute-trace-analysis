# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Execution-graph edge indexing and critical-path DAG solver."""

from libc.math cimport isfinite
from libc.stdint cimport int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, qsort, realloc
from libc.string cimport memcpy, memset

import numpy as np
cimport numpy as cnp

cnp.import_array()

cdef uint32_t _NONE_U32 = 0xFFFFFFFF


cdef inline uint64_t _mix64(uint64_t x) noexcept nogil:
    x ^= x >> 30
    x *= 0xBF58476D1CE4E5B9ULL
    x ^= x >> 27
    x *= 0x94D049BB133111EBULL
    return x ^ (x >> 31)


# ---------------------------------------------------------------------------
# Vertex index and P2P channel linker for build_dag_edges.

cdef struct _Run:
    uint64_t rank
    uint64_t first
    uint64_t length


cdef struct _VertexSlot:
    uint64_t rank
    uint64_t node_id
    uint32_t head


cdef struct _ChannelKey:
    int64_t src
    int64_t dst
    int64_t tag


cdef int _cmp_run(const void* a, const void* b) noexcept nogil:
    cdef uint64_t ra = (<const _Run*>a).rank
    cdef uint64_t rb = (<const _Run*>b).rank
    if ra < rb:
        return -1
    if ra > rb:
        return 1
    return 0


cdef inline uint64_t _hash_channel(int64_t src, int64_t dst, int64_t tag) noexcept nogil:
    return _mix64(
        (<uint64_t>src) * 0x9E3779B97F4A7C15ULL
        ^ _mix64(
            (<uint64_t>dst) * 0xC2B2AE3D27D4EB4FULL ^ (<uint64_t>tag)
        )
    )


cdef class VertexIndex:
    """(rank, node_id) -> vertex index supporting dense runs or hashing."""

    cdef bint dense
    cdef _Run* runs
    cdef Py_ssize_t num_runs
    cdef _VertexSlot* slots
    cdef uint64_t mask
    cdef uint32_t* next_v
    cdef Py_ssize_t n_verts

    def __cinit__(
        self,
        const uint64_t[::1] rank,
        const uint64_t[::1] node_id,
    ) -> None:
        cdef Py_ssize_t n = rank.shape[0]
        if node_id.shape[0] != n:
            raise ValueError("rank and node_id must have the same length")
        self.dense = False
        self.runs = NULL
        self.num_runs = 0
        self.slots = NULL
        self.mask = 0
        self.next_v = NULL
        self.n_verts = n
        if n == 0:
            self.dense = True
            return
        if not self._try_dense(rank, node_id, n):
            self._build_hash(rank, node_id, n)

    def __dealloc__(self) -> None:
        if self.runs != NULL:
            free(self.runs)
            self.runs = NULL
        if self.slots != NULL:
            free(self.slots)
            self.slots = NULL
        if self.next_v != NULL:
            free(self.next_v)
            self.next_v = NULL

    cdef bint _try_dense(
        self,
        const uint64_t[::1] rank,
        const uint64_t[::1] node_id,
        Py_ssize_t n,
    ) except -1:
        cdef Py_ssize_t cap = 64
        cdef Py_ssize_t count = 0
        cdef _Run* runs = <_Run*>malloc(<size_t>cap * sizeof(_Run))
        cdef _Run* grown
        if runs == NULL:
            raise MemoryError()
        cdef Py_ssize_t i
        cdef uint64_t r, nid
        cdef bint ok = True
        with nogil:
            for i in range(n):
                r = rank[i]
                nid = node_id[i]
                if count == 0 or runs[count - 1].rank != r:
                    if nid != 0:
                        ok = False
                        break
                    if count == cap:
                        cap *= 2
                        grown = <_Run*>realloc(runs, <size_t>cap * sizeof(_Run))
                        if grown == NULL:
                            ok = False
                            break
                        runs = grown
                    runs[count].rank = r
                    runs[count].first = <uint64_t>i
                    runs[count].length = 1
                    count += 1
                else:
                    if nid != runs[count - 1].length:
                        ok = False
                        break
                    runs[count - 1].length += 1
            if ok and count > 1:
                qsort(runs, <size_t>count, sizeof(_Run), _cmp_run)
                for i in range(1, count):
                    if runs[i - 1].rank == runs[i].rank:
                        ok = False
                        break
        if not ok:
            free(runs)
            return False
        self.runs = runs
        self.num_runs = count
        self.dense = True
        return True

    cdef void _build_hash(
        self,
        const uint64_t[::1] rank,
        const uint64_t[::1] node_id,
        Py_ssize_t n,
    ) except *:
        cdef uint64_t cap = 16
        cdef uint64_t target = 2 * (<uint64_t>n)
        while cap < target:
            cap <<= 1
        cdef _VertexSlot* slots = <_VertexSlot*>malloc(
            <size_t>cap * sizeof(_VertexSlot)
        )
        cdef uint32_t* next_v = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
        if slots == NULL or next_v == NULL:
            free(slots)
            free(next_v)
            raise MemoryError()
        cdef uint64_t mask = cap - 1
        cdef uint64_t i, slot
        cdef Py_ssize_t v
        cdef uint64_t r, nid
        with nogil:
            for i in range(cap):
                slots[i].rank = 0
                slots[i].node_id = 0
                slots[i].head = _NONE_U32
            for v in range(n):
                r = rank[v]
                nid = node_id[v]
                slot = _mix64(r * 0x9E3779B97F4A7C15ULL ^ nid) & mask
                while slots[slot].head != _NONE_U32 and not (
                    slots[slot].rank == r and slots[slot].node_id == nid
                ):
                    slot = (slot + 1) & mask
                if slots[slot].head == _NONE_U32:
                    slots[slot].rank = r
                    slots[slot].node_id = nid
                next_v[v] = slots[slot].head
                slots[slot].head = <uint32_t>v
        self.slots = slots
        self.next_v = next_v
        self.mask = mask
        self.dense = False

    cdef inline Py_ssize_t _find_run(self, uint64_t r) noexcept nogil:
        cdef Py_ssize_t lo = 0, hi = self.num_runs, mid
        while lo < hi:
            mid = lo + ((hi - lo) >> 1)
            if self.runs[mid].rank < r:
                lo = mid + 1
            else:
                hi = mid
        if lo < self.num_runs and self.runs[lo].rank == r:
            return lo
        return -1

    cdef inline uint32_t _find_head(self, uint64_t r, uint64_t nid) noexcept nogil:
        if self.slots == NULL:
            return _NONE_U32
        cdef uint64_t mask = self.mask
        cdef uint64_t slot = _mix64(r * 0x9E3779B97F4A7C15ULL ^ nid) & mask
        while self.slots[slot].head != _NONE_U32:
            if self.slots[slot].rank == r and self.slots[slot].node_id == nid:
                return self.slots[slot].head
            slot = (slot + 1) & mask
        return _NONE_U32

    def lookup_block(
        self,
        Py_ssize_t begin,
        Py_ssize_t end,
        const uint64_t[::1] e_rank,
        const uint64_t[::1] e_src,
        const uint64_t[::1] e_dst,
    ) -> tuple[cnp.ndarray, cnp.ndarray]:
        """Resolves intra-rank edges [begin, end) to vertex-id arrays without GIL."""
        cdef Py_ssize_t m = e_rank.shape[0]
        if e_src.shape[0] != m or e_dst.shape[0] != m:
            raise ValueError("per-edge arrays must have the same length")
        if begin < 0 or begin > end or end > m:
            raise ValueError("need 0 <= begin <= end <= len(e_rank)")
        cdef Py_ssize_t count = end - begin
        if count <= 0 or self.n_verts == 0:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)
        cdef Py_ssize_t cap = count if count > 16 else 16
        cdef uint32_t* out_src = <uint32_t*>malloc(<size_t>cap * sizeof(uint32_t))
        cdef uint32_t* out_dst = <uint32_t*>malloc(<size_t>cap * sizeof(uint32_t))
        if out_src == NULL or out_dst == NULL:
            free(out_src)
            free(out_dst)
            raise MemoryError()
        cdef Py_ssize_t out_len = 0
        cdef Py_ssize_t i, cur_run = -1
        cdef uint64_t r, sid, did
        cdef uint32_t u, v, u_head, v_head
        cdef uint32_t* tmp_src
        cdef uint32_t* tmp_dst
        cdef Py_ssize_t new_cap
        cdef bint oom = False
        try:
            with nogil:
                if self.dense:
                    for i in range(begin, end):
                        r = e_rank[i]
                        if cur_run < 0 or self.runs[cur_run].rank != r:
                            cur_run = self._find_run(r)
                        if cur_run < 0:
                            continue
                        sid = e_src[i]
                        did = e_dst[i]
                        if (
                            sid < self.runs[cur_run].length
                            and did < self.runs[cur_run].length
                        ):
                            if out_len == cap:
                                new_cap = cap * 2
                                tmp_src = <uint32_t*>realloc(
                                    out_src, <size_t>new_cap * sizeof(uint32_t)
                                )
                                tmp_dst = <uint32_t*>realloc(
                                    out_dst, <size_t>new_cap * sizeof(uint32_t)
                                )
                                if tmp_src == NULL or tmp_dst == NULL:
                                    if tmp_src != NULL:
                                        out_src = tmp_src
                                    if tmp_dst != NULL:
                                        out_dst = tmp_dst
                                    oom = True
                                    break
                                out_src = tmp_src
                                out_dst = tmp_dst
                                cap = new_cap
                            out_src[out_len] = <uint32_t>(
                                self.runs[cur_run].first + sid
                            )
                            out_dst[out_len] = <uint32_t>(
                                self.runs[cur_run].first + did
                            )
                            out_len += 1
                else:
                    for i in range(begin, end):
                        r = e_rank[i]
                        u_head = self._find_head(r, e_src[i])
                        if u_head == _NONE_U32:
                            continue
                        v_head = self._find_head(r, e_dst[i])
                        if v_head == _NONE_U32:
                            continue
                        u = u_head
                        while u != _NONE_U32:
                            v = v_head
                            while v != _NONE_U32:
                                if out_len == cap:
                                    new_cap = cap * 2
                                    tmp_src = <uint32_t*>realloc(
                                        out_src,
                                        <size_t>new_cap * sizeof(uint32_t),
                                    )
                                    tmp_dst = <uint32_t*>realloc(
                                        out_dst,
                                        <size_t>new_cap * sizeof(uint32_t),
                                    )
                                    if tmp_src == NULL or tmp_dst == NULL:
                                        if tmp_src != NULL:
                                            out_src = tmp_src
                                        if tmp_dst != NULL:
                                            out_dst = tmp_dst
                                        oom = True
                                        break
                                    out_src = tmp_src
                                    out_dst = tmp_dst
                                    cap = new_cap
                                out_src[out_len] = u
                                out_dst[out_len] = v
                                out_len += 1
                                v = self.next_v[v]
                            if oom:
                                break
                            u = self.next_v[u]
                        if oom:
                            break
            if oom:
                raise MemoryError()
            src_arr = np.empty(out_len, dtype=np.uint32)
            dst_arr = np.empty(out_len, dtype=np.uint32)
            if out_len > 0:
                memcpy(
                    cnp.PyArray_DATA(src_arr),
                    out_src,
                    <size_t>out_len * sizeof(uint32_t),
                )
                memcpy(
                    cnp.PyArray_DATA(dst_arr),
                    out_dst,
                    <size_t>out_len * sizeof(uint32_t),
                )
            return src_arr, dst_arr
        finally:
            free(out_src)
            free(out_dst)


def link_point_to_point(
    const uint8_t[::1] is_send,
    const uint8_t[::1] is_recv,
    const int64_t[::1] src_rank,
    const int64_t[::1] dst_rank,
    const int64_t[::1] tag,
) -> tuple[cnp.ndarray, cnp.ndarray]:
    """Pairs the k-th send with the k-th recv per (src_rank, dst_rank, tag)."""
    cdef Py_ssize_t n = is_send.shape[0]
    if (
        is_recv.shape[0] != n
        or src_rank.shape[0] != n
        or dst_rank.shape[0] != n
        or tag.shape[0] != n
    ):
        raise ValueError("per-vertex arrays must have the same length")
    if n == 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

    cdef Py_ssize_t v, p2p = 0
    with nogil:
        for v in range(n):
            if is_send[v] or is_recv[v]:
                p2p += 1
    if p2p == 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

    cdef uint64_t cap = 16
    cdef uint64_t target = 2 * (<uint64_t>p2p)
    while cap < target:
        cap <<= 1
    cdef uint64_t mask = cap - 1

    cdef uint32_t* table = <uint32_t*>malloc(<size_t>cap * sizeof(uint32_t))
    cdef _ChannelKey* keys = <_ChannelKey*>malloc(
        <size_t>p2p * sizeof(_ChannelKey)
    )
    cdef uint32_t* channel = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
    cdef uint32_t* sends = <uint32_t*>calloc(<size_t>p2p, sizeof(uint32_t))
    cdef uint32_t* recvs = <uint32_t*>calloc(<size_t>p2p, sizeof(uint32_t))
    cdef uint64_t* send_at = NULL
    cdef uint64_t* recv_at = NULL
    cdef uint64_t* send_fill = NULL
    cdef uint64_t* recv_fill = NULL
    cdef uint32_t* send_list = NULL
    cdef uint32_t* recv_list = NULL
    cdef uint64_t i, slot, total_pairs = 0
    cdef Py_ssize_t channels = 0, c
    cdef uint32_t ch, pairs, k
    cdef int64_t sr, dr, tg
    cdef uint64_t pos = 0
    cdef uint32_t[::1] out_src
    cdef uint32_t[::1] out_dst

    if (
        table == NULL
        or keys == NULL
        or channel == NULL
        or sends == NULL
        or recvs == NULL
    ):
        free(table)
        free(keys)
        free(channel)
        free(sends)
        free(recvs)
        raise MemoryError()

    try:
        with nogil:
            for i in range(cap):
                table[i] = _NONE_U32
            for v in range(n):
                if not is_send[v] and not is_recv[v]:
                    channel[v] = _NONE_U32
                    continue
                sr = src_rank[v]
                dr = dst_rank[v]
                tg = tag[v]
                slot = _hash_channel(sr, dr, tg) & mask
                while table[slot] != _NONE_U32 and not (
                    keys[table[slot]].src == sr
                    and keys[table[slot]].dst == dr
                    and keys[table[slot]].tag == tg
                ):
                    slot = (slot + 1) & mask
                if table[slot] == _NONE_U32:
                    ch = <uint32_t>channels
                    table[slot] = ch
                    keys[channels].src = sr
                    keys[channels].dst = dr
                    keys[channels].tag = tg
                    channels += 1
                else:
                    ch = table[slot]
                channel[v] = ch
                if is_send[v]:
                    sends[ch] += 1
                if is_recv[v]:
                    recvs[ch] += 1

        send_at = <uint64_t*>malloc(<size_t>(channels + 1) * sizeof(uint64_t))
        recv_at = <uint64_t*>malloc(<size_t>(channels + 1) * sizeof(uint64_t))
        send_fill = <uint64_t*>malloc(<size_t>channels * sizeof(uint64_t))
        recv_fill = <uint64_t*>malloc(<size_t>channels * sizeof(uint64_t))
        if (
            send_at == NULL
            or recv_at == NULL
            or send_fill == NULL
            or recv_fill == NULL
        ):
            raise MemoryError()

        with nogil:
            send_at[0] = 0
            recv_at[0] = 0
            for c in range(channels):
                send_fill[c] = send_at[c]
                recv_fill[c] = recv_at[c]
                send_at[c + 1] = send_at[c] + sends[c]
                recv_at[c + 1] = recv_at[c] + recvs[c]
                pairs = sends[c] if sends[c] < recvs[c] else recvs[c]
                total_pairs += pairs

        if total_pairs == 0:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

        send_list = <uint32_t*>malloc(
            <size_t>(send_at[channels] if send_at[channels] > 0 else 1)
            * sizeof(uint32_t)
        )
        recv_list = <uint32_t*>malloc(
            <size_t>(recv_at[channels] if recv_at[channels] > 0 else 1)
            * sizeof(uint32_t)
        )
        if send_list == NULL or recv_list == NULL:
            raise MemoryError()

        out_src_arr = np.empty(<Py_ssize_t>total_pairs, dtype=np.uint32)
        out_dst_arr = np.empty(<Py_ssize_t>total_pairs, dtype=np.uint32)
        out_src = out_src_arr
        out_dst = out_dst_arr

        with nogil:
            for v in range(n):
                ch = channel[v]
                if ch == _NONE_U32:
                    continue
                if is_send[v]:
                    send_list[send_fill[ch]] = <uint32_t>v
                    send_fill[ch] += 1
                if is_recv[v]:
                    recv_list[recv_fill[ch]] = <uint32_t>v
                    recv_fill[ch] += 1
            for c in range(channels):
                pairs = sends[c] if sends[c] < recvs[c] else recvs[c]
                for k in range(pairs):
                    out_src[pos] = send_list[send_at[c] + k]
                    out_dst[pos] = recv_list[recv_at[c] + k]
                    pos += 1
        return out_src_arr, out_dst_arr
    finally:
        free(table)
        free(keys)
        free(channel)
        free(sends)
        free(recvs)
        free(send_at)
        free(recv_at)
        free(send_fill)
        free(recv_fill)
        free(send_list)
        free(recv_list)


# ---------------------------------------------------------------------------
# CSR construction and Kahn critical-path + slack DAG solver.

cdef int _cmp_u32(const void* a, const void* b) noexcept nogil:
    cdef uint32_t va = (<const uint32_t*>a)[0]
    cdef uint32_t vb = (<const uint32_t*>b)[0]
    if va < vb:
        return -1
    if va > vb:
        return 1
    return 0


cdef inline void _sort_u32_slice(uint32_t* data, uint64_t length) noexcept nogil:
    cdef uint64_t i, j
    cdef uint32_t key
    if length <= 1:
        return
    if length <= 32:
        for i in range(1, length):
            key = data[i]
            j = i
            while j > 0 and data[j - 1] > key:
                data[j] = data[j - 1]
                j -= 1
            data[j] = key
    else:
        qsort(data, <size_t>length, sizeof(uint32_t), _cmp_u32)


cdef inline void _neumaier_add(double* total, double* comp, double x) noexcept nogil:
    cdef double t = total[0] + x
    cdef double abs_total = total[0] if total[0] >= 0.0 else -total[0]
    cdef double abs_x = x if x >= 0.0 else -x
    if abs_total >= abs_x:
        comp[0] += (total[0] - t) + x
    else:
        comp[0] += (x - t) + total[0]
    total[0] = t


def solve_dag(
    const double[::1] weights,
    const uint8_t[::1] is_comm,
    const uint8_t[::1] is_compute,
    const int64_t[::1] size_bytes,
    const int64_t[::1] matched_send,
    const uint32_t[::1] edge_src,
    const uint32_t[::1] edge_dst,
) -> dict[str, object]:
    """Solves the critical path, depth and per-node slack of an execution DAG.

    Nodes on a cycle are ordered by a depth-first search, and the edges that
    point back to an earlier node in that order are left out. A receive
    whose ``matched_send`` is on the critical path adds no bytes: the send
    counts them. ``matched_send`` is -1 for every other vertex.
    """
    cdef Py_ssize_t n = weights.shape[0]
    if (
        is_comm.shape[0] != n
        or is_compute.shape[0] != n
        or size_bytes.shape[0] != n
        or matched_send.shape[0] != n
    ):
        raise ValueError("per-vertex arrays must have the same length")
    cdef Py_ssize_t m = edge_src.shape[0]
    if edge_dst.shape[0] != m:
        raise ValueError("edge_src and edge_dst must have the same length")
    if n == 0:
        return {
            "num_edges": 0,
            "unordered": 0,
            "depth": 0,
            "makespan": 0.0,
            "critical_compute": 0.0,
            "critical_comm": 0.0,
            "critical_comm_bytes": 0,
            "mean_slack": 0.0,
            "zero_slack_ratio": 0.0,
        }
    if <uint64_t>n > 0xFFFFFFFFULL:
        raise ValueError("too many vertices")
    cdef Py_ssize_t i
    for i in range(n):
        if not isfinite(weights[i]):
            raise ValueError("weights must be finite")
        if matched_send[i] < -1 or matched_send[i] >= n:
            raise ValueError("matched_send must be -1 or a vertex")

    cdef uint64_t* row_ptr = <uint64_t*>calloc(<size_t>(n + 1), sizeof(uint64_t))
    cdef uint64_t* cursor = <uint64_t*>malloc(<size_t>n * sizeof(uint64_t))
    cdef uint32_t* successors = <uint32_t*>malloc(
        <size_t>(m if m > 0 else 1) * sizeof(uint32_t)
    )
    cdef int32_t* in_degree = <int32_t*>calloc(<size_t>n, sizeof(int32_t))
    cdef double* earliest_start = <double*>calloc(<size_t>n, sizeof(double))
    cdef double* earliest_finish = <double*>malloc(<size_t>n * sizeof(double))
    cdef double* latest_finish = <double*>malloc(<size_t>n * sizeof(double))
    cdef int32_t* depth = <int32_t*>malloc(<size_t>n * sizeof(int32_t))
    cdef int32_t* hops = <int32_t*>malloc(<size_t>n * sizeof(int32_t))
    cdef int64_t* parent = <int64_t*>malloc(<size_t>n * sizeof(int64_t))
    cdef uint32_t* order = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
    cdef uint32_t* position = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
    cdef uint32_t* stack = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
    cdef uint8_t* flags = <uint8_t*>calloc(<size_t>n, sizeof(uint8_t))

    if (
        row_ptr == NULL
        or cursor == NULL
        or successors == NULL
        or in_degree == NULL
        or earliest_start == NULL
        or earliest_finish == NULL
        or latest_finish == NULL
        or depth == NULL
        or hops == NULL
        or parent == NULL
        or order == NULL
        or position == NULL
        or stack == NULL
        or flags == NULL
    ):
        free(row_ptr)
        free(cursor)
        free(successors)
        free(in_degree)
        free(earliest_start)
        free(earliest_finish)
        free(latest_finish)
        free(depth)
        free(hops)
        free(parent)
        free(order)
        free(position)
        free(stack)
        free(flags)
        raise MemoryError()

    cdef Py_ssize_t u_idx, head, order_len = 0, sink = 0, tail, top
    cdef uint32_t u, v
    cdef uint64_t e, write = 0, row_begin = 0, row_end, row_len, kept, j, num_edges = 0
    cdef uint64_t unordered = 0, zero_slack = 0
    cdef int32_t u_depth, u_hops, max_depth = 0
    cdef double u_finish, makespan = 0.0, min_start, start_val, tol, slack
    cdef double slack_sum = 0.0, slack_comp = 0.0
    cdef double cp_compute = 0.0, cp_compute_comp = 0.0
    cdef double cp_comm = 0.0, cp_comm_comp = 0.0
    cdef int64_t cp_comm_bytes = 0, cur_parent, sent_by
    cdef Py_ssize_t path_len = 0, step
    cdef bint bad_edge = False
    cdef bint later, tied

    try:
        with nogil:
            # 1. Build sorted, deduplicated CSR successor graph.
            for i in range(m):
                if <Py_ssize_t>edge_src[i] >= n or <Py_ssize_t>edge_dst[i] >= n:
                    bad_edge = True
                    break
                row_ptr[edge_src[i] + 1] += 1
            if not bad_edge:
                for u_idx in range(n):
                    row_ptr[u_idx + 1] += row_ptr[u_idx]
                    cursor[u_idx] = row_ptr[u_idx]
                for i in range(m):
                    u = edge_src[i]
                    successors[cursor[u]] = edge_dst[i]
                    cursor[u] += 1
                for u_idx in range(n):
                    row_end = row_ptr[u_idx + 1]
                    row_len = row_end - row_begin
                    if row_len > 1:
                        _sort_u32_slice(successors + row_begin, row_len)
                        kept = 1
                        for j in range(1, row_len):
                            if successors[row_begin + j] != successors[row_begin + kept - 1]:
                                successors[row_begin + kept] = successors[row_begin + j]
                                kept += 1
                    else:
                        kept = row_len
                    if write != row_begin and kept > 0:
                        for j in range(kept):
                            successors[write + j] = successors[row_begin + j]
                    row_begin = row_end
                    row_ptr[u_idx] = write
                    write += kept
                row_ptr[n] = write
                num_edges = write

                # 2. Kahn order, then DFS reverse postorder for nodes on or behind a cycle.
                for e in range(num_edges):
                    in_degree[successors[e]] += 1
                for u_idx in range(n):
                    if in_degree[u_idx] == 0:
                        order[order_len] = <uint32_t>u_idx
                        order_len += 1
                head = 0
                while head < order_len:
                    u = order[head]
                    head += 1
                    for e in range(row_ptr[u], row_ptr[u + 1]):
                        v = successors[e]
                        in_degree[v] -= 1
                        if in_degree[v] == 0:
                            order[order_len] = v
                            order_len += 1

                unordered = <uint64_t>(n - order_len)
                if order_len < n:
                    for i in range(order_len):
                        flags[order[i]] = 1
                    tail = n
                    for u_idx in range(n):
                        if flags[u_idx]:
                            continue
                        flags[u_idx] = 1
                        cursor[u_idx] = row_ptr[u_idx]
                        stack[0] = <uint32_t>u_idx
                        top = 1
                        while top > 0:
                            u = stack[top - 1]
                            if cursor[u] < row_ptr[u + 1]:
                                v = successors[cursor[u]]
                                cursor[u] += 1
                                if not flags[v]:
                                    flags[v] = 1
                                    cursor[v] = row_ptr[v]
                                    stack[top] = v
                                    top += 1
                            else:
                                top -= 1
                                tail -= 1
                                order[tail] = u
                    memset(flags, 0, <size_t>n)
                for i in range(n):
                    position[order[i]] = <uint32_t>i

                # 3. Forward pass: longest-path DP in that order.
                for u_idx in range(n):
                    earliest_finish[u_idx] = weights[u_idx]
                    depth[u_idx] = 1
                    hops[u_idx] = 1
                    parent[u_idx] = -1
                for i in range(n):
                    u = order[i]
                    u_finish = earliest_finish[u]
                    u_depth = depth[u]
                    u_hops = hops[u]
                    for e in range(row_ptr[u], row_ptr[u + 1]):
                        v = successors[e]
                        if position[v] <= <uint32_t>i:
                            continue
                        if u_hops + 1 > hops[v]:
                            hops[v] = u_hops + 1
                        later = u_finish > earliest_start[v]
                        tied = u_finish == earliest_start[v]
                        if parent[v] == -1 or later or (
                            tied
                            and (
                                u_depth + 1 > depth[v]
                                or (
                                    u_depth + 1 == depth[v]
                                    and parent[v] > <int64_t>u
                                )
                            )
                        ):
                            earliest_start[v] = u_finish
                            earliest_finish[v] = u_finish + weights[v]
                            depth[v] = u_depth + 1
                            parent[v] = <int64_t>u

                sink = 0
                max_depth = hops[0]
                for u_idx in range(1, n):
                    if earliest_finish[u_idx] > earliest_finish[sink]:
                        sink = u_idx
                    if hops[u_idx] > max_depth:
                        max_depth = hops[u_idx]
                makespan = earliest_finish[sink]

                # 4. Backward pass: latest finish times.
                for u_idx in range(n):
                    latest_finish[u_idx] = makespan
                for i in range(n - 1, -1, -1):
                    u = order[i]
                    if row_ptr[u] == row_ptr[u + 1]:
                        continue
                    min_start = makespan
                    for e in range(row_ptr[u], row_ptr[u + 1]):
                        v = successors[e]
                        if position[v] <= <uint32_t>i:
                            continue
                        start_val = latest_finish[v] - weights[v]
                        if start_val < min_start:
                            min_start = start_val
                    latest_finish[u] = min_start

                # 5. Slack statistics with Neumaier compensated summation.
                tol = makespan * 1e-9
                if tol < 1e-6:
                    tol = 1e-6
                for u_idx in range(n):
                    slack = latest_finish[u_idx] - earliest_finish[u_idx]
                    if slack < 0.0:
                        slack = 0.0
                    _neumaier_add(&slack_sum, &slack_comp, slack)
                    if slack <= tol:
                        zero_slack += 1

                # 6. Walk critical chain from sink back to a source.
                cur_parent = <int64_t>sink
                while cur_parent != -1 and not flags[cur_parent]:
                    flags[cur_parent] = 1
                    if is_compute[cur_parent]:
                        _neumaier_add(
                            &cp_compute, &cp_compute_comp, weights[cur_parent]
                        )
                    if is_comm[cur_parent]:
                        _neumaier_add(
                            &cp_comm, &cp_comm_comp, weights[cur_parent]
                        )
                    path_len += 1
                    cur_parent = parent[cur_parent]

                # 7. Bytes of the path's comm ops; a send's receive adds none.
                cur_parent = <int64_t>sink
                for step in range(path_len):
                    if is_comm[cur_parent]:
                        sent_by = matched_send[cur_parent]
                        if sent_by < 0 or not flags[sent_by]:
                            cp_comm_bytes += size_bytes[cur_parent]
                    cur_parent = parent[cur_parent]

        if bad_edge:
            raise ValueError("edge names a vertex outside the graph")
        return {
            "num_edges": int(num_edges),
            "unordered": int(unordered),
            "depth": int(max_depth),
            "makespan": makespan,
            "critical_compute": cp_compute + cp_compute_comp,
            "critical_comm": cp_comm + cp_comm_comp,
            "critical_comm_bytes": int(cp_comm_bytes),
            "mean_slack": (slack_sum + slack_comp) / (<double>n),
            "zero_slack_ratio": (<double>zero_slack) / (<double>n),
        }
    finally:
        free(row_ptr)
        free(cursor)
        free(successors)
        free(in_degree)
        free(earliest_start)
        free(earliest_finish)
        free(latest_finish)
        free(depth)
        free(hops)
        free(parent)
        free(order)
        free(position)
        free(stack)
        free(flags)

