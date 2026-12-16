# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Pure-C Cython scanner and parser for GOAL text schedules (.goal)."""

from libc.stdint cimport int32_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memchr, memcmp, memcpy, memset

import numpy as np
cimport numpy as cnp

cnp.import_array()

cdef uint64_t _U64_MAX = 0xFFFFFFFFFFFFFFFFULL
cdef uint64_t _U32_MAX = 0xFFFFFFFFULL
cdef uint64_t _I32_MAX = 0x7FFFFFFFULL
cdef uint64_t _U16_MAX = 0xFFFFULL

cdef enum _ErrCode:
    _ERR_NONE = 0
    _ERR_OOM = 1
    _ERR_UTF8 = 2
    _ERR_U64 = 3
    _ERR_COL32 = 4
    _ERR_U16 = 5


cdef inline bint _is_space(unsigned char c) noexcept nogil:
    return c == 32 or (c >= 9 and c <= 13) or (c >= 28 and c <= 31)


cdef inline bint _is_digit(unsigned char c) noexcept nogil:
    return c >= 48 and c <= 57


cdef inline unsigned char _lower(unsigned char c) noexcept nogil:
    if c >= 65 and c <= 90:
        return <unsigned char>(c + 32)
    return c


cdef bint _validate_utf8(const unsigned char* data, size_t n) noexcept nogil:
    """RFC 3629 strict UTF-8 validator."""
    cdef size_t i = 0
    cdef unsigned char b0, b1, b2, b3
    while i < n:
        b0 = data[i]
        if b0 < 0x80:
            i += 1
        elif b0 >= 0xC2 and b0 <= 0xDF:
            if i + 1 >= n:
                return False
            b1 = data[i + 1]
            if (b1 & 0xC0) != 0x80:
                return False
            i += 2
        elif b0 >= 0xE0 and b0 <= 0xEF:
            if i + 2 >= n:
                return False
            b1 = data[i + 1]
            b2 = data[i + 2]
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80:
                return False
            if b0 == 0xE0 and b1 < 0xA0:
                return False
            if b0 == 0xED and b1 >= 0xA0:
                return False  # UTF-16 surrogates
            i += 3
        elif b0 >= 0xF0 and b0 <= 0xF4:
            if i + 3 >= n:
                return False
            b1 = data[i + 1]
            b2 = data[i + 2]
            b3 = data[i + 3]
            if (
                (b1 & 0xC0) != 0x80
                or (b2 & 0xC0) != 0x80
                or (b3 & 0xC0) != 0x80
            ):
                return False
            if b0 == 0xF0 and b1 < 0x90:
                return False
            if b0 == 0xF4 and b1 >= 0x90:
                return False
            i += 4
        else:
            return False
    return True


cdef struct _Slice:
    const unsigned char* ptr
    size_t length


cdef inline _Slice _strip(_Slice s) noexcept nogil:
    while s.length > 0 and _is_space(s.ptr[0]):
        s.ptr += 1
        s.length -= 1
    while s.length > 0 and _is_space(s.ptr[s.length - 1]):
        s.length -= 1
    return s


cdef inline _Slice _next_line(
    const unsigned char* data, size_t end, size_t* pos
) noexcept nogil:
    cdef const unsigned char* base = data + pos[0]
    cdef size_t rem = end - pos[0]
    cdef const unsigned char* nl = <const unsigned char*>memchr(base, 10, rem)
    cdef size_t scan = <size_t>(nl - base) if nl != NULL else rem
    cdef const unsigned char* cr = <const unsigned char*>memchr(base, 13, scan)
    cdef size_t line_len
    cdef _Slice out
    if cr != NULL:
        line_len = <size_t>(cr - base)
        pos[0] += line_len + 1
        if pos[0] < end and data[pos[0]] == 10:
            pos[0] += 1
        out.ptr = base
        out.length = line_len
        return out
    pos[0] += (scan + 1) if nl != NULL else rem
    out.ptr = base
    out.length = scan
    return out


cdef inline Py_ssize_t _find_pair(
    const unsigned char* s, size_t n, unsigned char c0, unsigned char c1
) noexcept nogil:
    cdef size_t i = 0
    cdef const unsigned char* hit
    if n < 2:
        return -1
    while i + 1 < n:
        hit = <const unsigned char*>memchr(s + i, c0, n - i - 1)
        if hit == NULL:
            return -1
        i = <size_t>(hit - s)
        if s[i + 1] == c1:
            return <Py_ssize_t>i
        i += 1
    return -1


cdef struct _ScratchBuf:
    unsigned char* data
    size_t cap


cdef inline bint _scratch_ensure(_ScratchBuf* sb, size_t need) noexcept nogil:
    cdef size_t new_cap
    cdef unsigned char* grown
    if need <= sb.cap:
        return True
    new_cap = sb.cap * 2 if sb.cap >= 256 else 256
    while new_cap < need:
        new_cap *= 2
    grown = <unsigned char*>realloc(sb.data, new_cap)
    if grown == NULL:
        return False
    sb.data = grown
    sb.cap = new_cap
    return True


cdef _Slice _code_of(
    _Slice raw, bint* in_block, _ScratchBuf* scratch, int* err
) noexcept nogil:
    """Strips comments and whitespace from one line, matching syntax.cpp."""
    cdef _Slice out
    cdef const unsigned char* s
    cdef size_t n, before_len, after_start, after_len, new_len
    cdef Py_ssize_t close_idx, open_idx, slash_idx
    cdef const unsigned char* hash_hit
    if (
        not in_block[0]
        and memchr(raw.ptr, 47, raw.length) == NULL
        and memchr(raw.ptr, 35, raw.length) == NULL
    ):
        return _strip(raw)

    raw = _strip(raw)
    if not _scratch_ensure(scratch, raw.length + 4):
        err[0] = _ERR_OOM
        out.ptr = NULL
        out.length = 0
        return out
    if raw.length > 0:
        memcpy(scratch.data, raw.ptr, raw.length)
    s = scratch.data
    n = raw.length

    if in_block[0]:
        close_idx = _find_pair(s, n, 42, 47)  # "*/"
        if close_idx < 0:
            out.ptr = scratch.data
            out.length = 0
            return out
        out.ptr = s + close_idx + 2
        out.length = n - (<size_t>close_idx + 2)
        out = _strip(out)
        if out.length > 0:
            # Copy down inside scratch (use loop or temp offset safely).
            for after_start in range(out.length):
                scratch.data[after_start] = out.ptr[after_start]
        s = scratch.data
        n = out.length
        in_block[0] = False

    open_idx = _find_pair(s, n, 47, 42)  # "/*"
    if open_idx >= 0:
        before_len = <size_t>open_idx
        after_start = <size_t>open_idx + 2
        after_len = n - after_start
        close_idx = _find_pair(s + after_start, after_len, 42, 47)
        if close_idx >= 0:
            # before + " " + after[close+2:]
            scratch.data[before_len] = 32  # ' '
            after_start = after_start + <size_t>close_idx + 2
            after_len = n - after_start
            for new_len in range(after_len):
                scratch.data[before_len + 1 + new_len] = s[after_start + new_len]
            n = before_len + 1 + after_len
            out.ptr = scratch.data
            out.length = n
            out = _strip(out)
            s = out.ptr
            n = out.length
        else:
            out.ptr = s
            out.length = before_len
            out = _strip(out)
            s = out.ptr
            n = out.length
            in_block[0] = True

    slash_idx = _find_pair(s, n, 47, 47)  # "//"
    if slash_idx >= 0:
        out.ptr = s
        out.length = <size_t>slash_idx
        out = _strip(out)
        s = out.ptr
        n = out.length

    hash_hit = <const unsigned char*>memchr(s, 35, n)  # "#"
    if hash_hit != NULL:
        out.ptr = s
        out.length = <size_t>(hash_hit - s)
        out = _strip(out)
        s = out.ptr
        n = out.length

    out.ptr = s
    out.length = n
    return out


cdef inline bint _parse_u64(
    const unsigned char* s, size_t n, size_t* idx, uint64_t* val, int* err
) noexcept nogil:
    cdef size_t i = idx[0]
    cdef uint64_t acc = 0, d
    if i >= n or not _is_digit(s[i]):
        return False
    while i < n and _is_digit(s[i]):
        d = <uint64_t>(s[i] - 48)
        if acc > (_U64_MAX - d) // 10:
            err[0] = _ERR_U64
            return False
        acc = acc * 10 + d
        i += 1
    idx[0] = i
    val[0] = acc
    return True


cdef inline bint _skip_space_req(
    const unsigned char* s, size_t n, size_t* idx
) noexcept nogil:
    cdef size_t i = idx[0]
    if i >= n or not _is_space(s[i]):
        return False
    while i < n and _is_space(s[i]):
        i += 1
    idx[0] = i
    return True


cdef inline bint _match_word_ci(
    const unsigned char* s,
    size_t n,
    size_t* idx,
    const char* word,
    size_t wlen,
) noexcept nogil:
    cdef size_t i = idx[0], k
    if n - i < wlen:
        return False
    for k in range(wlen):
        if _lower(s[i + k]) != <unsigned char>word[k]:
            return False
    idx[0] = i + wlen
    return True


cdef inline bint _parse_option(
    const unsigned char* s,
    size_t n,
    size_t* idx,
    const char* word,
    size_t wlen,
    uint64_t* out_val,
    int* err,
) noexcept nogil:
    cdef size_t saved = idx[0]
    if (
        _skip_space_req(s, n, idx)
        and _match_word_ci(s, n, idx, word, wlen)
        and _skip_space_req(s, n, idx)
        and _parse_u64(s, n, idx, out_val, err)
    ):
        return True
    if err[0] != _ERR_NONE:
        return False
    idx[0] = saved
    return False


cdef inline bint _parse_rank_header(
    _Slice code, uint64_t* rank_out, int* err
) noexcept nogil:
    cdef size_t idx = 4
    cdef uint64_t val = 0
    if code.length < 6 or memcmp(code.ptr, b"rank", 4) != 0:
        return False
    if not _skip_space_req(code.ptr, code.length, &idx):
        return False
    if not _parse_u64(code.ptr, code.length, &idx, &val, err):
        return False
    rank_out[0] = val
    return True


cdef inline bint _parse_dependency(
    _Slice code, _Slice* dst_out, _Slice* src_out, bint* irequires_out
) noexcept nogil:
    cdef _Slice words[3]
    cdef size_t count = 0, i = 0, begin
    while i < code.length:
        while i < code.length and _is_space(code.ptr[i]):
            i += 1
        if i >= code.length:
            break
        begin = i
        while i < code.length and not _is_space(code.ptr[i]):
            i += 1
        if count == 3:
            return False
        words[count].ptr = code.ptr + begin
        words[count].length = i - begin
        count += 1
    if count != 3:
        return False
    if words[1].length == 8 and memcmp(words[1].ptr, b"requires", 8) == 0:
        dst_out[0] = words[0]
        src_out[0] = words[2]
        irequires_out[0] = False
        return True
    if words[1].length == 9 and memcmp(words[1].ptr, b"irequires", 9) == 0:
        dst_out[0] = words[0]
        src_out[0] = words[2]
        irequires_out[0] = True
        return True
    return False


cdef struct _GoalOp:
    uint8_t kind  # 0 compute, 1 send, 2 recv
    _Slice label
    uint64_t value
    uint64_t peer
    uint64_t tag
    uint64_t cpu
    uint64_t nic


cdef bint _parse_op(_Slice code, _GoalOp* op, int* err) noexcept nogil:
    cdef const unsigned char* s = code.ptr
    cdef size_t n = code.length
    cdef size_t at = 0, idx = 0
    cdef _Slice label
    cdef bint is_send = False
    cdef uint64_t size = 0, mult = 1, peer = 0, tag = 0, cpu = 0, nic = 0, dur = 0
    cdef unsigned char u0, u1

    label.ptr = NULL
    label.length = 0
    while at < n and s[at] != 58 and not _is_space(s[at]):  # ':'
        at += 1
    if at > 0 and at < n and s[at] == 58:
        label.ptr = s
        label.length = at
        idx = at + 1
        while idx < n and _is_space(s[idx]):
            idx += 1

    if _match_word_ci(s, n, &idx, "send", 4):
        is_send = True
    elif _match_word_ci(s, n, &idx, "recv", 4):
        is_send = False
    elif _match_word_ci(s, n, &idx, "calc", 4):
        if not _skip_space_req(s, n, &idx):
            return False
        if not _parse_u64(s, n, &idx, &dur, err):
            return False
        _parse_option(s, n, &idx, "cpu", 3, &cpu, err)
        if err[0] != _ERR_NONE:
            return False
        _parse_option(s, n, &idx, "nic", 3, &nic, err)
        if err[0] != _ERR_NONE:
            return False
        if idx != n:
            return False
        op.kind = 0
        op.label = label
        op.value = dur
        op.peer = 0
        op.tag = 0
        op.cpu = cpu
        op.nic = nic
        return True
    else:
        return False

    if not _skip_space_req(s, n, &idx):
        return False
    if not _parse_u64(s, n, &idx, &size, err):
        return False
    if idx < n:
        u0 = _lower(s[idx])
        if u0 == 98:  # 'b'
            idx += 1
        elif idx + 1 < n and _lower(s[idx + 1]) == 98 and (
            u0 == 107 or u0 == 109 or u0 == 103 or u0 == 116
        ):
            # k, m, g, t (tb counts as 1 per GOAL reader spec)
            if u0 == 107:
                mult = 1024ULL
            elif u0 == 109:
                mult = 1024ULL * 1024ULL
            elif u0 == 103:
                mult = 1024ULL * 1024ULL * 1024ULL
            else:
                mult = 1ULL
            idx += 2

    if not _skip_space_req(s, n, &idx):
        return False
    if is_send:
        if not _match_word_ci(s, n, &idx, "to", 2):
            return False
    else:
        if not _match_word_ci(s, n, &idx, "from", 4):
            return False
    if not _skip_space_req(s, n, &idx):
        return False
    if not _parse_u64(s, n, &idx, &peer, err):
        return False
    _parse_option(s, n, &idx, "tag", 3, &tag, err)
    if err[0] != _ERR_NONE:
        return False
    _parse_option(s, n, &idx, "cpu", 3, &cpu, err)
    if err[0] != _ERR_NONE:
        return False
    _parse_option(s, n, &idx, "nic", 3, &nic, err)
    if err[0] != _ERR_NONE:
        return False
    if idx != n:
        return False
    if mult != 1 and size > _U64_MAX // mult:
        err[0] = _ERR_U64
        return False
    op.kind = 1 if is_send else 2
    op.label = label
    op.value = size * mult
    op.peer = peer
    op.tag = tag
    op.cpu = cpu
    op.nic = nic
    return True


# ---------------------------------------------------------------------------
# Fast C open-addressing label hash table backed by a linear byte arena.

cdef struct _LabelSlot:
    size_t offset
    size_t length
    uint64_t h
    uint64_t node_id
    uint8_t used


cdef struct _LabelMap:
    _LabelSlot* slots
    size_t cap
    size_t count
    unsigned char* arena
    size_t arena_len
    size_t arena_cap


cdef inline uint64_t _fnv1a(const unsigned char* data, size_t n) noexcept nogil:
    cdef uint64_t h = 14695981039346656037ULL
    cdef size_t i
    for i in range(n):
        h ^= data[i]
        h *= 1099511628211ULL
    return h


cdef bint _lmap_init(_LabelMap* m) noexcept nogil:
    m.cap = 256
    m.count = 0
    m.slots = <_LabelSlot*>calloc(m.cap, sizeof(_LabelSlot))
    m.arena_cap = 4096
    m.arena_len = 0
    m.arena = <unsigned char*>malloc(m.arena_cap)
    return m.slots != NULL and m.arena != NULL


cdef void _lmap_clear(_LabelMap* m) noexcept nogil:
    if m.count > 0:
        memset(m.slots, 0, m.cap * sizeof(_LabelSlot))
        m.count = 0
        m.arena_len = 0


cdef void _lmap_free(_LabelMap* m) noexcept nogil:
    free(m.slots)
    free(m.arena)
    m.slots = NULL
    m.arena = NULL


cdef bint _lmap_grow(_LabelMap* m) noexcept nogil:
    cdef size_t new_cap = m.cap * 2
    cdef _LabelSlot* new_slots = <_LabelSlot*>calloc(new_cap, sizeof(_LabelSlot))
    if new_slots == NULL:
        return False
    cdef size_t mask = new_cap - 1, i, pos
    for i in range(m.cap):
        if m.slots[i].used:
            pos = <size_t>(m.slots[i].h & mask)
            while new_slots[pos].used:
                pos = (pos + 1) & mask
            new_slots[pos] = m.slots[i]
    free(m.slots)
    m.slots = new_slots
    m.cap = new_cap
    return True


cdef bint _lmap_put(
    _LabelMap* m, const unsigned char* key, size_t klen, uint64_t node_id
) noexcept nogil:
    cdef uint64_t h = _fnv1a(key, klen)
    cdef size_t mask, pos, new_acap
    cdef unsigned char* grown
    if (m.count + 1) * 2 >= m.cap:
        if not _lmap_grow(m):
            return False
    mask = m.cap - 1
    pos = <size_t>(h & mask)
    while m.slots[pos].used:
        if (
            m.slots[pos].h == h
            and m.slots[pos].length == klen
            and memcmp(m.arena + m.slots[pos].offset, key, klen) == 0
        ):
            m.slots[pos].node_id = node_id
            return True
        pos = (pos + 1) & mask
    if m.arena_len + klen > m.arena_cap:
        new_acap = m.arena_cap * 2
        while new_acap < m.arena_len + klen:
            new_acap *= 2
        grown = <unsigned char*>realloc(m.arena, new_acap)
        if grown == NULL:
            return False
        m.arena = grown
        m.arena_cap = new_acap
    memcpy(m.arena + m.arena_len, key, klen)
    m.slots[pos].offset = m.arena_len
    m.slots[pos].length = klen
    m.slots[pos].h = h
    m.slots[pos].node_id = node_id
    m.slots[pos].used = 1
    m.arena_len += klen
    m.count += 1
    return True


cdef inline bint _lmap_get(
    const _LabelMap* m,
    const unsigned char* key,
    size_t klen,
    uint64_t* out_id,
) noexcept nogil:
    if m.count == 0:
        return False
    cdef uint64_t h = _fnv1a(key, klen)
    cdef size_t mask = m.cap - 1
    cdef size_t pos = <size_t>(h & mask)
    while m.slots[pos].used:
        if (
            m.slots[pos].h == h
            and m.slots[pos].length == klen
            and memcmp(m.arena + m.slots[pos].offset, key, klen) == 0
        ):
            out_id[0] = m.slots[pos].node_id
            return True
        pos = (pos + 1) & mask
    return False


# ---------------------------------------------------------------------------
# Public Cython API: find_rank_splits and parse_piece (both nogil!).

def find_rank_splits(
    const unsigned char[::1] data,
    uint64_t chunk_bytes,
) -> list[tuple[int, int]]:
    """Finds byte offset spans cut at rank headers outside block comments."""
    cdef size_t size = <size_t>data.shape[0]
    if size == 0:
        return []
    cdef const unsigned char* text = &data[0]
    cdef size_t pos = 0, piece_begin = 0, line_begin
    cdef bint in_block = False, block_before
    cdef _ScratchBuf scratch
    scratch.data = NULL
    scratch.cap = 0
    cdef _Slice raw, code
    cdef uint64_t header_rank = 0
    cdef int err = _ERR_NONE
    cdef size_t* splits = <size_t*>malloc(64 * sizeof(size_t))
    cdef size_t split_cap = 64, split_len = 0
    cdef size_t* grown
    if splits == NULL:
        raise MemoryError()
    try:
        with nogil:
            while pos < size:
                line_begin = pos
                block_before = in_block
                raw = _next_line(text, size, &pos)
                code = _code_of(raw, &in_block, &scratch, &err)
                if err != _ERR_NONE:
                    break
                if (
                    not block_before
                    and line_begin - piece_begin >= chunk_bytes
                    and _parse_rank_header(code, &header_rank, &err)
                ):
                    if split_len == split_cap:
                        split_cap *= 2
                        grown = <size_t*>realloc(
                            splits, split_cap * sizeof(size_t)
                        )
                        if grown == NULL:
                            err = _ERR_OOM
                            break
                        splits = grown
                    splits[split_len] = line_begin
                    split_len += 1
                    piece_begin = line_begin
                elif err != _ERR_NONE:
                    # Wait: rank header overflow will be reported by parse_piece
                    # if not raised here, or raise immediately.
                    break
        if err == _ERR_OOM:
            raise MemoryError()
        if err == _ERR_U64:
            raise ValueError("number does not fit in 64 bits in GOAL text")
        out: list[tuple[int, int]] = []
        prev = 0
        for i in range(split_len):
            cut = int(splits[i])
            out.append((prev, cut))
            prev = cut
        out.append((prev, int(size)))
        return out
    finally:
        free(scratch.data)
        free(splits)


cdef struct _GoalCols:
    uint32_t* rank
    uint64_t* node_id
    uint64_t* name_end
    uint8_t* op_class
    uint64_t* duration_ns
    uint64_t* size_bytes
    int32_t* src_rank
    int32_t* dst_rank
    uint32_t* message_tag
    uint16_t* cpu
    uint16_t* nic
    size_t n_nodes
    size_t node_cap

    uint8_t* name_bytes
    size_t n_bytes
    size_t byte_cap

    uint32_t* edge_rank
    uint64_t* edge_src
    uint64_t* edge_dst
    uint8_t* edge_kind
    size_t n_edges
    size_t edge_cap


cdef bint _cols_grow_nodes(_GoalCols* c) noexcept nogil:
    cdef size_t new_cap = c.node_cap * 2 if c.node_cap >= 256 else 256
    cdef uint32_t* r = <uint32_t*>realloc(c.rank, new_cap * sizeof(uint32_t))
    cdef uint64_t* nid = <uint64_t*>realloc(c.node_id, new_cap * sizeof(uint64_t))
    cdef uint64_t* ne = <uint64_t*>realloc(c.name_end, new_cap * sizeof(uint64_t))
    cdef uint8_t* oc = <uint8_t*>realloc(c.op_class, new_cap * sizeof(uint8_t))
    cdef uint64_t* dur = <uint64_t*>realloc(c.duration_ns, new_cap * sizeof(uint64_t))
    cdef uint64_t* sb = <uint64_t*>realloc(c.size_bytes, new_cap * sizeof(uint64_t))
    cdef int32_t* sr = <int32_t*>realloc(c.src_rank, new_cap * sizeof(int32_t))
    cdef int32_t* dr = <int32_t*>realloc(c.dst_rank, new_cap * sizeof(int32_t))
    cdef uint32_t* mt = <uint32_t*>realloc(c.message_tag, new_cap * sizeof(uint32_t))
    cdef uint16_t* cpu = <uint16_t*>realloc(c.cpu, new_cap * sizeof(uint16_t))
    cdef uint16_t* nic = <uint16_t*>realloc(c.nic, new_cap * sizeof(uint16_t))
    if r != NULL:
        c.rank = r
    if nid != NULL:
        c.node_id = nid
    if ne != NULL:
        c.name_end = ne
    if oc != NULL:
        c.op_class = oc
    if dur != NULL:
        c.duration_ns = dur
    if sb != NULL:
        c.size_bytes = sb
    if sr != NULL:
        c.src_rank = sr
    if dr != NULL:
        c.dst_rank = dr
    if mt != NULL:
        c.message_tag = mt
    if cpu != NULL:
        c.cpu = cpu
    if nic != NULL:
        c.nic = nic
    if (
        r == NULL
        or nid == NULL
        or ne == NULL
        or oc == NULL
        or dur == NULL
        or sb == NULL
        or sr == NULL
        or dr == NULL
        or mt == NULL
        or cpu == NULL
        or nic == NULL
    ):
        return False
    c.node_cap = new_cap
    return True


cdef bint _cols_grow_bytes(_GoalCols* c, size_t need) noexcept nogil:
    cdef size_t new_cap = c.byte_cap * 2 if c.byte_cap >= 1024 else 1024
    while new_cap < need:
        new_cap *= 2
    cdef uint8_t* grown = <uint8_t*>realloc(c.name_bytes, new_cap)
    if grown == NULL:
        return False
    c.name_bytes = grown
    c.byte_cap = new_cap
    return True


cdef bint _cols_grow_edges(_GoalCols* c) noexcept nogil:
    cdef size_t new_cap = c.edge_cap * 2 if c.edge_cap >= 256 else 256
    cdef uint32_t* er = <uint32_t*>realloc(c.edge_rank, new_cap * sizeof(uint32_t))
    cdef uint64_t* es = <uint64_t*>realloc(c.edge_src, new_cap * sizeof(uint64_t))
    cdef uint64_t* ed = <uint64_t*>realloc(c.edge_dst, new_cap * sizeof(uint64_t))
    cdef uint8_t* ek = <uint8_t*>realloc(c.edge_kind, new_cap * sizeof(uint8_t))
    if er != NULL:
        c.edge_rank = er
    if es != NULL:
        c.edge_src = es
    if ed != NULL:
        c.edge_dst = ed
    if ek != NULL:
        c.edge_kind = ek
    if er == NULL or es == NULL or ed == NULL or ek == NULL:
        return False
    c.edge_cap = new_cap
    return True


cdef void _cols_free(_GoalCols* c) noexcept nogil:
    free(c.rank)
    free(c.node_id)
    free(c.name_end)
    free(c.op_class)
    free(c.duration_ns)
    free(c.size_bytes)
    free(c.src_rank)
    free(c.dst_rank)
    free(c.message_tag)
    free(c.cpu)
    free(c.nic)
    free(c.name_bytes)
    free(c.edge_rank)
    free(c.edge_src)
    free(c.edge_dst)
    free(c.edge_kind)


cdef cnp.ndarray _copy_out(void* ptr, size_t count, int typenum, size_t itemsize):
    cdef cnp.npy_intp dims[1]
    dims[0] = <cnp.npy_intp>count
    arr = cnp.PyArray_EMPTY(1, dims, typenum, 0)
    if count > 0:
        memcpy(cnp.PyArray_DATA(arr), ptr, count * itemsize)
    return arr


def parse_piece(
    const unsigned char[::1] data,
    size_t begin,
    size_t end,
) -> dict[str, cnp.ndarray]:
    """Parses one rank-aligned byte range of a GOAL text schedule without GIL."""
    cdef const unsigned char* text = &data[0] if data.shape[0] > 0 else NULL
    cdef _GoalCols cols
    memset(&cols, 0, sizeof(_GoalCols))
    cdef _LabelMap labels
    memset(&labels, 0, sizeof(_LabelMap))
    cdef _ScratchBuf scratch
    scratch.data = NULL
    scratch.cap = 0

    cdef size_t pos = begin
    cdef bint in_block = False, irequires = False
    cdef uint64_t rank = 0, next_id = 0, header_rank = 0
    cdef uint64_t src_id = 0, dst_id = 0
    cdef _Slice raw, code, dst_lbl, src_lbl
    cdef _GoalOp op
    cdef const unsigned char* name_ptr
    cdef size_t name_len
    cdef int err = _ERR_NONE
    cdef size_t idx

    if not _lmap_init(&labels):
        _lmap_free(&labels)
        raise MemoryError()

    try:
        with nogil:
            if end > begin and not _validate_utf8(text + begin, end - begin):
                err = _ERR_UTF8
            while err == _ERR_NONE and pos < end:
                raw = _next_line(text, end, &pos)
                code = _code_of(raw, &in_block, &scratch, &err)
                if err != _ERR_NONE:
                    break
                if code.length == 0:
                    continue
                if code.length == 1 and code.ptr[0] == 123:  # '{'
                    continue
                if (
                    code.length >= 9
                    and memcmp(code.ptr, b"num_ranks", 9) == 0
                ):
                    continue
                if code.length == 1 and code.ptr[0] == 125:  # '}'
                    _lmap_clear(&labels)
                    continue
                if _parse_rank_header(code, &header_rank, &err):
                    rank = header_rank
                    next_id = 0
                    _lmap_clear(&labels)
                    continue
                if err != _ERR_NONE:
                    break
                if _parse_dependency(code, &dst_lbl, &src_lbl, &irequires):
                    if _lmap_get(&labels, src_lbl.ptr, src_lbl.length, &src_id) and _lmap_get(
                        &labels, dst_lbl.ptr, dst_lbl.length, &dst_id
                    ):
                        if rank > _U32_MAX:
                            err = _ERR_COL32
                            break
                        if cols.n_edges == cols.edge_cap:
                            if not _cols_grow_edges(&cols):
                                err = _ERR_OOM
                                break
                        idx = cols.n_edges
                        cols.edge_rank[idx] = <uint32_t>rank
                        cols.edge_src[idx] = src_id
                        cols.edge_dst[idx] = dst_id
                        cols.edge_kind[idx] = 1 if irequires else 0
                        cols.n_edges += 1
                    continue
                if not _parse_op(code, &op, &err):
                    if err != _ERR_NONE:
                        break
                    continue

                if rank > _U32_MAX or op.tag > _U32_MAX:
                    err = _ERR_COL32
                    break
                if op.cpu > _U16_MAX or op.nic > _U16_MAX:
                    err = _ERR_U16
                    break
                if op.kind != 0 and (rank > _I32_MAX or op.peer > _I32_MAX):
                    err = _ERR_COL32
                    break

                if op.label.length > 0:
                    if not _lmap_put(&labels, op.label.ptr, op.label.length, next_id):
                        err = _ERR_OOM
                        break
                    name_ptr = op.label.ptr
                    name_len = op.label.length
                elif op.kind == 1:
                    name_ptr = <const unsigned char*>b"comm_send"
                    name_len = 9
                elif op.kind == 2:
                    name_ptr = <const unsigned char*>b"comm_recv"
                    name_len = 9
                else:
                    name_ptr = <const unsigned char*>b"compute"
                    name_len = 7

                if cols.n_nodes == cols.node_cap:
                    if not _cols_grow_nodes(&cols):
                        err = _ERR_OOM
                        break
                if cols.n_bytes + name_len > cols.byte_cap:
                    if not _cols_grow_bytes(&cols, cols.n_bytes + name_len):
                        err = _ERR_OOM
                        break

                idx = cols.n_nodes
                cols.rank[idx] = <uint32_t>rank
                cols.node_id[idx] = next_id
                next_id += 1
                memcpy(cols.name_bytes + cols.n_bytes, name_ptr, name_len)
                cols.n_bytes += name_len
                cols.name_end[idx] = cols.n_bytes
                cols.op_class[idx] = op.kind
                if op.kind == 0:
                    cols.duration_ns[idx] = op.value
                    cols.size_bytes[idx] = 0
                    cols.src_rank[idx] = -1
                    cols.dst_rank[idx] = -1
                else:
                    cols.duration_ns[idx] = 0
                    cols.size_bytes[idx] = op.value
                    if op.kind == 1:
                        cols.src_rank[idx] = <int32_t>rank
                        cols.dst_rank[idx] = <int32_t>op.peer
                    else:
                        cols.src_rank[idx] = <int32_t>op.peer
                        cols.dst_rank[idx] = <int32_t>rank
                cols.message_tag[idx] = <uint32_t>op.tag
                cols.cpu[idx] = <uint16_t>op.cpu
                cols.nic[idx] = <uint16_t>op.nic
                cols.n_nodes += 1

        if err == _ERR_OOM:
            raise MemoryError()
        if err == _ERR_UTF8:
            raise ValueError("GOAL text is not valid UTF-8")
        if err == _ERR_U64:
            raise ValueError("number does not fit in 64 bits in GOAL text")
        if err == _ERR_COL32:
            raise ValueError(
                "number too large for a 32-bit column in GOAL text"
            )
        if err == _ERR_U16:
            raise ValueError("cpu or nic index too large in GOAL text")

        return {
            "rank": _copy_out(cols.rank, cols.n_nodes, cnp.NPY_UINT32, sizeof(uint32_t)),
            "node_id": _copy_out(cols.node_id, cols.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "name_end": _copy_out(cols.name_end, cols.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "name_bytes": _copy_out(cols.name_bytes, cols.n_bytes, cnp.NPY_UINT8, sizeof(uint8_t)),
            "op_class": _copy_out(cols.op_class, cols.n_nodes, cnp.NPY_UINT8, sizeof(uint8_t)),
            "duration_ns": _copy_out(cols.duration_ns, cols.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "size_bytes": _copy_out(cols.size_bytes, cols.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "src_rank": _copy_out(cols.src_rank, cols.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "dst_rank": _copy_out(cols.dst_rank, cols.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "message_tag": _copy_out(cols.message_tag, cols.n_nodes, cnp.NPY_UINT32, sizeof(uint32_t)),
            "cpu": _copy_out(cols.cpu, cols.n_nodes, cnp.NPY_UINT16, sizeof(uint16_t)),
            "nic": _copy_out(cols.nic, cols.n_nodes, cnp.NPY_UINT16, sizeof(uint16_t)),
            "edge_rank": _copy_out(cols.edge_rank, cols.n_edges, cnp.NPY_UINT32, sizeof(uint32_t)),
            "edge_src": _copy_out(cols.edge_src, cols.n_edges, cnp.NPY_UINT64, sizeof(uint64_t)),
            "edge_dst": _copy_out(cols.edge_dst, cols.n_edges, cnp.NPY_UINT64, sizeof(uint64_t)),
            "edge_kind": _copy_out(cols.edge_kind, cols.n_edges, cnp.NPY_UINT8, sizeof(uint8_t)),
        }
    finally:
        _cols_free(&cols)
        _lmap_free(&labels)
        free(scratch.data)
