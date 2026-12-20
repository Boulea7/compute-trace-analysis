# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Chrome Trace Event JSON chunk parser for Kineto and JAX.

Parses JSON array chunks emitted by ``_json_split.JsonSplitter`` into flat
arrays and interned string pools.
"""

from libc.math cimport fabs, floor, isfinite, NAN, rint
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdio cimport snprintf
from libc.stdlib cimport calloc, free, malloc, realloc, strtod
from libc.string cimport memcmp, memcpy, memmove

import numpy as np

cdef int64_t _I64_MAX = 9223372036854775807
cdef int64_t _I64_MIN = -9223372036854775807 - 1
cdef uint64_t _U64_I64_MAX = 9223372036854775807
cdef uint64_t _U64_I64_MIN_ABS = <uint64_t>9223372036854775808

# Error codes returned by nogil parsers.
cdef int _OK = 0
cdef int _ERR_JSON = 1
cdef int _ERR_TIME_TYPE = 2
cdef int _ERR_TIME_RANGE = 3
cdef int _ERR_OOM = 4


# ---------------------------------------------------------------------------
# Growable C vectors and string/tag pools.

cdef struct _ByteBuf:
    uint8_t* data
    size_t length
    size_t cap


cdef inline int _bb_reserve(_ByteBuf* b, size_t extra) noexcept nogil:
    cdef size_t need = b.length + extra
    cdef size_t ncap
    cdef uint8_t* p
    if need <= b.cap:
        return 0
    ncap = b.cap * 2 if b.cap >= 64 else 128
    while ncap < need:
        ncap *= 2
    p = <uint8_t*>realloc(b.data, ncap)
    if p == NULL:
        return -1
    b.data = p
    b.cap = ncap
    return 0


cdef inline int _bb_append(_ByteBuf* b, const uint8_t* src, size_t n) noexcept nogil:
    if n == 0:
        return 0
    if _bb_reserve(b, n) != 0:
        return -1
    memcpy(b.data + b.length, src, n)
    b.length += n
    return 0


cdef inline int _bb_push(_ByteBuf* b, uint8_t c) noexcept nogil:
    if b.length >= b.cap:
        if _bb_reserve(b, 1) != 0:
            return -1
    b.data[b.length] = c
    b.length += 1
    return 0


cdef inline void _bb_free(_ByteBuf* b) noexcept nogil:
    if b.data != NULL:
        free(b.data)
        b.data = NULL
    b.length = 0
    b.cap = 0


cdef struct _I8Vec:
    int8_t* data
    size_t length
    size_t cap


cdef inline int _i8_push(_I8Vec* v, int8_t val) noexcept nogil:
    cdef size_t ncap
    cdef int8_t* p
    if v.length >= v.cap:
        ncap = v.cap * 2 if v.cap >= 64 else 128
        p = <int8_t*>realloc(v.data, ncap * sizeof(int8_t))
        if p == NULL:
            return -1
        v.data = p
        v.cap = ncap
    v.data[v.length] = val
    v.length += 1
    return 0


cdef inline void _i8_free(_I8Vec* v) noexcept nogil:
    if v.data != NULL:
        free(v.data)
        v.data = NULL
    v.length = 0
    v.cap = 0


cdef struct _I32Vec:
    int32_t* data
    size_t length
    size_t cap


cdef inline int _i32_push(_I32Vec* v, int32_t val) noexcept nogil:
    cdef size_t ncap
    cdef int32_t* p
    if v.length >= v.cap:
        ncap = v.cap * 2 if v.cap >= 64 else 128
        p = <int32_t*>realloc(v.data, ncap * sizeof(int32_t))
        if p == NULL:
            return -1
        v.data = p
        v.cap = ncap
    v.data[v.length] = val
    v.length += 1
    return 0


cdef inline void _i32_free(_I32Vec* v) noexcept nogil:
    if v.data != NULL:
        free(v.data)
        v.data = NULL
    v.length = 0
    v.cap = 0


cdef struct _I64Vec:
    int64_t* data
    size_t length
    size_t cap


cdef inline int _i64_push(_I64Vec* v, int64_t val) noexcept nogil:
    cdef size_t ncap
    cdef int64_t* p
    if v.length >= v.cap:
        ncap = v.cap * 2 if v.cap >= 64 else 128
        p = <int64_t*>realloc(v.data, ncap * sizeof(int64_t))
        if p == NULL:
            return -1
        v.data = p
        v.cap = ncap
    v.data[v.length] = val
    v.length += 1
    return 0


cdef inline void _i64_free(_I64Vec* v) noexcept nogil:
    if v.data != NULL:
        free(v.data)
        v.data = NULL
    v.length = 0
    v.cap = 0


cdef inline object _i8_to_np(_I8Vec* v):
    arr = np.empty(v.length, dtype=np.int8)
    cdef int8_t[::1] dst = arr
    if v.length > 0:
        memcpy(&dst[0], v.data, v.length * sizeof(int8_t))
    return arr


cdef inline object _i32_to_np(_I32Vec* v):
    arr = np.empty(v.length, dtype=np.int32)
    cdef int32_t[::1] dst = arr
    if v.length > 0:
        memcpy(&dst[0], v.data, v.length * sizeof(int32_t))
    return arr


cdef inline object _i64_to_np(_I64Vec* v):
    arr = np.empty(v.length, dtype=np.int64)
    cdef int64_t[::1] dst = arr
    if v.length > 0:
        memcpy(&dst[0], v.data, v.length * sizeof(int64_t))
    return arr


# Open-addressing UTF-8 string pool with precomputed `is_nccl` flag.
cdef struct _StrPool:
    _ByteBuf arena
    size_t* off
    size_t* slen
    uint8_t* is_nccl
    uint64_t* hashes
    int32_t count
    int32_t cap
    int32_t* table
    size_t table_cap


cdef inline uint64_t _fnv1a(const uint8_t* s, size_t n) noexcept nogil:
    cdef uint64_t h = <uint64_t>14695981039346656037
    cdef size_t i
    for i in range(n):
        h ^= s[i]
        h *= <uint64_t>1099511628211
    return h


cdef inline uint8_t _contains_nccl(const uint8_t* s, size_t n) noexcept nogil:
    cdef size_t i
    if n < 4:
        return 0
    for i in range(n - 3):
        if (s[i] | 32) == 110:  # 'n'
            if (
                (s[i + 1] | 32) == 99  # 'c'
                and (s[i + 2] | 32) == 99  # 'c'
                and (s[i + 3] | 32) == 108  # 'l'
            ):
                return 1
    return 0


cdef int _sp_init(_StrPool* sp, size_t init_cap) noexcept nogil:
    cdef size_t i
    sp.arena.data = NULL
    sp.arena.length = 0
    sp.arena.cap = 0
    sp.count = 0
    sp.cap = <int32_t>init_cap
    sp.off = <size_t*>malloc(init_cap * sizeof(size_t))
    sp.slen = <size_t*>malloc(init_cap * sizeof(size_t))
    sp.is_nccl = <uint8_t*>malloc(init_cap * sizeof(uint8_t))
    sp.hashes = <uint64_t*>malloc(init_cap * sizeof(uint64_t))
    sp.table_cap = init_cap * 2
    sp.table = <int32_t*>malloc(sp.table_cap * sizeof(int32_t))
    if (
        sp.off == NULL
        or sp.slen == NULL
        or sp.is_nccl == NULL
        or sp.hashes == NULL
        or sp.table == NULL
    ):
        return -1
    for i in range(sp.table_cap):
        sp.table[i] = -1
    return 0


cdef void _sp_free(_StrPool* sp) noexcept nogil:
    _bb_free(&sp.arena)
    if sp.off != NULL:
        free(sp.off)
    if sp.slen != NULL:
        free(sp.slen)
    if sp.is_nccl != NULL:
        free(sp.is_nccl)
    if sp.hashes != NULL:
        free(sp.hashes)
    if sp.table != NULL:
        free(sp.table)
    sp.off = NULL
    sp.slen = NULL
    sp.is_nccl = NULL
    sp.hashes = NULL
    sp.table = NULL
    sp.count = 0
    sp.cap = 0
    sp.table_cap = 0


cdef int _sp_rehash(_StrPool* sp, size_t new_tcap) noexcept nogil:
    cdef int32_t* nt = <int32_t*>malloc(new_tcap * sizeof(int32_t))
    cdef size_t mask = new_tcap - 1
    cdef size_t i, slot
    cdef int32_t idx
    if nt == NULL:
        return -1
    for i in range(new_tcap):
        nt[i] = -1
    for idx in range(sp.count):
        slot = <size_t>(sp.hashes[idx] & mask)
        while nt[slot] != -1:
            slot = (slot + 1) & mask
        nt[slot] = idx
    free(sp.table)
    sp.table = nt
    sp.table_cap = new_tcap
    return 0


cdef int32_t _sp_intern(
    _StrPool* sp, const uint8_t* s, size_t n
) noexcept nogil:
    cdef uint64_t h = _fnv1a(s, n)
    cdef size_t mask = sp.table_cap - 1
    cdef size_t slot = <size_t>(h & mask)
    cdef int32_t idx
    cdef int32_t ncap
    cdef size_t* n_off
    cdef size_t* n_slen
    cdef uint8_t* n_nccl
    cdef uint64_t* n_hashes
    while True:
        idx = sp.table[slot]
        if idx == -1:
            break
        if (
            sp.hashes[idx] == h
            and sp.slen[idx] == n
            and (n == 0 or memcmp(sp.arena.data + sp.off[idx], s, n) == 0)
        ):
            return idx
        slot = (slot + 1) & mask

    if <size_t>(sp.count + 1) * 10 >= sp.table_cap * 7:
        if _sp_rehash(sp, sp.table_cap * 2) != 0:
            return -1
        mask = sp.table_cap - 1
        slot = <size_t>(h & mask)
        while sp.table[slot] != -1:
            slot = (slot + 1) & mask

    if sp.count >= sp.cap:
        ncap = sp.cap * 2
        n_off = <size_t*>realloc(sp.off, ncap * sizeof(size_t))
        n_slen = <size_t*>realloc(sp.slen, ncap * sizeof(size_t))
        n_nccl = <uint8_t*>realloc(sp.is_nccl, ncap * sizeof(uint8_t))
        n_hashes = <uint64_t*>realloc(sp.hashes, ncap * sizeof(uint64_t))
        if (
            n_off == NULL
            or n_slen == NULL
            or n_nccl == NULL
            or n_hashes == NULL
        ):
            if n_off != NULL:
                sp.off = n_off
            if n_slen != NULL:
                sp.slen = n_slen
            if n_nccl != NULL:
                sp.is_nccl = n_nccl
            if n_hashes != NULL:
                sp.hashes = n_hashes
            return -1
        sp.off = n_off
        sp.slen = n_slen
        sp.is_nccl = n_nccl
        sp.hashes = n_hashes
        sp.cap = ncap

    idx = sp.count
    sp.off[idx] = sp.arena.length
    sp.slen[idx] = n
    sp.is_nccl[idx] = _contains_nccl(s, n)
    sp.hashes[idx] = h
    if _bb_append(&sp.arena, s, n) != 0:
        return -1
    sp.count += 1
    sp.table[slot] = idx
    return idx


cdef list _sp_to_list(_StrPool* sp):
    cdef list out = []
    cdef int32_t i
    cdef const char* base = <const char*>sp.arena.data
    for i in range(sp.count):
        if sp.slen[i] == 0:
            out.append("")
        else:
            out.append(base[sp.off[i] : sp.off[i] + sp.slen[i]].decode("utf-8"))
    return out


# Tag representation for pid/tid:
# kind=0: none/bool (ival=0)
# kind=1: int64 (ival=int64)
# kind=2: string (sidx into tag StrPool)
# kind=3: big integer >64-bit (sidx into tag StrPool holding ASCII digits)
cdef struct _Tag:
    int8_t kind
    int64_t ival
    int32_t sidx


cdef struct _ThreadKey:
    _Tag pid
    _Tag tid


cdef struct _ThreadPool:
    _ThreadKey* keys
    uint64_t* hashes
    int32_t count
    int32_t cap
    int32_t* table
    size_t table_cap


cdef inline uint64_t _hash_thread(_ThreadKey* k) noexcept nogil:
    cdef uint64_t h = <uint64_t>14695981039346656037
    h = (h ^ <uint64_t>(<uint8_t>k.pid.kind)) * <uint64_t>1099511628211
    h = (h ^ <uint64_t>k.pid.ival) * <uint64_t>1099511628211
    h = (h ^ <uint64_t>(<uint32_t>k.pid.sidx)) * <uint64_t>1099511628211
    h = (h ^ <uint64_t>(<uint8_t>k.tid.kind)) * <uint64_t>1099511628211
    h = (h ^ <uint64_t>k.tid.ival) * <uint64_t>1099511628211
    h = (h ^ <uint64_t>(<uint32_t>k.tid.sidx)) * <uint64_t>1099511628211
    return h


cdef inline bint _thread_eq(_ThreadKey* a, _ThreadKey* b) noexcept nogil:
    return (
        a.pid.kind == b.pid.kind
        and a.pid.ival == b.pid.ival
        and a.pid.sidx == b.pid.sidx
        and a.tid.kind == b.tid.kind
        and a.tid.ival == b.tid.ival
        and a.tid.sidx == b.tid.sidx
    )


cdef int _tp_init(_ThreadPool* tp, size_t init_cap) noexcept nogil:
    cdef size_t i
    tp.count = 0
    tp.cap = <int32_t>init_cap
    tp.keys = <_ThreadKey*>malloc(init_cap * sizeof(_ThreadKey))
    tp.hashes = <uint64_t*>malloc(init_cap * sizeof(uint64_t))
    tp.table_cap = init_cap * 2
    tp.table = <int32_t*>malloc(tp.table_cap * sizeof(int32_t))
    if tp.keys == NULL or tp.hashes == NULL or tp.table == NULL:
        return -1
    for i in range(tp.table_cap):
        tp.table[i] = -1
    return 0


cdef void _tp_free(_ThreadPool* tp) noexcept nogil:
    if tp.keys != NULL:
        free(tp.keys)
    if tp.hashes != NULL:
        free(tp.hashes)
    if tp.table != NULL:
        free(tp.table)
    tp.keys = NULL
    tp.hashes = NULL
    tp.table = NULL
    tp.count = 0


cdef int _tp_rehash(_ThreadPool* tp, size_t new_tcap) noexcept nogil:
    cdef int32_t* nt = <int32_t*>malloc(new_tcap * sizeof(int32_t))
    cdef size_t mask = new_tcap - 1
    cdef size_t i, slot
    cdef int32_t idx
    if nt == NULL:
        return -1
    for i in range(new_tcap):
        nt[i] = -1
    for idx in range(tp.count):
        slot = <size_t>(tp.hashes[idx] & mask)
        while nt[slot] != -1:
            slot = (slot + 1) & mask
        nt[slot] = idx
    free(tp.table)
    tp.table = nt
    tp.table_cap = new_tcap
    return 0


cdef int32_t _tp_intern(_ThreadPool* tp, _ThreadKey key) noexcept nogil:
    cdef uint64_t h = _hash_thread(&key)
    cdef size_t mask = tp.table_cap - 1
    cdef size_t slot = <size_t>(h & mask)
    cdef int32_t idx, ncap
    cdef _ThreadKey* n_keys
    cdef uint64_t* n_hashes
    while True:
        idx = tp.table[slot]
        if idx == -1:
            break
        if tp.hashes[idx] == h and _thread_eq(&tp.keys[idx], &key):
            return idx
        slot = (slot + 1) & mask

    if <size_t>(tp.count + 1) * 10 >= tp.table_cap * 7:
        if _tp_rehash(tp, tp.table_cap * 2) != 0:
            return -1
        mask = tp.table_cap - 1
        slot = <size_t>(h & mask)
        while tp.table[slot] != -1:
            slot = (slot + 1) & mask

    if tp.count >= tp.cap:
        ncap = tp.cap * 2
        n_keys = <_ThreadKey*>realloc(tp.keys, ncap * sizeof(_ThreadKey))
        n_hashes = <uint64_t*>realloc(tp.hashes, ncap * sizeof(uint64_t))
        if n_keys == NULL or n_hashes == NULL:
            if n_keys != NULL:
                tp.keys = n_keys
            if n_hashes != NULL:
                tp.hashes = n_hashes
            return -1
        tp.keys = n_keys
        tp.hashes = n_hashes
        tp.cap = ncap

    idx = tp.count
    tp.keys[idx] = key
    tp.hashes[idx] = h
    tp.count += 1
    tp.table[slot] = idx
    return idx


cdef object _tag_to_py(_Tag* t, list tag_strs):
    if t.kind == 0:
        return (0, 0)
    if t.kind == 1:
        return (1, int(t.ival))
    if t.kind == 3:
        return (1, int(tag_strs[t.sidx], 10))
    return (2, tag_strs[t.sidx])


# ---------------------------------------------------------------------------
# Strict RFC 8259 JSON lexer (`nogil`).

cdef struct _Slice:
    const uint8_t* ptr
    size_t length


cdef struct _NumVal:
    int8_t is_int  # 1 if exact int64, 2 if big int (>64-bit), 0 if float
    int64_t ival
    double dval
    _Slice raw


cdef struct _Parser:
    const uint8_t* data
    size_t pos
    size_t size
    _ByteBuf scratch
    int err


cdef inline void _skip_ws(_Parser* p) noexcept nogil:
    cdef const uint8_t* d = p.data
    cdef size_t pos = p.pos
    cdef size_t sz = p.size
    cdef uint8_t c
    while pos < sz:
        c = d[pos]
        if c == 32 or c == 9 or c == 10 or c == 13:
            pos += 1
        else:
            break
    p.pos = pos


cdef inline int _hex_val(uint8_t c) noexcept nogil:
    if 48 <= c <= 57:
        return c - 48
    if 65 <= c <= 70:
        return c - 55
    if 97 <= c <= 102:
        return c - 87
    return -1


cdef inline int _parse_hex4(const uint8_t* s) noexcept nogil:
    cdef int h0 = _hex_val(s[0])
    cdef int h1 = _hex_val(s[1])
    cdef int h2 = _hex_val(s[2])
    cdef int h3 = _hex_val(s[3])
    if (h0 | h1 | h2 | h3) < 0:
        return -1
    return (h0 << 12) | (h1 << 8) | (h2 << 4) | h3


cdef inline int _emit_utf8(_ByteBuf* b, uint32_t cp) noexcept nogil:
    cdef uint8_t buf[4]
    if cp < 0x80:
        buf[0] = <uint8_t>cp
        return _bb_append(b, buf, 1)
    elif cp < 0x800:
        buf[0] = <uint8_t>(0xC0 | (cp >> 6))
        buf[1] = <uint8_t>(0x80 | (cp & 0x3F))
        return _bb_append(b, buf, 2)
    elif cp < 0x10000:
        buf[0] = <uint8_t>(0xE0 | (cp >> 12))
        buf[1] = <uint8_t>(0x80 | ((cp >> 6) & 0x3F))
        buf[2] = <uint8_t>(0x80 | (cp & 0x3F))
        return _bb_append(b, buf, 3)
    else:
        buf[0] = <uint8_t>(0xF0 | (cp >> 18))
        buf[1] = <uint8_t>(0x80 | ((cp >> 12) & 0x3F))
        buf[2] = <uint8_t>(0x80 | ((cp >> 6) & 0x3F))
        buf[3] = <uint8_t>(0x80 | (cp & 0x3F))
        return _bb_append(b, buf, 4)


cdef inline int _validate_utf8_byte(
    const uint8_t* d, size_t* pos_ptr, size_t sz
) noexcept nogil:
    """Validates one non-ASCII UTF-8 sequence starting at *pos_ptr."""
    cdef size_t pos = pos_ptr[0]
    cdef uint8_t b0 = d[pos]
    cdef uint8_t b1, b2, b3
    if 0xC2 <= b0 <= 0xDF:
        if pos + 1 >= sz:
            return -1
        b1 = d[pos + 1]
        if (b1 & 0xC0) != 0x80:
            return -1
        pos_ptr[0] = pos + 2
        return 0
    elif b0 == 0xE0:
        if pos + 2 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        if not (0xA0 <= b1 <= 0xBF) or (b2 & 0xC0) != 0x80:
            return -1
        pos_ptr[0] = pos + 3
        return 0
    elif (0xE1 <= b0 <= 0xEC) or (0xEE <= b0 <= 0xEF):
        if pos + 2 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80:
            return -1
        pos_ptr[0] = pos + 3
        return 0
    elif b0 == 0xED:
        if pos + 2 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        if not (0x80 <= b1 <= 0x9F) or (b2 & 0xC0) != 0x80:
            return -1
        pos_ptr[0] = pos + 3
        return 0
    elif b0 == 0xF0:
        if pos + 3 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        b3 = d[pos + 3]
        if (
            not (0x90 <= b1 <= 0xBF)
            or (b2 & 0xC0) != 0x80
            or (b3 & 0xC0) != 0x80
        ):
            return -1
        pos_ptr[0] = pos + 4
        return 0
    elif 0xF1 <= b0 <= 0xF3:
        if pos + 3 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        b3 = d[pos + 3]
        if (
            (b1 & 0xC0) != 0x80
            or (b2 & 0xC0) != 0x80
            or (b3 & 0xC0) != 0x80
        ):
            return -1
        pos_ptr[0] = pos + 4
        return 0
    elif b0 == 0xF4:
        if pos + 3 >= sz:
            return -1
        b1 = d[pos + 1]
        b2 = d[pos + 2]
        b3 = d[pos + 3]
        if (
            not (0x80 <= b1 <= 0x8F)
            or (b2 & 0xC0) != 0x80
            or (b3 & 0xC0) != 0x80
        ):
            return -1
        pos_ptr[0] = pos + 4
        return 0
    return -1


cdef int _parse_string(_Parser* p, _Slice* out, _ByteBuf* dst_buf) noexcept nogil:
    """Parses a JSON string. Zero-copy when unescaped; writes to dst_buf if escaped."""
    cdef const uint8_t* d = p.data
    cdef size_t sz = p.size
    cdef size_t pos = p.pos
    cdef size_t start, seg_start, u_pos
    cdef uint8_t c, esc
    cdef int hi, lo
    cdef uint32_t cp

    if pos >= sz or d[pos] != 34:  # '"'
        p.err = _ERR_JSON
        return -1
    pos += 1
    start = pos

    # Fast unescaped path.
    while pos < sz:
        c = d[pos]
        if c == 34:  # '"'
            out.ptr = d + start
            out.length = pos - start
            p.pos = pos + 1
            return 0
        if c == 92:  # '\\'
            break
        if c < 0x20:
            p.err = _ERR_JSON
            return -1
        if c < 0x80:
            pos += 1
        else:
            u_pos = pos
            if _validate_utf8_byte(d, &u_pos, sz) != 0:
                p.err = _ERR_JSON
                return -1
            pos = u_pos
    else:
        p.err = _ERR_JSON
        return -1

    # Escaped path: copy prefix into dst_buf and decode remaining escapes.
    dst_buf.length = 0
    if _bb_append(dst_buf, d + start, pos - start) != 0:
        p.err = _ERR_OOM
        return -1

    while pos < sz:
        c = d[pos]
        if c == 34:  # '"'
            out.ptr = dst_buf.data
            out.length = dst_buf.length
            p.pos = pos + 1
            return 0
        if c == 92:  # '\\'
            pos += 1
            if pos >= sz:
                p.err = _ERR_JSON
                return -1
            esc = d[pos]
            pos += 1
            if esc == 34 or esc == 92 or esc == 47:  # '"', '\\', '/'
                if _bb_push(dst_buf, esc) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 98:  # 'b'
                if _bb_push(dst_buf, 8) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 102:  # 'f'
                if _bb_push(dst_buf, 12) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 110:  # 'n'
                if _bb_push(dst_buf, 10) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 114:  # 'r'
                if _bb_push(dst_buf, 13) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 116:  # 't'
                if _bb_push(dst_buf, 9) != 0:
                    p.err = _ERR_OOM
                    return -1
            elif esc == 117:  # 'u'
                if pos + 4 > sz:
                    p.err = _ERR_JSON
                    return -1
                hi = _parse_hex4(d + pos)
                if hi < 0:
                    p.err = _ERR_JSON
                    return -1
                pos += 4
                if 0xD800 <= hi <= 0xDBFF:
                    if (
                        pos + 6 > sz
                        or d[pos] != 92
                        or d[pos + 1] != 117
                    ):
                        p.err = _ERR_JSON
                        return -1
                    lo = _parse_hex4(d + pos + 2)
                    if not (0xDC00 <= lo <= 0xDFFF):
                        p.err = _ERR_JSON
                        return -1
                    pos += 6
                    cp = 0x10000 + ((<uint32_t>(hi - 0xD800)) << 10) + <uint32_t>(lo - 0xDC00)
                elif 0xDC00 <= hi <= 0xDFFF:
                    p.err = _ERR_JSON
                    return -1
                else:
                    cp = <uint32_t>hi
                if _emit_utf8(dst_buf, cp) != 0:
                    p.err = _ERR_OOM
                    return -1
            else:
                p.err = _ERR_JSON
                return -1
        elif c < 0x20:
            p.err = _ERR_JSON
            return -1
        else:
            seg_start = pos
            while pos < sz:
                c = d[pos]
                if c == 34 or c == 92:
                    break
                if c < 0x20:
                    p.err = _ERR_JSON
                    return -1
                if c < 0x80:
                    pos += 1
                else:
                    u_pos = pos
                    if _validate_utf8_byte(d, &u_pos, sz) != 0:
                        p.err = _ERR_JSON
                        return -1
                    pos = u_pos
            if _bb_append(dst_buf, d + seg_start, pos - seg_start) != 0:
                p.err = _ERR_OOM
                return -1

    p.err = _ERR_JSON
    return -1


cdef int _parse_number(_Parser* p, _NumVal* out) noexcept nogil:
    """Validates and parses a JSON number into int64 (or big int) + double."""
    cdef const uint8_t* d = p.data
    cdef size_t sz = p.size
    cdef size_t start = p.pos
    cdef size_t pos = start
    cdef bint neg = False
    cdef bint is_float = False
    cdef bint overflow = False
    cdef uint64_t acc = 0
    cdef uint64_t limit
    cdef uint8_t c
    cdef size_t nlen
    cdef char stack_buf[64]
    cdef char* cbuf
    cdef char* endptr

    if pos < sz and d[pos] == 45:  # '-'
        neg = True
        pos += 1
    if pos >= sz:
        p.err = _ERR_JSON
        return -1

    limit = _U64_I64_MIN_ABS if neg else _U64_I64_MAX
    c = d[pos]
    if c == 48:  # '0'
        pos += 1
        if pos < sz and 48 <= d[pos] <= 57:
            p.err = _ERR_JSON  # leading zero forbidden in JSON
            return -1
    elif 49 <= c <= 57:  # '1'..'9'
        while pos < sz and 48 <= d[pos] <= 57:
            if not overflow:
                if acc > (limit - <uint64_t>(d[pos] - 48)) // 10:
                    overflow = True
                else:
                    acc = acc * 10 + <uint64_t>(d[pos] - 48)
            pos += 1
    else:
        p.err = _ERR_JSON
        return -1

    if pos < sz and d[pos] == 46:  # '.'
        is_float = True
        pos += 1
        if pos >= sz or not (48 <= d[pos] <= 57):
            p.err = _ERR_JSON
            return -1
        while pos < sz and 48 <= d[pos] <= 57:
            pos += 1

    if pos < sz and (d[pos] == 101 or d[pos] == 69):  # 'e' / 'E'
        is_float = True
        pos += 1
        if pos < sz and (d[pos] == 43 or d[pos] == 45):  # '+' / '-'
            pos += 1
        if pos >= sz or not (48 <= d[pos] <= 57):
            p.err = _ERR_JSON
            return -1
        while pos < sz and 48 <= d[pos] <= 57:
            pos += 1

    p.pos = pos
    nlen = pos - start
    out.raw.ptr = d + start
    out.raw.length = nlen

    if not is_float and not overflow:
        out.is_int = 1
        if neg:
            if acc == _U64_I64_MIN_ABS:
                out.ival = _I64_MIN
            else:
                out.ival = -(<int64_t>acc)
        else:
            out.ival = <int64_t>acc
        out.dval = <double>out.ival
        return 0

    # Parse double via strtod on a null-terminated copy.
    if nlen < 63:
        memcpy(stack_buf, d + start, nlen)
        stack_buf[nlen] = 0
        out.dval = strtod(stack_buf, &endptr)
    else:
        cbuf = <char*>malloc(nlen + 1)
        if cbuf == NULL:
            p.err = _ERR_OOM
            return -1
        memcpy(cbuf, d + start, nlen)
        cbuf[nlen] = 0
        out.dval = strtod(cbuf, &endptr)
        free(cbuf)
    out.is_int = 2 if (not is_float and overflow) else 0
    out.ival = 0
    return 0


cdef int _skip_value(_Parser* p, int depth) noexcept nogil:
    """Skips any valid JSON value while validating syntax."""
    cdef _Slice dummy
    cdef _NumVal num
    cdef uint8_t c
    if depth > 512:
        p.err = _ERR_JSON
        return -1
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 34:  # '"'
        return _parse_string(p, &dummy, &p.scratch)
    if c == 123:  # '{'
        p.pos += 1
        _skip_ws(p)
        if p.pos < p.size and p.data[p.pos] == 125:  # '}'
            p.pos += 1
            return 0
        while True:
            _skip_ws(p)
            if _parse_string(p, &dummy, &p.scratch) != 0:
                return -1
            _skip_ws(p)
            if p.pos >= p.size or p.data[p.pos] != 58:  # ':'
                p.err = _ERR_JSON
                return -1
            p.pos += 1
            if _skip_value(p, depth + 1) != 0:
                return -1
            _skip_ws(p)
            if p.pos >= p.size:
                p.err = _ERR_JSON
                return -1
            if p.data[p.pos] == 44:  # ','
                p.pos += 1
                continue
            if p.data[p.pos] == 125:  # '}'
                p.pos += 1
                return 0
            p.err = _ERR_JSON
            return -1
    if c == 91:  # '['
        p.pos += 1
        _skip_ws(p)
        if p.pos < p.size and p.data[p.pos] == 93:  # ']'
            p.pos += 1
            return 0
        while True:
            if _skip_value(p, depth + 1) != 0:
                return -1
            _skip_ws(p)
            if p.pos >= p.size:
                p.err = _ERR_JSON
                return -1
            if p.data[p.pos] == 44:  # ','
                p.pos += 1
                continue
            if p.data[p.pos] == 93:  # ']'
                p.pos += 1
                return 0
            p.err = _ERR_JSON
            return -1
    if c == 116:  # 'true'
        if p.pos + 4 <= p.size and memcmp(p.data + p.pos, b"true", 4) == 0:
            p.pos += 4
            return 0
        p.err = _ERR_JSON
        return -1
    if c == 102:  # 'false'
        if p.pos + 5 <= p.size and memcmp(p.data + p.pos, b"false", 5) == 0:
            p.pos += 5
            return 0
        p.err = _ERR_JSON
        return -1
    if c == 110:  # 'null'
        if p.pos + 4 <= p.size and memcmp(p.data + p.pos, b"null", 4) == 0:
            p.pos += 4
            return 0
        p.err = _ERR_JSON
        return -1
    if c == 45 or (48 <= c <= 57):
        return _parse_number(p, &num)
    p.err = _ERR_JSON
    return -1


# ---------------------------------------------------------------------------
# Scalar parsing helpers (`nogil`).

cdef inline bint _sl_eq(_Slice s, const char* lit, size_t n) noexcept nogil:
    return s.length == n and (n == 0 or memcmp(s.ptr, lit, n) == 0)


cdef inline bint _sl_eq_lower(_Slice s, const char* lit_lower, size_t n) noexcept nogil:
    cdef size_t i
    cdef uint8_t c
    if s.length != n:
        return False
    for i in range(n):
        c = s.ptr[i]
        if 65 <= c <= 90:
            c += 32
        if c != <uint8_t>lit_lower[i]:
            return False
    return True


cdef inline int _parse_double_slice(_Slice s, double* out) noexcept nogil:
    """Parses a Python-compatible float string (stripped ASCII)."""
    cdef size_t a = 0
    cdef size_t b = s.length
    cdef size_t nlen
    cdef char stack_buf[64]
    cdef char* cbuf
    cdef char* endptr
    while a < b and (
        s.ptr[a] == 32 or s.ptr[a] == 9 or s.ptr[a] == 10 or s.ptr[a] == 13
    ):
        a += 1
    while b > a and (
        s.ptr[b - 1] == 32
        or s.ptr[b - 1] == 9
        or s.ptr[b - 1] == 10
        or s.ptr[b - 1] == 13
    ):
        b -= 1
    nlen = b - a
    if nlen == 0:
        return -1
    if nlen < 63:
        memcpy(stack_buf, s.ptr + a, nlen)
        stack_buf[nlen] = 0
        out[0] = strtod(stack_buf, &endptr)
        if endptr != stack_buf + nlen:
            return -1
        return 0
    cbuf = <char*>malloc(nlen + 1)
    if cbuf == NULL:
        return -2
    memcpy(cbuf, s.ptr + a, nlen)
    cbuf[nlen] = 0
    out[0] = strtod(cbuf, &endptr)
    if endptr != cbuf + nlen:
        free(cbuf)
        return -1
    free(cbuf)
    return 0


cdef inline int64_t _text_as_int_kineto(_Slice s) noexcept nogil:
    """Matches kineto._text_as_int: signed decimal int with len < 40, else 0."""
    cdef size_t a = 0
    cdef size_t b = s.length
    cdef bint neg = False
    cdef uint64_t acc = 0
    cdef uint64_t limit
    cdef uint8_t c
    if s.length == 0 or s.length >= 40:
        return 0
    while a < b and (s.ptr[a] == 32 or s.ptr[a] == 9 or s.ptr[a] == 10 or s.ptr[a] == 13):
        a += 1
    while b > a and (s.ptr[b - 1] == 32 or s.ptr[b - 1] == 9 or s.ptr[b - 1] == 10 or s.ptr[b - 1] == 13):
        b -= 1
    if a >= b:
        return 0
    if s.ptr[a] == 45:  # '-'
        neg = True
        a += 1
    elif s.ptr[a] == 43:  # '+'
        a += 1
    if a >= b:
        return 0
    limit = _U64_I64_MIN_ABS if neg else _U64_I64_MAX
    while a < b:
        c = s.ptr[a]
        if not (48 <= c <= 57):
            return 0
        if acc > (limit - <uint64_t>(c - 48)) // 10:
            return 0
        acc = acc * 10 + <uint64_t>(c - 48)
        a += 1
    if neg:
        if acc == _U64_I64_MIN_ABS:
            return _I64_MIN
        return -(<int64_t>acc)
    return <int64_t>acc


cdef inline int _parse_nonneg_digits(_Slice s, int64_t* out) noexcept nogil:
    cdef size_t i
    cdef uint64_t acc = 0
    cdef uint8_t c
    if s.length == 0:
        return 0
    for i in range(s.length):
        c = s.ptr[i]
        if not (48 <= c <= 57):
            return 0
        if acc > (_U64_I64_MAX - <uint64_t>(c - 48)) // 10:
            return 0
        acc = acc * 10 + <uint64_t>(c - 48)
    out[0] = <int64_t>acc
    return 1


cdef inline int _parse_signed_digits(_Slice s, int64_t* out) noexcept nogil:
    cdef size_t i = 0
    cdef bint neg = False
    cdef uint64_t acc = 0
    cdef uint64_t limit
    cdef uint8_t c
    if s.length == 0:
        return 0
    if s.ptr[0] == 45:
        neg = True
        i = 1
        if s.length == 1:
            return 0
    limit = _U64_I64_MIN_ABS if neg else _U64_I64_MAX
    while i < s.length:
        c = s.ptr[i]
        if not (48 <= c <= 57):
            return 0
        if acc > (limit - <uint64_t>(c - 48)) // 10:
            return 0
        acc = acc * 10 + <uint64_t>(c - 48)
        i += 1
    if neg:
        out[0] = _I64_MIN if acc == _U64_I64_MIN_ABS else -(<int64_t>acc)
    else:
        out[0] = <int64_t>acc
    return 1


cdef inline int _read_time_value(_Parser* p, double* out) noexcept nogil:
    cdef uint8_t c
    cdef _NumVal num
    cdef _Slice s
    cdef double us = 0.0
    cdef int rc
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 45 or (48 <= c <= 57):
        if _parse_number(p, &num) != 0:
            return -1
        us = num.dval
    elif c == 34:  # '"'
        if _parse_string(p, &s, &p.scratch) != 0:
            return -1
        rc = _parse_double_slice(s, &us)
        if rc == -2:
            p.err = _ERR_OOM
            return -1
        if rc != 0:
            p.err = _ERR_TIME_TYPE
            return -1
    else:
        if _skip_value(p, 0) != 0:
            return -1
        p.err = _ERR_TIME_TYPE
        return -1

    if not isfinite(us) or fabs(us) >= 4.0e15:
        p.err = _ERR_TIME_RANGE
        return -1
    out[0] = us
    return 0


cdef inline int _read_tag_value(
    _Parser* p, _StrPool* tag_pool, _Tag* out
) noexcept nogil:
    cdef uint8_t c
    cdef _NumVal num
    cdef _Slice s
    cdef char fbuf[64]
    cdef int flen
    cdef int32_t sidx
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 45 or (48 <= c <= 57):
        if _parse_number(p, &num) != 0:
            return -1
        if num.is_int == 1:
            out.kind = 1
            out.ival = num.ival
            out.sidx = 0
        elif num.is_int == 2:
            sidx = _sp_intern(tag_pool, num.raw.ptr, num.raw.length)
            if sidx < 0:
                p.err = _ERR_OOM
                return -1
            out.kind = 3
            out.ival = 0
            out.sidx = sidx
        else:
            if (
                isfinite(num.dval)
                and num.dval == floor(num.dval)
                and fabs(num.dval) < 9.2e18
            ):
                out.kind = 1
                out.ival = <int64_t>num.dval
                out.sidx = 0
            else:
                flen = snprintf(fbuf, 64, "%.17g", num.dval)
                if flen < 0:
                    flen = 0
                elif flen >= 64:
                    flen = 63
                sidx = _sp_intern(tag_pool, <const uint8_t*>fbuf, <size_t>flen)
                if sidx < 0:
                    p.err = _ERR_OOM
                    return -1
                out.kind = 2
                out.ival = 0
                out.sidx = sidx
        return 0
    if c == 34:  # '"'
        if _parse_string(p, &s, &p.scratch) != 0:
            return -1
        sidx = _sp_intern(tag_pool, s.ptr, s.length)
        if sidx < 0:
            p.err = _ERR_OOM
            return -1
        out.kind = 2
        out.ival = 0
        out.sidx = sidx
        return 0
    if _skip_value(p, 0) != 0:
        return -1
    out.kind = 0
    out.ival = 0
    out.sidx = 0
    return 0


cdef inline int64_t _tag_as_int_kineto(_Tag* t, _StrPool* tag_pool) noexcept nogil:
    cdef _Slice s
    if t.kind == 1:
        return t.ival
    if t.kind == 2:
        s.ptr = tag_pool.arena.data + tag_pool.off[t.sidx]
        s.length = tag_pool.slen[t.sidx]
        return _text_as_int_kineto(s)
    return 0


cdef inline int _read_kineto_int_arg(
    _Parser* p, int64_t* out_val, uint8_t* out_exact
) noexcept nogil:
    cdef uint8_t c
    cdef _NumVal num
    cdef _Slice s
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 45 or (48 <= c <= 57):
        if _parse_number(p, &num) != 0:
            return -1
        if num.is_int == 1:
            out_val[0] = num.ival
            out_exact[0] = 1
        elif num.is_int == 2:
            out_val[0] = 0
            out_exact[0] = 0
        else:
            if isfinite(num.dval) and fabs(num.dval) < 9.2e18:
                out_val[0] = <int64_t>num.dval
            else:
                out_val[0] = 0
            out_exact[0] = 0
        return 0
    if c == 34:  # '"'
        if _parse_string(p, &s, &p.scratch) != 0:
            return -1
        out_val[0] = _text_as_int_kineto(s)
        out_exact[0] = 0
        return 0
    if _skip_value(p, 0) != 0:
        return -1
    out_val[0] = 0
    out_exact[0] = 0
    return 0


cdef inline int _match_profiler_step(
    const uint8_t* s, size_t n, int64_t* out_step
) noexcept nogil:
    """Case-insensitive search for ``profilerstep#\\s*(\\d+)``."""
    cdef const char* pat = "profilerstep#"
    cdef size_t i, j
    cdef uint8_t c
    cdef int64_t val
    if n < 14:
        return 0
    for i in range(n - 13):
        if (s[i] | 32) != 112:  # 'p'
            continue
        for j in range(1, 13):
            c = s[i + j]
            if 65 <= c <= 90:
                c += 32
            if c != <uint8_t>pat[j]:
                break
        else:
            j = i + 13
            while j < n and (
                s[j] == 32 or s[j] == 9 or s[j] == 10 or s[j] == 13
                or s[j] == 11 or s[j] == 12
            ):
                j += 1
            if j < n and 48 <= s[j] <= 57:
                val = 0
                while j < n and 48 <= s[j] <= 57:
                    if val < <int64_t>100000000000000000:
                        val = val * 10 + <int64_t>(s[j] - 48)
                    j += 1
                out_step[0] = val
                return 1
    return 0


# Category enum for Kineto:
# 0=other, 1=cpu_op, 2=runtime, 3=gpu_kernel, 4=gpu_copy, 5=gpu_user_annotation
cdef inline int8_t _classify_kineto_cat(_Slice cat) noexcept nogil:
    cdef size_t n = cat.length
    if n == 6:
        if _sl_eq_lower(cat, "kernel", 6):
            return 3
        if _sl_eq_lower(cat, "cpu_op", 6):
            return 1
        if _sl_eq_lower(cat, "memcpy", 6) or _sl_eq_lower(cat, "memset", 6):
            return 4
    elif n == 7:
        if _sl_eq_lower(cat, "runtime", 7):
            return 2
    elif n == 8:
        if _sl_eq_lower(cat, "operator", 8):
            return 1
    elif n == 10:
        if (
            _sl_eq_lower(cat, "gpu_memcpy", 10)
            or _sl_eq_lower(cat, "gpu_memset", 10)
        ):
            return 4
    elif n == 11:
        if _sl_eq_lower(cat, "cuda_driver", 11):
            return 2
    elif n == 12:
        if _sl_eq_lower(cat, "cuda_runtime", 12):
            return 2
    elif n == 15:
        if _sl_eq_lower(cat, "user_annotation", 15):
            return 1
    elif n == 19:
        if _sl_eq_lower(cat, "gpu_user_annotation", 19):
            return 5
    return 0


# Runtime per-name accumulator (open-addressing int32 -> slot).
cdef struct _RtMap:
    _I32Vec names
    _I64Vec durs
    _I64Vec calls
    int32_t* keys
    int32_t* slots
    size_t tcap


cdef int _rt_init(_RtMap* m, size_t tcap) noexcept nogil:
    cdef size_t i
    m.names.data = NULL
    m.names.length = 0
    m.names.cap = 0
    m.durs.data = NULL
    m.durs.length = 0
    m.durs.cap = 0
    m.calls.data = NULL
    m.calls.length = 0
    m.calls.cap = 0
    m.tcap = tcap
    m.keys = <int32_t*>malloc(tcap * sizeof(int32_t))
    m.slots = <int32_t*>malloc(tcap * sizeof(int32_t))
    if m.keys == NULL or m.slots == NULL:
        return -1
    for i in range(tcap):
        m.keys[i] = -1
        m.slots[i] = -1
    return 0


cdef void _rt_free(_RtMap* m) noexcept nogil:
    _i32_free(&m.names)
    _i64_free(&m.durs)
    _i64_free(&m.calls)
    if m.keys != NULL:
        free(m.keys)
    if m.slots != NULL:
        free(m.slots)
    m.keys = NULL
    m.slots = NULL


cdef int _rt_add(_RtMap* m, int32_t code, int64_t dur) noexcept nogil:
    cdef size_t mask = m.tcap - 1
    cdef size_t pos = (<size_t>(<uint32_t>code) * <size_t>2654435761) & mask
    cdef size_t new_tcap, i, npos
    cdef int32_t* nk
    cdef int32_t* ns
    cdef int32_t slot
    while m.keys[pos] != -1:
        if m.keys[pos] == code:
            slot = m.slots[pos]
            m.durs.data[slot] += dur
            m.calls.data[slot] += 1
            return 0
        pos = (pos + 1) & mask

    if (m.names.length + 1) * 10 >= m.tcap * 7:
        new_tcap = m.tcap * 2
        nk = <int32_t*>malloc(new_tcap * sizeof(int32_t))
        ns = <int32_t*>malloc(new_tcap * sizeof(int32_t))
        if nk == NULL or ns == NULL:
            if nk != NULL:
                free(nk)
            if ns != NULL:
                free(ns)
            return -1
        for i in range(new_tcap):
            nk[i] = -1
            ns[i] = -1
        mask = new_tcap - 1
        for i in range(m.names.length):
            npos = (<size_t>(<uint32_t>m.names.data[i]) * <size_t>2654435761) & mask
            while nk[npos] != -1:
                npos = (npos + 1) & mask
            nk[npos] = m.names.data[i]
            ns[npos] = <int32_t>i
        free(m.keys)
        free(m.slots)
        m.keys = nk
        m.slots = ns
        m.tcap = new_tcap
        pos = (<size_t>(<uint32_t>code) * <size_t>2654435761) & mask
        while m.keys[pos] != -1:
            pos = (pos + 1) & mask

    slot = <int32_t>m.names.length
    if (
        _i32_push(&m.names, code) != 0
        or _i64_push(&m.durs, dur) != 0
        or _i64_push(&m.calls, 1) != 0
    ):
        return -1
    m.keys[pos] = code
    m.slots[pos] = slot
    return 0


# ---------------------------------------------------------------------------
# Kineto chunk parser (`nogil`).

cdef struct _KinetoArgs:
    uint8_t has_corr
    uint8_t has_stream
    uint8_t has_bytes
    uint8_t has_device
    uint8_t has_coll
    int64_t corr
    int64_t stream
    int64_t nbytes
    int64_t device
    int64_t coll_in
    int64_t coll_out
    int64_t coll_size
    _ByteBuf coll
    _ByteBuf coll_dtype
    _ByteBuf coll_group


cdef int _parse_kineto_args(_Parser* p, _KinetoArgs* ka) noexcept nogil:
    cdef _Slice key, sv
    cdef int64_t iv = 0
    cdef uint8_t is_exact = 0
    cdef uint8_t c

    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    if p.data[p.pos] != 123:  # '{'
        return _skip_value(p, 0)
    p.pos += 1
    _skip_ws(p)
    if p.pos < p.size and p.data[p.pos] == 125:  # '}'
        p.pos += 1
        return 0

    while True:
        _skip_ws(p)
        if _parse_string(p, &key, &p.scratch) != 0:
            return -1
        _skip_ws(p)
        if p.pos >= p.size or p.data[p.pos] != 58:
            p.err = _ERR_JSON
            return -1
        p.pos += 1
        _skip_ws(p)
        if p.pos >= p.size:
            p.err = _ERR_JSON
            return -1

        if _sl_eq(key, "correlation", 11):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.has_corr = 1
            ka.corr = iv
        elif _sl_eq(key, "stream", 6):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.has_stream = 1
            ka.stream = iv
        elif _sl_eq(key, "bytes", 5):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.has_bytes = 1
            ka.nbytes = iv
        elif _sl_eq(key, "device", 6):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            if is_exact:
                ka.has_device = 1
                ka.device = iv
        elif _sl_eq(key, "Collective name", 15):
            c = p.data[p.pos]
            if c == 34:
                if _parse_string(p, &sv, &p.scratch) != 0:
                    return -1
                ka.has_coll = 1
                ka.coll.length = 0
                if _bb_append(&ka.coll, sv.ptr, sv.length) != 0:
                    p.err = _ERR_OOM
                    return -1
            else:
                if _skip_value(p, 0) != 0:
                    return -1
        elif _sl_eq(key, "In msg nelems", 13):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.coll_in = iv
        elif _sl_eq(key, "Out msg nelems", 14):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.coll_out = iv
        elif _sl_eq(key, "Group size", 10):
            if _read_kineto_int_arg(p, &iv, &is_exact) != 0:
                return -1
            ka.coll_size = iv
        elif _sl_eq(key, "dtype", 5):
            c = p.data[p.pos]
            if c == 34:
                if _parse_string(p, &sv, &p.scratch) != 0:
                    return -1
                ka.coll_dtype.length = 0
                if _bb_append(&ka.coll_dtype, sv.ptr, sv.length) != 0:
                    p.err = _ERR_OOM
                    return -1
            else:
                if _skip_value(p, 0) != 0:
                    return -1
        elif _sl_eq(key, "Process Group Name", 18):
            c = p.data[p.pos]
            if c == 34:
                if _parse_string(p, &sv, &p.scratch) != 0:
                    return -1
                ka.coll_group.length = 0
                if _bb_append(&ka.coll_group, sv.ptr, sv.length) != 0:
                    p.err = _ERR_OOM
                    return -1
            else:
                if _skip_value(p, 0) != 0:
                    return -1
        else:
            if _skip_value(p, 0) != 0:
                return -1

        _skip_ws(p)
        if p.pos >= p.size:
            p.err = _ERR_JSON
            return -1
        if p.data[p.pos] == 44:  # ','
            p.pos += 1
            continue
        if p.data[p.pos] == 125:  # '}'
            p.pos += 1
            return 0
        p.err = _ERR_JSON
        return -1


cdef int _push_coll(
    _StrPool* pool, _KinetoArgs* ka, int64_t row, int8_t kind,
    _I64Vec* c_row, _I8Vec* c_kind, _I32Vec* c_op, _I32Vec* c_dtype,
    _I32Vec* c_group, _I64Vec* c_in, _I64Vec* c_out, _I64Vec* c_size
) noexcept nogil:
    """Appends one collective record of a GPU row (kind 0) or a CPU op (kind 1)."""
    cdef int32_t cop = _sp_intern(pool, ka.coll.data, ka.coll.length)
    cdef int32_t cdt = _sp_intern(pool, ka.coll_dtype.data, ka.coll_dtype.length)
    cdef int32_t cgp = _sp_intern(pool, ka.coll_group.data, ka.coll_group.length)
    if (
        cop < 0
        or cdt < 0
        or cgp < 0
        or _i64_push(c_row, row) != 0
        or _i8_push(c_kind, kind) != 0
        or _i32_push(c_op, cop) != 0
        or _i32_push(c_dtype, cdt) != 0
        or _i32_push(c_group, cgp) != 0
        or _i64_push(c_in, ka.coll_in) != 0
        or _i64_push(c_out, ka.coll_out) != 0
        or _i64_push(c_size, ka.coll_size) != 0
    ):
        return -1
    return 0


def parse_kineto_chunk(bytes chunk_bytes):
    """Parses one Kineto JSON event-array chunk strictly in ``nogil`` C."""
    cdef const uint8_t[::1] view = chunk_bytes
    cdef _Parser p
    cdef _StrPool names_pool
    cdef _StrPool tag_pool
    cdef _ThreadPool thread_pool
    cdef _RtMap rt_map

    cdef _I32Vec g_name, c_op, c_dtype, c_group, o_name, o_thread
    cdef _I32Vec rc_name, rc_thread
    cdef _I8Vec g_cat, c_kind
    cdef _I64Vec g_start, g_end, g_bytes, g_stream, g_device, g_corr
    cdef _I64Vec c_row, c_in, c_out, c_size
    cdef _I64Vec o_start, o_end
    cdef _I64Vec s_id, s_start, s_end
    cdef _I64Vec l_corr, l_start, l_thread
    cdef _I64Vec rc_start, rc_end, rc_corr

    cdef _ByteBuf name_buf, cat_buf
    cdef _KinetoArgs ka
    cdef _Slice key, sv
    cdef _Tag pid_tag, tid_tag
    cdef _ThreadKey tkey
    cdef double ts_us, dur_us
    cdef int64_t start_ns, dur_ns, end_ns, step_val
    cdef int8_t cat_code, gcat
    cdef bint is_x
    cdef int32_t ncode, th_code
    cdef uint8_t c
    cdef int err = _OK
    cdef int32_t ti
    cdef list names_list, tag_strs, threads_list

    # Zero-initialize structs.
    p.data = &view[0] if view.shape[0] > 0 else NULL
    p.pos = 0
    p.size = <size_t>view.shape[0]
    p.scratch.data = NULL
    p.scratch.length = 0
    p.scratch.cap = 0
    p.err = _OK

    g_name.data = NULL; g_name.length = 0; g_name.cap = 0
    c_op.data = NULL; c_op.length = 0; c_op.cap = 0
    c_dtype.data = NULL; c_dtype.length = 0; c_dtype.cap = 0
    c_group.data = NULL; c_group.length = 0; c_group.cap = 0
    o_name.data = NULL; o_name.length = 0; o_name.cap = 0
    o_thread.data = NULL; o_thread.length = 0; o_thread.cap = 0
    rc_name.data = NULL; rc_name.length = 0; rc_name.cap = 0
    rc_thread.data = NULL; rc_thread.length = 0; rc_thread.cap = 0
    g_cat.data = NULL; g_cat.length = 0; g_cat.cap = 0
    c_kind.data = NULL; c_kind.length = 0; c_kind.cap = 0
    g_start.data = NULL; g_start.length = 0; g_start.cap = 0
    g_end.data = NULL; g_end.length = 0; g_end.cap = 0
    g_bytes.data = NULL; g_bytes.length = 0; g_bytes.cap = 0
    g_stream.data = NULL; g_stream.length = 0; g_stream.cap = 0
    g_device.data = NULL; g_device.length = 0; g_device.cap = 0
    g_corr.data = NULL; g_corr.length = 0; g_corr.cap = 0
    c_row.data = NULL; c_row.length = 0; c_row.cap = 0
    c_in.data = NULL; c_in.length = 0; c_in.cap = 0
    c_out.data = NULL; c_out.length = 0; c_out.cap = 0
    c_size.data = NULL; c_size.length = 0; c_size.cap = 0
    o_start.data = NULL; o_start.length = 0; o_start.cap = 0
    o_end.data = NULL; o_end.length = 0; o_end.cap = 0
    s_id.data = NULL; s_id.length = 0; s_id.cap = 0
    s_start.data = NULL; s_start.length = 0; s_start.cap = 0
    s_end.data = NULL; s_end.length = 0; s_end.cap = 0
    l_corr.data = NULL; l_corr.length = 0; l_corr.cap = 0
    l_start.data = NULL; l_start.length = 0; l_start.cap = 0
    l_thread.data = NULL; l_thread.length = 0; l_thread.cap = 0
    rc_start.data = NULL; rc_start.length = 0; rc_start.cap = 0
    rc_end.data = NULL; rc_end.length = 0; rc_end.cap = 0
    rc_corr.data = NULL; rc_corr.length = 0; rc_corr.cap = 0

    name_buf.data = NULL; name_buf.length = 0; name_buf.cap = 0
    cat_buf.data = NULL; cat_buf.length = 0; cat_buf.cap = 0
    ka.coll.data = NULL; ka.coll.length = 0; ka.coll.cap = 0
    ka.coll_dtype.data = NULL; ka.coll_dtype.length = 0; ka.coll_dtype.cap = 0
    ka.coll_group.data = NULL; ka.coll_group.length = 0; ka.coll_group.cap = 0

    names_pool.off = NULL; names_pool.slen = NULL; names_pool.is_nccl = NULL
    names_pool.hashes = NULL; names_pool.table = NULL; names_pool.arena.data = NULL
    tag_pool.off = NULL; tag_pool.slen = NULL; tag_pool.is_nccl = NULL
    tag_pool.hashes = NULL; tag_pool.table = NULL; tag_pool.arena.data = NULL
    thread_pool.keys = NULL; thread_pool.hashes = NULL; thread_pool.table = NULL
    rt_map.keys = NULL; rt_map.slots = NULL
    rt_map.names.data = NULL; rt_map.names.length = 0; rt_map.names.cap = 0
    rt_map.durs.data = NULL; rt_map.durs.length = 0; rt_map.durs.cap = 0
    rt_map.calls.data = NULL; rt_map.calls.length = 0; rt_map.calls.cap = 0

    try:
        with nogil:
            if (
                _sp_init(&names_pool, 256) != 0
                or _sp_init(&tag_pool, 64) != 0
                or _tp_init(&thread_pool, 64) != 0
                or _rt_init(&rt_map, 64) != 0
            ):
                p.err = _ERR_OOM
            else:
                _skip_ws(&p)
                if p.pos >= p.size or p.data[p.pos] != 91:  # '['
                    p.err = _ERR_JSON
                else:
                    p.pos += 1
                    _skip_ws(&p)
                    if p.pos < p.size and p.data[p.pos] == 93:  # ']'
                        p.pos += 1
                    else:
                        while True:
                            _skip_ws(&p)
                            if p.pos >= p.size:
                                p.err = _ERR_JSON
                                break
                            if p.data[p.pos] != 123:  # non-object array item
                                if _skip_value(&p, 0) != 0:
                                    break
                            else:
                                # Parse one trace event object.
                                p.pos += 1
                                ts_us = 0.0
                                dur_us = 0.0
                                is_x = False
                                cat_code = 0
                                name_buf.length = 0
                                pid_tag.kind = 0; pid_tag.ival = 0; pid_tag.sidx = 0
                                tid_tag.kind = 0; tid_tag.ival = 0; tid_tag.sidx = 0
                                ka.has_corr = 0; ka.has_stream = 0; ka.has_bytes = 0
                                ka.has_device = 0; ka.has_coll = 0
                                ka.corr = 0; ka.stream = 0; ka.nbytes = 0; ka.device = 0
                                ka.coll_in = 0; ka.coll_out = 0; ka.coll_size = 0
                                ka.coll.length = 0
                                ka.coll_dtype.length = 0
                                ka.coll_group.length = 0

                                _skip_ws(&p)
                                if p.pos < p.size and p.data[p.pos] == 125:
                                    p.pos += 1
                                else:
                                    while True:
                                        _skip_ws(&p)
                                        if _parse_string(&p, &key, &p.scratch) != 0:
                                            break
                                        _skip_ws(&p)
                                        if p.pos >= p.size or p.data[p.pos] != 58:
                                            p.err = _ERR_JSON
                                            break
                                        p.pos += 1
                                        _skip_ws(&p)
                                        if p.pos >= p.size:
                                            p.err = _ERR_JSON
                                            break

                                        if _sl_eq(key, "ph", 2):
                                            c = p.data[p.pos]
                                            if c == 34:
                                                if _parse_string(&p, &sv, &p.scratch) != 0:
                                                    break
                                                is_x = (sv.length == 1 and sv.ptr[0] == 88)
                                            else:
                                                is_x = False
                                                if _skip_value(&p, 0) != 0:
                                                    break
                                        elif _sl_eq(key, "ts", 2):
                                            if _read_time_value(&p, &ts_us) != 0:
                                                break
                                        elif _sl_eq(key, "dur", 3):
                                            if _read_time_value(&p, &dur_us) != 0:
                                                break
                                        elif _sl_eq(key, "cat", 3):
                                            c = p.data[p.pos]
                                            if c == 34:
                                                if _parse_string(&p, &sv, &cat_buf) != 0:
                                                    break
                                                cat_code = _classify_kineto_cat(sv)
                                            else:
                                                cat_code = 0
                                                if _skip_value(&p, 0) != 0:
                                                    break
                                        elif _sl_eq(key, "name", 4):
                                            c = p.data[p.pos]
                                            if c == 34:
                                                if _parse_string(&p, &sv, &p.scratch) != 0:
                                                    break
                                                name_buf.length = 0
                                                if _bb_append(&name_buf, sv.ptr, sv.length) != 0:
                                                    p.err = _ERR_OOM
                                                    break
                                            else:
                                                name_buf.length = 0
                                                if _skip_value(&p, 0) != 0:
                                                    break
                                        elif _sl_eq(key, "pid", 3):
                                            if _read_tag_value(&p, &tag_pool, &pid_tag) != 0:
                                                break
                                        elif _sl_eq(key, "tid", 3):
                                            if _read_tag_value(&p, &tag_pool, &tid_tag) != 0:
                                                break
                                        elif _sl_eq(key, "args", 4):
                                            if _parse_kineto_args(&p, &ka) != 0:
                                                break
                                        else:
                                            if _skip_value(&p, 0) != 0:
                                                break

                                        _skip_ws(&p)
                                        if p.pos >= p.size:
                                            p.err = _ERR_JSON
                                            break
                                        if p.data[p.pos] == 44:  # ','
                                            p.pos += 1
                                            continue
                                        if p.data[p.pos] == 125:  # '}'
                                            p.pos += 1
                                            break
                                        p.err = _ERR_JSON
                                        break

                                if p.err != _OK:
                                    break

                                # Emit event columns if ph == "X" and dur > 0.
                                if is_x:
                                    start_ns = <int64_t>rint(ts_us * 1000.0)
                                    dur_ns = <int64_t>rint(dur_us * 1000.0)
                                    if dur_ns > 0:
                                        end_ns = start_ns + dur_ns
                                        step_val = 0
                                        if _match_profiler_step(
                                            name_buf.data, name_buf.length, &step_val
                                        ):
                                            if cat_code != 5:  # not gpu_user_annotation
                                                if (
                                                    _i64_push(&s_id, step_val) != 0
                                                    or _i64_push(&s_start, start_ns) != 0
                                                    or _i64_push(&s_end, end_ns) != 0
                                                ):
                                                    p.err = _ERR_OOM
                                                    break
                                        elif cat_code == 1:  # cpu_op
                                            ncode = _sp_intern(&names_pool, name_buf.data, name_buf.length)
                                            tkey.pid = pid_tag
                                            tkey.tid = tid_tag
                                            th_code = _tp_intern(&thread_pool, tkey)
                                            if (
                                                ncode < 0
                                                or th_code < 0
                                                or _i64_push(&o_start, start_ns) != 0
                                                or _i64_push(&o_end, end_ns) != 0
                                                or _i32_push(&o_name, ncode) != 0
                                                or _i32_push(&o_thread, th_code) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break
                                            if ka.has_coll and _push_coll(
                                                &names_pool, &ka, <int64_t>(o_name.length - 1), 1,
                                                &c_row, &c_kind, &c_op, &c_dtype, &c_group,
                                                &c_in, &c_out, &c_size,
                                            ) != 0:
                                                p.err = _ERR_OOM
                                                break
                                        elif cat_code == 2:  # runtime
                                            ncode = _sp_intern(&names_pool, name_buf.data, name_buf.length)
                                            tkey.pid = pid_tag
                                            tkey.tid = tid_tag
                                            th_code = _tp_intern(&thread_pool, tkey)
                                            if (
                                                ncode < 0
                                                or th_code < 0
                                                or _rt_add(&rt_map, ncode, dur_ns) != 0
                                                or _i32_push(&rc_name, ncode) != 0
                                                or _i64_push(&rc_start, start_ns) != 0
                                                or _i64_push(&rc_end, end_ns) != 0
                                                or _i32_push(&rc_thread, th_code) != 0
                                                or _i64_push(&rc_corr, ka.corr if ka.has_corr else -1) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break
                                            if ka.has_corr:
                                                if (
                                                    _i64_push(&l_corr, ka.corr) != 0
                                                    or _i64_push(&l_start, start_ns) != 0
                                                    or _i64_push(&l_thread, th_code) != 0
                                                ):
                                                    p.err = _ERR_OOM
                                                    break

                                        if cat_code == 3 or cat_code == 4:
                                            ncode = _sp_intern(&names_pool, name_buf.data, name_buf.length)
                                            if ncode < 0:
                                                p.err = _ERR_OOM
                                                break
                                            if cat_code == 4:
                                                gcat = 2
                                            elif names_pool.is_nccl[ncode]:
                                                gcat = 1
                                            else:
                                                gcat = 0
                                            if (
                                                _i32_push(&g_name, ncode) != 0
                                                or _i8_push(&g_cat, gcat) != 0
                                                or _i64_push(&g_start, start_ns) != 0
                                                or _i64_push(&g_end, end_ns) != 0
                                                or _i64_push(&g_bytes, ka.nbytes if ka.has_bytes else 0) != 0
                                                or _i64_push(
                                                    &g_stream,
                                                    ka.stream
                                                    if ka.has_stream
                                                    else _tag_as_int_kineto(&tid_tag, &tag_pool),
                                                ) != 0
                                                or _i64_push(
                                                    &g_device,
                                                    ka.device
                                                    if ka.has_device
                                                    else _tag_as_int_kineto(&pid_tag, &tag_pool),
                                                ) != 0
                                                or _i64_push(&g_corr, ka.corr if ka.has_corr else -1) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break
                                            if ka.has_coll and _push_coll(
                                                &names_pool, &ka, <int64_t>(g_name.length - 1), 0,
                                                &c_row, &c_kind, &c_op, &c_dtype, &c_group,
                                                &c_in, &c_out, &c_size,
                                            ) != 0:
                                                p.err = _ERR_OOM
                                                break

                            _skip_ws(&p)
                            if p.pos >= p.size:
                                p.err = _ERR_JSON
                                break
                            if p.data[p.pos] == 44:  # ','
                                p.pos += 1
                                continue
                            if p.data[p.pos] == 93:  # ']'
                                p.pos += 1
                                break
                            p.err = _ERR_JSON
                            break

                    if p.err == _OK:
                        _skip_ws(&p)
                        if p.pos != p.size:
                            p.err = _ERR_JSON

            err = p.err

        if err == _ERR_OOM:
            raise MemoryError()
        if err == _ERR_JSON:
            raise ValueError("invalid JSON: malformed Kineto event chunk")
        if err == _ERR_TIME_TYPE:
            raise ValueError("ts and dur must be numbers")
        if err == _ERR_TIME_RANGE:
            raise ValueError("ts and dur must be finite and below 4e15 us")

        names_list = _sp_to_list(&names_pool)
        tag_strs = _sp_to_list(&tag_pool)
        threads_list = []
        for ti in range(thread_pool.count):
            threads_list.append(
                (
                    _tag_to_py(&thread_pool.keys[ti].pid, tag_strs),
                    _tag_to_py(&thread_pool.keys[ti].tid, tag_strs),
                )
            )

        return {
            "names": names_list,
            "threads": threads_list,
            "g_name": _i32_to_np(&g_name),
            "g_cat": _i8_to_np(&g_cat),
            "g_start": _i64_to_np(&g_start),
            "g_end": _i64_to_np(&g_end),
            "g_bytes": _i64_to_np(&g_bytes),
            "g_stream": _i64_to_np(&g_stream),
            "g_device": _i64_to_np(&g_device),
            "g_corr": _i64_to_np(&g_corr),
            "c_row": _i64_to_np(&c_row),
            "c_kind": _i8_to_np(&c_kind),
            "c_op": _i32_to_np(&c_op),
            "c_dtype": _i32_to_np(&c_dtype),
            "c_group": _i32_to_np(&c_group),
            "c_in": _i64_to_np(&c_in),
            "c_out": _i64_to_np(&c_out),
            "c_size": _i64_to_np(&c_size),
            "o_start": _i64_to_np(&o_start),
            "o_end": _i64_to_np(&o_end),
            "o_name": _i32_to_np(&o_name),
            "o_thread": _i32_to_np(&o_thread),
            "s_id": _i64_to_np(&s_id),
            "s_start": _i64_to_np(&s_start),
            "s_end": _i64_to_np(&s_end),
            "r_name": _i32_to_np(&rt_map.names),
            "r_dur": _i64_to_np(&rt_map.durs),
            "r_calls": _i64_to_np(&rt_map.calls),
            "l_corr": _i64_to_np(&l_corr),
            "l_start": _i64_to_np(&l_start),
            "l_thread": _i64_to_np(&l_thread),
            "rc_name": _i32_to_np(&rc_name),
            "rc_start": _i64_to_np(&rc_start),
            "rc_end": _i64_to_np(&rc_end),
            "rc_thread": _i32_to_np(&rc_thread),
            "rc_corr": _i64_to_np(&rc_corr),
        }
    finally:
        _bb_free(&p.scratch)
        _bb_free(&name_buf)
        _bb_free(&cat_buf)
        _bb_free(&ka.coll)
        _bb_free(&ka.coll_dtype)
        _bb_free(&ka.coll_group)
        _sp_free(&names_pool)
        _sp_free(&tag_pool)
        _tp_free(&thread_pool)
        _rt_free(&rt_map)
        _i32_free(&g_name); _i8_free(&g_cat)
        _i64_free(&g_start); _i64_free(&g_end); _i64_free(&g_bytes)
        _i64_free(&g_stream); _i64_free(&g_device); _i64_free(&g_corr)
        _i64_free(&c_row); _i8_free(&c_kind); _i32_free(&c_op); _i32_free(&c_dtype); _i32_free(&c_group)
        _i64_free(&c_in); _i64_free(&c_out); _i64_free(&c_size)
        _i64_free(&o_start); _i64_free(&o_end); _i32_free(&o_name); _i32_free(&o_thread)
        _i64_free(&s_id); _i64_free(&s_start); _i64_free(&s_end)
        _i64_free(&l_corr); _i64_free(&l_start); _i64_free(&l_thread)
        _i32_free(&rc_name); _i64_free(&rc_start); _i64_free(&rc_end)
        _i32_free(&rc_thread); _i64_free(&rc_corr)


# ---------------------------------------------------------------------------
# Fast nogil correlation join for Kineto launches -> GPU kernels.

def resolve_kineto_launches(
    object l_corr_arr,
    object l_start_arr,
    object l_thread_arr,
    object gpu_corr_arr,
):
    """Maps ``gpu_corr`` to ``(gpu_launch_ns, gpu_launch_thread)`` in C."""
    cdef const int64_t[::1] lc = np.ascontiguousarray(
        l_corr_arr, dtype=np.int64
    )
    cdef const int64_t[::1] ls = np.ascontiguousarray(
        l_start_arr, dtype=np.int64
    )
    cdef const int64_t[::1] lt = np.ascontiguousarray(
        l_thread_arr, dtype=np.int64
    )
    cdef const int64_t[::1] gc = np.ascontiguousarray(
        gpu_corr_arr, dtype=np.int64
    )
    cdef Py_ssize_t n_l = lc.shape[0]
    cdef Py_ssize_t n_g = gc.shape[0]
    if ls.shape[0] != n_l or lt.shape[0] != n_l:
        raise ValueError("launch arrays must have the same length")
    cdef object out_ns_arr = np.full(n_g, -1, dtype=np.int64)
    cdef object out_th_arr = np.full(n_g, -1, dtype=np.int64)
    cdef int64_t[::1] out_ns = out_ns_arr
    cdef int64_t[::1] out_th = out_th_arr

    cdef size_t cap = 64
    cdef uint8_t* used = NULL
    cdef int64_t* keys = NULL
    cdef int64_t* vals_ns = NULL
    cdef int64_t* vals_th = NULL
    cdef size_t mask, slot
    cdef Py_ssize_t i
    cdef int64_t cid
    cdef uint64_t h

    if n_l == 0 or n_g == 0:
        return out_ns_arr, out_th_arr

    while cap < <size_t>n_l * 2:
        cap *= 2
    used = <uint8_t*>calloc(cap, sizeof(uint8_t))
    keys = <int64_t*>malloc(cap * sizeof(int64_t))
    vals_ns = <int64_t*>malloc(cap * sizeof(int64_t))
    vals_th = <int64_t*>malloc(cap * sizeof(int64_t))
    if used == NULL or keys == NULL or vals_ns == NULL or vals_th == NULL:
        if used != NULL: free(used)
        if keys != NULL: free(keys)
        if vals_ns != NULL: free(vals_ns)
        if vals_th != NULL: free(vals_th)
        raise MemoryError()

    try:
        mask = cap - 1
        with nogil:
            for i in range(n_l):
                cid = lc[i]
                h = (<uint64_t>cid) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while used[slot] and keys[slot] != cid:
                    slot = (slot + 1) & mask
                used[slot] = 1
                keys[slot] = cid
                vals_ns[slot] = ls[i]
                vals_th[slot] = lt[i]

            for i in range(n_g):
                cid = gc[i]
                h = (<uint64_t>cid) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while used[slot]:
                    if keys[slot] == cid:
                        out_ns[i] = vals_ns[slot]
                        out_th[i] = vals_th[slot]
                        break
                    slot = (slot + 1) & mask
    finally:
        free(used)
        free(keys)
        free(vals_ns)
        free(vals_th)

    return out_ns_arr, out_th_arr


def resolve_launches_first(
    object l_corr_arr,
    object l_start_arr,
    object op_corr_arr,
):
    """Maps ``op_corr`` -> ``op_launch_ns`` in ``nogil`` C (first launch wins)."""
    cdef const int64_t[::1] lc = np.ascontiguousarray(
        l_corr_arr, dtype=np.int64
    )
    cdef const int64_t[::1] ls = np.ascontiguousarray(
        l_start_arr, dtype=np.int64
    )
    cdef const int64_t[::1] oc = np.ascontiguousarray(
        op_corr_arr, dtype=np.int64
    )
    cdef Py_ssize_t n_l = lc.shape[0]
    cdef Py_ssize_t n_o = oc.shape[0]
    if ls.shape[0] != n_l:
        raise ValueError("launch arrays must have the same length")
    cdef object out_ns_arr = np.full(n_o, -1, dtype=np.int64)
    cdef int64_t[::1] out_ns = out_ns_arr

    cdef size_t cap = 64
    cdef uint8_t* used = NULL
    cdef int64_t* keys = NULL
    cdef int64_t* vals_ns = NULL
    cdef size_t mask, slot
    cdef Py_ssize_t i
    cdef int64_t cid
    cdef uint64_t h

    if n_l == 0 or n_o == 0:
        return out_ns_arr

    while cap < <size_t>n_l * 2:
        cap *= 2
    used = <uint8_t*>calloc(cap, sizeof(uint8_t))
    keys = <int64_t*>malloc(cap * sizeof(int64_t))
    vals_ns = <int64_t*>malloc(cap * sizeof(int64_t))
    if used == NULL or keys == NULL or vals_ns == NULL:
        if used != NULL: free(used)
        if keys != NULL: free(keys)
        if vals_ns != NULL: free(vals_ns)
        raise MemoryError()

    try:
        mask = cap - 1
        with nogil:
            for i in range(n_l):
                cid = lc[i]
                h = (<uint64_t>cid) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while used[slot] and keys[slot] != cid:
                    slot = (slot + 1) & mask
                if not used[slot]:
                    used[slot] = 1
                    keys[slot] = cid
                    vals_ns[slot] = ls[i]

            for i in range(n_o):
                cid = oc[i]
                if cid < 0:
                    continue
                h = (<uint64_t>cid) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while used[slot]:
                    if keys[slot] == cid:
                        out_ns[i] = vals_ns[slot]
                        break
                    slot = (slot + 1) & mask
    finally:
        free(used)
        free(keys)
        free(vals_ns)

    return out_ns_arr


# ---------------------------------------------------------------------------
# JAX Chrome-trace JSON chunk parser (`nogil`).

cdef inline int _read_jax_scalar_text(
    _Parser* p, _ByteBuf* dst
) noexcept nogil:
    """Matches jax._scalar_text for JSON scalar values."""
    cdef uint8_t c
    cdef _Slice sv
    cdef _NumVal num
    cdef char fbuf[64]
    cdef int flen
    dst.length = 0
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 34:  # '"'
        if _parse_string(p, &sv, &p.scratch) != 0:
            return -1
        return _bb_append(dst, sv.ptr, sv.length)
    if c == 116:  # true
        if p.pos + 4 <= p.size and memcmp(p.data + p.pos, b"true", 4) == 0:
            p.pos += 4
            return _bb_append(dst, <const uint8_t*>b"True", 4)
        p.err = _ERR_JSON
        return -1
    if c == 102:  # false
        if p.pos + 5 <= p.size and memcmp(p.data + p.pos, b"false", 5) == 0:
            p.pos += 5
            return 0
        p.err = _ERR_JSON
        return -1
    if c == 110:  # null
        if p.pos + 4 <= p.size and memcmp(p.data + p.pos, b"null", 4) == 0:
            p.pos += 4
            return 0
        p.err = _ERR_JSON
        return -1
    if c == 45 or (48 <= c <= 57):
        if _parse_number(p, &num) != 0:
            return -1
        if num.is_int == 1:
            if num.ival == 0:
                return 0
            flen = snprintf(fbuf, 64, "%lld", <long long>num.ival)
            return _bb_append(dst, <const uint8_t*>fbuf, <size_t>flen)
        if num.is_int == 2:
            return _bb_append(dst, num.raw.ptr, num.raw.length)
        if num.dval == 0.0:
            return 0
        flen = snprintf(fbuf, 64, "%.17g", num.dval)
        return _bb_append(dst, <const uint8_t*>fbuf, <size_t>flen)
    return _skip_value(p, 0)


cdef inline int _read_jax_int_arg(
    _Parser* p, bint allow_neg, int64_t* out_val, uint8_t* out_ok
) noexcept nogil:
    cdef uint8_t c
    cdef _NumVal num
    cdef _Slice sv
    out_ok[0] = 0
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    c = p.data[p.pos]
    if c == 45 or (48 <= c <= 57):
        if _parse_number(p, &num) != 0:
            return -1
        if num.is_int == 1:
            if allow_neg or num.ival >= 0:
                out_val[0] = num.ival
                out_ok[0] = 1
        return 0
    if c == 34:
        if _parse_string(p, &sv, &p.scratch) != 0:
            return -1
        if allow_neg:
            out_ok[0] = <uint8_t>_parse_signed_digits(sv, out_val)
        else:
            out_ok[0] = <uint8_t>_parse_nonneg_digits(sv, out_val)
        return 0
    return _skip_value(p, 0)


cdef struct _JaxJsonArgs:
    uint8_t has_step_num
    uint8_t has_hlo_op
    uint8_t interesting
    int64_t step_num
    int64_t corr_id
    int64_t dev_ord
    _ByteBuf arg_name
    _ByteBuf tf_op
    _ByteBuf hlo_op
    _ByteBuf hlo_module
    _ByteBuf module
    _ByteBuf memcpy_det
    _ByteBuf memset_det


cdef int _parse_jax_json_args(_Parser* p, _JaxJsonArgs* ja) noexcept nogil:
    cdef _Slice key
    cdef int64_t iv = 0
    cdef uint8_t ok = 0
    _skip_ws(p)
    if p.pos >= p.size:
        p.err = _ERR_JSON
        return -1
    if p.data[p.pos] != 123:  # '{'
        return _skip_value(p, 0)
    p.pos += 1
    _skip_ws(p)
    if p.pos < p.size and p.data[p.pos] == 125:
        p.pos += 1
        return 0

    while True:
        _skip_ws(p)
        if _parse_string(p, &key, &p.scratch) != 0:
            return -1
        _skip_ws(p)
        if p.pos >= p.size or p.data[p.pos] != 58:
            p.err = _ERR_JSON
            return -1
        p.pos += 1
        _skip_ws(p)
        if p.pos >= p.size:
            p.err = _ERR_JSON
            return -1

        if _sl_eq(key, "name", 4):
            if _read_jax_scalar_text(p, &ja.arg_name) != 0:
                return -1
            if ja.arg_name.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "correlation_id", 14):
            if _read_jax_int_arg(p, False, &iv, &ok) != 0:
                return -1
            if ok:
                ja.corr_id = iv
                ja.interesting = 1
        elif _sl_eq(key, "step_num", 8):
            if _read_jax_int_arg(p, True, &iv, &ok) != 0:
                return -1
            if ok:
                ja.has_step_num = 1
                ja.step_num = iv
                ja.interesting = 1
        elif _sl_eq(key, "hlo_op", 6):
            ja.has_hlo_op = 1
            ja.interesting = 1
            if _read_jax_scalar_text(p, &ja.hlo_op) != 0:
                return -1
        elif _sl_eq(key, "hlo_module", 10):
            if _read_jax_scalar_text(p, &ja.hlo_module) != 0:
                return -1
            if ja.hlo_module.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "module", 6):
            if _read_jax_scalar_text(p, &ja.module) != 0:
                return -1
            if ja.module.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "tf_op", 5):
            if _read_jax_scalar_text(p, &ja.tf_op) != 0:
                return -1
            if ja.tf_op.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "memcpy_details", 14):
            if _read_jax_scalar_text(p, &ja.memcpy_det) != 0:
                return -1
            if ja.memcpy_det.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "Memset_details", 14):
            if _read_jax_scalar_text(p, &ja.memset_det) != 0:
                return -1
            if ja.memset_det.length > 0:
                ja.interesting = 1
        elif _sl_eq(key, "device_ordinal", 14):
            if _read_jax_int_arg(p, False, &iv, &ok) != 0:
                return -1
            if ok:
                ja.dev_ord = iv
                ja.interesting = 1
        else:
            if _skip_value(p, 0) != 0:
                return -1

        _skip_ws(p)
        if p.pos >= p.size:
            p.err = _ERR_JSON
            return -1
        if p.data[p.pos] == 44:
            p.pos += 1
            continue
        if p.data[p.pos] == 125:
            p.pos += 1
            return 0
        p.err = _ERR_JSON
        return -1


def parse_jax_json_chunk(bytes chunk_bytes):
    """Parses one JAX Chrome-trace JSON event chunk strictly in ``nogil`` C."""
    cdef const uint8_t[::1] view = chunk_bytes
    cdef _Parser p
    cdef _StrPool str_pool
    cdef _StrPool tag_pool
    cdef _ThreadPool thread_pool

    # Meta events (ph == "M")
    cdef _I8Vec m_is_thread
    cdef _I32Vec m_thread_idx, m_name_idx

    # Complete events (ph == "X", dur_ns > 0)
    cdef _I32Vec e_name, e_thread
    cdef _I64Vec e_start, e_end
    cdef _I8Vec e_flags  # bit0=has_step_num, bit1=has_hlo_op, bit2=has_args
    cdef _I64Vec e_step_num, e_corr_id, e_dev_ord
    cdef _I32Vec e_arg_name, e_tf_op, e_hlo_op, e_module, e_details

    cdef _ByteBuf name_buf
    cdef _JaxJsonArgs ja
    cdef _Slice key, sv
    cdef _Tag pid_tag, tid_tag, zero_tag
    cdef _ThreadKey tkey
    cdef double ts_us, dur_us
    cdef int64_t start_ns, dur_ns
    cdef int8_t ph_kind  # 0=other, 1='X', 2='M'
    cdef int8_t flags
    cdef int32_t empty_code = 0
    cdef int32_t ncode, th_code, an_code, tf_code, ho_code, md_code, dt_code
    cdef _ByteBuf* mod_src
    cdef _ByteBuf* det_src
    cdef int err = _OK
    cdef int32_t ti
    cdef list str_list, tag_strs, threads_list

    zero_tag.kind = 0; zero_tag.ival = 0; zero_tag.sidx = 0
    p.data = &view[0] if view.shape[0] > 0 else NULL
    p.pos = 0
    p.size = <size_t>view.shape[0]
    p.scratch.data = NULL; p.scratch.length = 0; p.scratch.cap = 0
    p.err = _OK

    m_is_thread.data = NULL; m_is_thread.length = 0; m_is_thread.cap = 0
    m_thread_idx.data = NULL; m_thread_idx.length = 0; m_thread_idx.cap = 0
    m_name_idx.data = NULL; m_name_idx.length = 0; m_name_idx.cap = 0
    e_name.data = NULL; e_name.length = 0; e_name.cap = 0
    e_thread.data = NULL; e_thread.length = 0; e_thread.cap = 0
    e_start.data = NULL; e_start.length = 0; e_start.cap = 0
    e_end.data = NULL; e_end.length = 0; e_end.cap = 0
    e_flags.data = NULL; e_flags.length = 0; e_flags.cap = 0
    e_step_num.data = NULL; e_step_num.length = 0; e_step_num.cap = 0
    e_corr_id.data = NULL; e_corr_id.length = 0; e_corr_id.cap = 0
    e_dev_ord.data = NULL; e_dev_ord.length = 0; e_dev_ord.cap = 0
    e_arg_name.data = NULL; e_arg_name.length = 0; e_arg_name.cap = 0
    e_tf_op.data = NULL; e_tf_op.length = 0; e_tf_op.cap = 0
    e_hlo_op.data = NULL; e_hlo_op.length = 0; e_hlo_op.cap = 0
    e_module.data = NULL; e_module.length = 0; e_module.cap = 0
    e_details.data = NULL; e_details.length = 0; e_details.cap = 0

    name_buf.data = NULL; name_buf.length = 0; name_buf.cap = 0
    ja.arg_name.data = NULL; ja.arg_name.length = 0; ja.arg_name.cap = 0
    ja.tf_op.data = NULL; ja.tf_op.length = 0; ja.tf_op.cap = 0
    ja.hlo_op.data = NULL; ja.hlo_op.length = 0; ja.hlo_op.cap = 0
    ja.hlo_module.data = NULL; ja.hlo_module.length = 0; ja.hlo_module.cap = 0
    ja.module.data = NULL; ja.module.length = 0; ja.module.cap = 0
    ja.memcpy_det.data = NULL; ja.memcpy_det.length = 0; ja.memcpy_det.cap = 0
    ja.memset_det.data = NULL; ja.memset_det.length = 0; ja.memset_det.cap = 0

    str_pool.off = NULL; str_pool.slen = NULL; str_pool.is_nccl = NULL
    str_pool.hashes = NULL; str_pool.table = NULL; str_pool.arena.data = NULL
    tag_pool.off = NULL; tag_pool.slen = NULL; tag_pool.is_nccl = NULL
    tag_pool.hashes = NULL; tag_pool.table = NULL; tag_pool.arena.data = NULL
    thread_pool.keys = NULL; thread_pool.hashes = NULL; thread_pool.table = NULL

    try:
        with nogil:
            if (
                _sp_init(&str_pool, 256) != 0
                or _sp_init(&tag_pool, 64) != 0
                or _tp_init(&thread_pool, 64) != 0
            ):
                p.err = _ERR_OOM
            else:
                empty_code = _sp_intern(&str_pool, NULL, 0)
                if empty_code < 0:
                    p.err = _ERR_OOM
                else:
                    _skip_ws(&p)
                    if p.pos >= p.size or p.data[p.pos] != 91:
                        p.err = _ERR_JSON
                    else:
                        p.pos += 1
                        _skip_ws(&p)
                        if p.pos < p.size and p.data[p.pos] == 93:
                            p.pos += 1
                        else:
                            while True:
                                _skip_ws(&p)
                                if p.pos >= p.size:
                                    p.err = _ERR_JSON
                                    break
                                if p.data[p.pos] != 123:
                                    if _skip_value(&p, 0) != 0:
                                        break
                                else:
                                    p.pos += 1
                                    ts_us = 0.0
                                    dur_us = 0.0
                                    ph_kind = 0
                                    name_buf.length = 0
                                    pid_tag = zero_tag
                                    tid_tag = zero_tag
                                    ja.has_step_num = 0; ja.has_hlo_op = 0; ja.interesting = 0
                                    ja.step_num = 0; ja.corr_id = -1; ja.dev_ord = 0
                                    ja.arg_name.length = 0; ja.tf_op.length = 0
                                    ja.hlo_op.length = 0; ja.hlo_module.length = 0
                                    ja.module.length = 0; ja.memcpy_det.length = 0
                                    ja.memset_det.length = 0

                                    _skip_ws(&p)
                                    if p.pos < p.size and p.data[p.pos] == 125:
                                        p.pos += 1
                                    else:
                                        while True:
                                            _skip_ws(&p)
                                            if _parse_string(&p, &key, &p.scratch) != 0:
                                                break
                                            _skip_ws(&p)
                                            if p.pos >= p.size or p.data[p.pos] != 58:
                                                p.err = _ERR_JSON
                                                break
                                            p.pos += 1
                                            _skip_ws(&p)
                                            if p.pos >= p.size:
                                                p.err = _ERR_JSON
                                                break

                                            if _sl_eq(key, "ph", 2):
                                                if p.data[p.pos] == 34:
                                                    if _parse_string(&p, &sv, &p.scratch) != 0:
                                                        break
                                                    if sv.length == 1 and sv.ptr[0] == 88:
                                                        ph_kind = 1
                                                    elif sv.length == 1 and sv.ptr[0] == 77:
                                                        ph_kind = 2
                                                    else:
                                                        ph_kind = 0
                                                else:
                                                    ph_kind = 0
                                                    if _skip_value(&p, 0) != 0:
                                                        break
                                            elif _sl_eq(key, "ts", 2):
                                                if _read_time_value(&p, &ts_us) != 0:
                                                    break
                                            elif _sl_eq(key, "dur", 3):
                                                if _read_time_value(&p, &dur_us) != 0:
                                                    break
                                            elif _sl_eq(key, "name", 4):
                                                if _read_jax_scalar_text(&p, &name_buf) != 0:
                                                    break
                                            elif _sl_eq(key, "pid", 3):
                                                if _read_tag_value(&p, &tag_pool, &pid_tag) != 0:
                                                    break
                                            elif _sl_eq(key, "tid", 3):
                                                if _read_tag_value(&p, &tag_pool, &tid_tag) != 0:
                                                    break
                                            elif _sl_eq(key, "args", 4):
                                                if _parse_jax_json_args(&p, &ja) != 0:
                                                    break
                                            else:
                                                if _skip_value(&p, 0) != 0:
                                                    break

                                            _skip_ws(&p)
                                            if p.pos >= p.size:
                                                p.err = _ERR_JSON
                                                break
                                            if p.data[p.pos] == 44:
                                                p.pos += 1
                                                continue
                                            if p.data[p.pos] == 125:
                                                p.pos += 1
                                                break
                                            p.err = _ERR_JSON
                                            break

                                    if p.err != _OK:
                                        break

                                    if ph_kind == 2:  # 'M'
                                        if (
                                            name_buf.length == 12
                                            and memcmp(name_buf.data, b"process_name", 12) == 0
                                        ):
                                            tkey.pid = pid_tag
                                            tkey.tid = zero_tag
                                            th_code = _tp_intern(&thread_pool, tkey)
                                            an_code = _sp_intern(&str_pool, ja.arg_name.data, ja.arg_name.length)
                                            if (
                                                th_code < 0
                                                or an_code < 0
                                                or _i8_push(&m_is_thread, 0) != 0
                                                or _i32_push(&m_thread_idx, th_code) != 0
                                                or _i32_push(&m_name_idx, an_code) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break
                                        elif (
                                            name_buf.length == 11
                                            and memcmp(name_buf.data, b"thread_name", 11) == 0
                                        ):
                                            tkey.pid = pid_tag
                                            tkey.tid = tid_tag
                                            th_code = _tp_intern(&thread_pool, tkey)
                                            an_code = _sp_intern(&str_pool, ja.arg_name.data, ja.arg_name.length)
                                            if (
                                                th_code < 0
                                                or an_code < 0
                                                or _i8_push(&m_is_thread, 1) != 0
                                                or _i32_push(&m_thread_idx, th_code) != 0
                                                or _i32_push(&m_name_idx, an_code) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break
                                    elif ph_kind == 1:  # 'X'
                                        dur_ns = <int64_t>rint(dur_us * 1000.0)
                                        if dur_ns > 0:
                                            start_ns = <int64_t>rint(ts_us * 1000.0)
                                            ncode = _sp_intern(&str_pool, name_buf.data, name_buf.length)
                                            tkey.pid = pid_tag
                                            tkey.tid = tid_tag
                                            th_code = _tp_intern(&thread_pool, tkey)
                                            flags = (
                                                (1 if ja.has_step_num else 0)
                                                | (2 if ja.has_hlo_op else 0)
                                                | (4 if ja.interesting else 0)
                                            )
                                            if ja.interesting:
                                                an_code = (
                                                    _sp_intern(&str_pool, ja.arg_name.data, ja.arg_name.length)
                                                    if ja.arg_name.length > 0
                                                    else empty_code
                                                )
                                                tf_code = (
                                                    _sp_intern(&str_pool, ja.tf_op.data, ja.tf_op.length)
                                                    if ja.tf_op.length > 0
                                                    else empty_code
                                                )
                                                ho_code = (
                                                    _sp_intern(&str_pool, ja.hlo_op.data, ja.hlo_op.length)
                                                    if ja.hlo_op.length > 0
                                                    else empty_code
                                                )
                                                mod_src = &ja.hlo_module if ja.hlo_module.length > 0 else &ja.module
                                                md_code = (
                                                    _sp_intern(&str_pool, mod_src.data, mod_src.length)
                                                    if mod_src.length > 0
                                                    else empty_code
                                                )
                                                det_src = &ja.memcpy_det if ja.memcpy_det.length > 0 else &ja.memset_det
                                                dt_code = (
                                                    _sp_intern(&str_pool, det_src.data, det_src.length)
                                                    if det_src.length > 0
                                                    else empty_code
                                                )
                                            else:
                                                an_code = empty_code
                                                tf_code = empty_code
                                                ho_code = empty_code
                                                md_code = empty_code
                                                dt_code = empty_code
                                            if (
                                                ncode < 0
                                                or th_code < 0
                                                or an_code < 0
                                                or tf_code < 0
                                                or ho_code < 0
                                                or md_code < 0
                                                or dt_code < 0
                                                or _i32_push(&e_name, ncode) != 0
                                                or _i32_push(&e_thread, th_code) != 0
                                                or _i64_push(&e_start, start_ns) != 0
                                                or _i64_push(&e_end, start_ns + dur_ns) != 0
                                                or _i8_push(&e_flags, flags) != 0
                                                or _i64_push(&e_step_num, ja.step_num) != 0
                                                or _i64_push(&e_corr_id, ja.corr_id) != 0
                                                or _i64_push(&e_dev_ord, ja.dev_ord) != 0
                                                or _i32_push(&e_arg_name, an_code) != 0
                                                or _i32_push(&e_tf_op, tf_code) != 0
                                                or _i32_push(&e_hlo_op, ho_code) != 0
                                                or _i32_push(&e_module, md_code) != 0
                                                or _i32_push(&e_details, dt_code) != 0
                                            ):
                                                p.err = _ERR_OOM
                                                break

                                _skip_ws(&p)
                                if p.pos >= p.size:
                                    p.err = _ERR_JSON
                                    break
                                if p.data[p.pos] == 44:
                                    p.pos += 1
                                    continue
                                if p.data[p.pos] == 93:
                                    p.pos += 1
                                    break
                                p.err = _ERR_JSON
                                break

                        if p.err == _OK:
                            _skip_ws(&p)
                            if p.pos != p.size:
                                p.err = _ERR_JSON

            err = p.err

        if err == _ERR_OOM:
            raise MemoryError()
        if err == _ERR_JSON:
            raise ValueError("invalid JSON: malformed JAX JSON event chunk")
        if err == _ERR_TIME_TYPE:
            raise ValueError("ts and dur must be numbers")
        if err == _ERR_TIME_RANGE:
            raise ValueError("ts and dur must be finite and below 4e15 us")

        str_list = _sp_to_list(&str_pool)
        tag_strs = _sp_to_list(&tag_pool)
        threads_list = []
        for ti in range(thread_pool.count):
            threads_list.append(
                (
                    _tag_to_py(&thread_pool.keys[ti].pid, tag_strs),
                    _tag_to_py(&thread_pool.keys[ti].tid, tag_strs),
                )
            )

        return {
            "strings": str_list,
            "threads": threads_list,
            "m_is_thread": _i8_to_np(&m_is_thread),
            "m_thread": _i32_to_np(&m_thread_idx),
            "m_name": _i32_to_np(&m_name_idx),
            "e_name": _i32_to_np(&e_name),
            "e_thread": _i32_to_np(&e_thread),
            "e_start": _i64_to_np(&e_start),
            "e_end": _i64_to_np(&e_end),
            "e_flags": _i8_to_np(&e_flags),
            "e_step_num": _i64_to_np(&e_step_num),
            "e_corr_id": _i64_to_np(&e_corr_id),
            "e_dev_ord": _i64_to_np(&e_dev_ord),
            "e_arg_name": _i32_to_np(&e_arg_name),
            "e_tf_op": _i32_to_np(&e_tf_op),
            "e_hlo_op": _i32_to_np(&e_hlo_op),
            "e_module": _i32_to_np(&e_module),
            "e_details": _i32_to_np(&e_details),
        }
    finally:
        _bb_free(&p.scratch)
        _bb_free(&name_buf)
        _bb_free(&ja.arg_name); _bb_free(&ja.tf_op); _bb_free(&ja.hlo_op)
        _bb_free(&ja.hlo_module); _bb_free(&ja.module)
        _bb_free(&ja.memcpy_det); _bb_free(&ja.memset_det)
        _sp_free(&str_pool); _sp_free(&tag_pool); _tp_free(&thread_pool)
        _i8_free(&m_is_thread); _i32_free(&m_thread_idx); _i32_free(&m_name_idx)
        _i32_free(&e_name); _i32_free(&e_thread)
        _i64_free(&e_start); _i64_free(&e_end); _i8_free(&e_flags)
        _i64_free(&e_step_num); _i64_free(&e_corr_id); _i64_free(&e_dev_ord)
        _i32_free(&e_arg_name); _i32_free(&e_tf_op); _i32_free(&e_hlo_op)
        _i32_free(&e_module); _i32_free(&e_details)
