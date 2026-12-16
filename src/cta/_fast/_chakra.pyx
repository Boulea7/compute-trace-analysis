# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Pure-C Cython zero-copy protobuf wire decoder for Chakra .et traces."""

from libc.math cimport fabs, isfinite
from libc.stdint cimport int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdio cimport snprintf
from libc.stdlib cimport calloc, free, malloc, realloc, strtoll
from libc.string cimport memcmp, memcpy, memset

import numpy as np
cimport numpy as cnp

cnp.import_array()

cdef uint64_t _U32_MAX = 0xFFFFFFFFULL
cdef uint64_t _I32_MAX = 0x7FFFFFFFULL
cdef uint64_t _I32_MIN_MAG = 0x80000000ULL

cdef enum _ChakraErr:
    _CERR_NONE = 0
    _CERR_OOM = 1
    _CERR_META = 2
    _CERR_NODE = 3

cdef struct _WideInt:
    bint is_neg
    uint64_t mag


cdef inline _WideInt _wide_zero() noexcept nogil:
    cdef _WideInt w
    w.is_neg = False
    w.mag = 0
    return w


cdef inline _WideInt _wide_i64(int64_t v) noexcept nogil:
    cdef _WideInt w
    if v < 0:
        w.is_neg = True
        w.mag = (<uint64_t>(-(v + 1))) + 1ULL
    else:
        w.is_neg = False
        w.mag = <uint64_t>v
    return w


cdef inline _WideInt _wide_u64(uint64_t v) noexcept nogil:
    cdef _WideInt w
    w.is_neg = False
    w.mag = v
    return w


cdef inline uint64_t _clamp_u64(_WideInt w) noexcept nogil:
    return 0 if w.is_neg else w.mag


cdef inline uint32_t _clamp_u32(_WideInt w) noexcept nogil:
    if w.is_neg:
        return 0
    return <uint32_t>w.mag if w.mag <= _U32_MAX else <uint32_t>_U32_MAX


cdef inline int32_t _clamp_i32(_WideInt w) noexcept nogil:
    if w.is_neg:
        if w.mag >= _I32_MIN_MAG:
            return <int32_t>(-2147483647 - 1)
        return -(<int32_t>w.mag)
    if w.mag > _I32_MAX:
        return <int32_t>2147483647
    return <int32_t>w.mag


cdef inline size_t _wide_to_buf(_WideInt w, char* buf, size_t cap) noexcept nogil:
    cdef int n
    if w.is_neg:
        n = snprintf(buf, cap, "-%llu", <unsigned long long>w.mag)
    else:
        n = snprintf(buf, cap, "%llu", <unsigned long long>w.mag)
    return <size_t>n if n > 0 else 0


cdef inline _WideInt _text_as_int(
    const unsigned char* s, size_t n
) noexcept nogil:
    cdef char tmp[32]
    cdef char* endptr = NULL
    cdef long long v
    if n == 0 or n > 30:
        return _wide_zero()
    memcpy(tmp, s, n)
    tmp[n] = 0
    v = strtoll(tmp, &endptr, 10)
    if endptr != NULL and endptr[0] == 0:
        return _wide_i64(<int64_t>v)
    return _wide_zero()


cdef inline uint8_t _op_class_of(int64_t node_type) noexcept nogil:
    if node_type == 2 or node_type == 3:  # MEM_LOAD / MEM_STORE
        return 1
    if node_type == 4:  # COMP
        return 2
    if node_type == 5:  # COMM_SEND
        return 3
    if node_type == 6:  # COMM_RECV
        return 4
    if node_type == 7:  # COMM_COLL
        return 5
    if node_type == 8:  # STORAGE
        return 6
    if node_type == 9:  # DATA_OP
        return 7
    return 0


cdef const char* _COLL_NAMES[10]
_COLL_NAMES[0] = "ALL_REDUCE"
_COLL_NAMES[1] = "REDUCE"
_COLL_NAMES[2] = "ALL_GATHER"
_COLL_NAMES[3] = "GATHER"
_COLL_NAMES[4] = "SCATTER"
_COLL_NAMES[5] = "BROADCAST"
_COLL_NAMES[6] = "ALL_TO_ALL"
_COLL_NAMES[7] = "REDUCE_SCATTER"
_COLL_NAMES[8] = "REDUCE_SCATTER_BLOCK"
_COLL_NAMES[9] = "BARRIER"

cdef size_t _COLL_LENS[10]
_COLL_LENS[0] = 10
_COLL_LENS[1] = 6
_COLL_LENS[2] = 10
_COLL_LENS[3] = 6
_COLL_LENS[4] = 7
_COLL_LENS[5] = 9
_COLL_LENS[6] = 10
_COLL_LENS[7] = 14
_COLL_LENS[8] = 20
_COLL_LENS[9] = 7


# ---------------------------------------------------------------------------
# Protobuf wire primitives over raw byte slices (nogil).

cdef inline bint _read_varint(
    const unsigned char* data, size_t end, size_t* pos, uint64_t* out
) noexcept nogil:
    cdef size_t p = pos[0]
    cdef uint64_t result = 0
    cdef int shift = 0
    cdef unsigned char b
    while p < end and shift < 64:
        b = data[p]
        p += 1
        if shift == 63 and (b & 0xFE) != 0:
            return False
        result |= (<uint64_t>(b & 0x7F)) << shift
        if (b & 0x80) == 0:
            pos[0] = p
            out[0] = result
            return True
        shift += 7
    return False


cdef inline uint32_t _read_le32(const unsigned char* p) noexcept nogil:
    return (
        <uint32_t>p[0]
        | ((<uint32_t>p[1]) << 8)
        | ((<uint32_t>p[2]) << 16)
        | ((<uint32_t>p[3]) << 24)
    )


cdef inline uint64_t _read_le64(const unsigned char* p) noexcept nogil:
    return (
        <uint64_t>p[0]
        | ((<uint64_t>p[1]) << 8)
        | ((<uint64_t>p[2]) << 16)
        | ((<uint64_t>p[3]) << 24)
        | ((<uint64_t>p[4]) << 32)
        | ((<uint64_t>p[5]) << 40)
        | ((<uint64_t>p[6]) << 48)
        | ((<uint64_t>p[7]) << 56)
    )


cdef bint _skip_field(
    const unsigned char* data, size_t end, size_t* pos, uint32_t wire
) noexcept nogil:
    cdef uint64_t v = 0
    if wire == 0:
        return _read_varint(data, end, pos, &v)
    if wire == 1:
        if end - pos[0] < 8:
            return False
        pos[0] += 8
        return True
    if wire == 2:
        if not _read_varint(data, end, pos, &v):
            return False
        if v > <uint64_t>(end - pos[0]):
            return False
        pos[0] += <size_t>v
        return True
    if wire == 5:
        if end - pos[0] < 4:
            return False
        pos[0] += 4
        return True
    return False


cdef bint _validate_message(
    const unsigned char* data, size_t start, size_t end
) noexcept nogil:
    cdef size_t pos = start
    cdef uint64_t tag = 0
    cdef uint32_t field_num, wire
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            return False
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            return False
        if not _skip_field(data, end, &pos, wire):
            return False
    return pos == end


# ---------------------------------------------------------------------------
# Pure-C string interner (open-addressing hash table + arena, nogil).

cdef struct _InternSlot:
    uint64_t h
    int32_t code  # -1 = empty


cdef struct _Interner:
    _InternSlot* slots
    size_t slot_cap
    unsigned char* arena
    size_t arena_len
    size_t arena_cap
    size_t* offsets
    size_t* lengths
    size_t count
    size_t item_cap


cdef inline uint64_t _hash_bytes(
    const unsigned char* s, size_t n
) noexcept nogil:
    cdef uint64_t h = 14695981039346656037ULL
    cdef size_t i
    for i in range(n):
        h ^= s[i]
        h *= 1099511628211ULL
    return h


cdef bint _interner_init(_Interner* t) noexcept nogil:
    t.slot_cap = 256
    t.slots = <_InternSlot*>malloc(t.slot_cap * sizeof(_InternSlot))
    t.arena_cap = 4096
    t.arena_len = 0
    t.arena = <unsigned char*>malloc(t.arena_cap)
    t.item_cap = 128
    t.count = 0
    t.offsets = <size_t*>malloc(t.item_cap * sizeof(size_t))
    t.lengths = <size_t*>malloc(t.item_cap * sizeof(size_t))
    if (
        t.slots == NULL
        or t.arena == NULL
        or t.offsets == NULL
        or t.lengths == NULL
    ):
        return False
    cdef size_t i
    for i in range(t.slot_cap):
        t.slots[i].code = -1
        t.slots[i].h = 0
    return True


cdef void _interner_free(_Interner* t) noexcept nogil:
    free(t.slots)
    free(t.arena)
    free(t.offsets)
    free(t.lengths)


cdef bint _interner_rehash(_Interner* t) noexcept nogil:
    cdef size_t new_cap = t.slot_cap * 2
    cdef _InternSlot* ns = <_InternSlot*>malloc(new_cap * sizeof(_InternSlot))
    if ns == NULL:
        return False
    cdef size_t i, mask = new_cap - 1, pos
    for i in range(new_cap):
        ns[i].code = -1
        ns[i].h = 0
    for i in range(t.slot_cap):
        if t.slots[i].code >= 0:
            pos = <size_t>(t.slots[i].h & mask)
            while ns[pos].code >= 0:
                pos = (pos + 1) & mask
            ns[pos] = t.slots[i]
    free(t.slots)
    t.slots = ns
    t.slot_cap = new_cap
    return True


cdef int32_t _interner_intern(
    _Interner* t, const unsigned char* s, size_t n
) noexcept nogil:
    cdef uint64_t h = _hash_bytes(s, n)
    cdef size_t mask, pos, new_cap
    cdef int32_t code
    cdef unsigned char* new_arena
    cdef size_t* new_off
    cdef size_t* new_len

    if (t.count + 1) * 2 >= t.slot_cap:
        if not _interner_rehash(t):
            return -1
    mask = t.slot_cap - 1
    pos = <size_t>(h & mask)
    while t.slots[pos].code >= 0:
        code = t.slots[pos].code
        if (
            t.slots[pos].h == h
            and t.lengths[code] == n
            and (n == 0 or memcmp(t.arena + t.offsets[code], s, n) == 0)
        ):
            return code
        pos = (pos + 1) & mask

    if t.count == t.item_cap:
        new_cap = t.item_cap * 2
        new_off = <size_t*>realloc(t.offsets, new_cap * sizeof(size_t))
        new_len = <size_t*>realloc(t.lengths, new_cap * sizeof(size_t))
        if new_off != NULL:
            t.offsets = new_off
        if new_len != NULL:
            t.lengths = new_len
        if new_off == NULL or new_len == NULL:
            return -1
        t.item_cap = new_cap

    if t.arena_len + n > t.arena_cap:
        new_cap = t.arena_cap * 2
        while new_cap < t.arena_len + n:
            new_cap *= 2
        new_arena = <unsigned char*>realloc(t.arena, new_cap)
        if new_arena == NULL:
            return -1
        t.arena = new_arena
        t.arena_cap = new_cap

    code = <int32_t>t.count
    if n > 0:
        memcpy(t.arena + t.arena_len, s, n)
    t.offsets[code] = t.arena_len
    t.lengths[code] = n
    t.arena_len += n
    t.count += 1
    t.slots[pos].h = h
    t.slots[pos].code = code
    return code


cdef list _interner_to_list(const _Interner* t):
    cdef list out = []
    cdef size_t i
    cdef const char* base = <const char*>t.arena
    for i in range(t.count):
        out.append(
            base[t.offsets[i] : t.offsets[i] + t.lengths[i]].decode(
                "utf-8", "surrogateescape"
            )
        )
    return out


# ---------------------------------------------------------------------------
# Node, AttributeProto and StorageInfo decoders.

cdef struct _NodeAttrs:
    bint comm_type_is_int
    bint comm_type_is_text
    _WideInt comm_type_int
    const unsigned char* comm_type_ptr
    size_t comm_type_len
    bint has_pg_name
    bint pg_name_is_text
    const unsigned char* pg_name_ptr
    size_t pg_name_len
    _WideInt pg_name_int
    bint has_comm_size
    bint has_tensor_size
    bint has_src
    bint has_dst
    _WideInt comm_size
    _WideInt tensor_size
    _WideInt src
    _WideInt dst
    _WideInt tag
    _WideInt num_ops


cdef bint _parse_attr(
    const unsigned char* data,
    size_t start,
    size_t end,
    _NodeAttrs* out,
) noexcept nogil:
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire, u32
    cdef int32_t i32
    cdef int64_t i64
    cdef double dbl
    cdef float flt

    cdef const unsigned char* name_ptr = NULL
    cdef size_t name_len = 0
    # val_kind: 0=none/list, 1=int, 2=float, 3=string, 4=bytes
    cdef int val_kind = 0
    cdef _WideInt int_val = _wide_zero()
    cdef double flt_val = 0.0
    cdef const unsigned char* str_ptr = NULL
    cdef size_t str_len = 0

    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            return False
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            return False
        if field_num == 1 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            name_ptr = data + pos
            name_len = <size_t>v
            pos += <size_t>v
        elif field_num == 3 and wire == 1:  # double_val
            if end - pos < 8:
                return False
            v = _read_le64(data + pos)
            pos += 8
            memcpy(&dbl, &v, 8)
            val_kind = 2
            flt_val = dbl
        elif field_num == 5 and wire == 5:  # float_val
            if end - pos < 4:
                return False
            u32 = _read_le32(data + pos)
            pos += 4
            memcpy(&flt, &u32, 4)
            val_kind = 2
            flt_val = <double>flt
        elif field_num == 7 and wire == 0:  # int32_val
            if not _read_varint(data, end, &pos, &v):
                return False
            i32 = <int32_t>(<uint32_t>v)
            val_kind = 1
            int_val = _wide_i64(<int64_t>i32)
        elif field_num == 9 and wire == 0:  # int64_val
            if not _read_varint(data, end, &pos, &v):
                return False
            val_kind = 1
            int_val = _wide_i64(<int64_t>v)
        elif field_num == 11 and wire == 0:  # uint32_val
            if not _read_varint(data, end, &pos, &v):
                return False
            val_kind = 1
            int_val = _wide_u64(<uint32_t>v)
        elif field_num == 13 and wire == 0:  # uint64_val
            if not _read_varint(data, end, &pos, &v):
                return False
            val_kind = 1
            int_val = _wide_u64(v)
        elif field_num == 15 and wire == 0:  # sint32_val
            if not _read_varint(data, end, &pos, &v):
                return False
            u32 = <uint32_t>v
            i32 = <int32_t>((u32 >> 1) ^ (-(<int32_t>(u32 & 1))))
            val_kind = 1
            int_val = _wide_i64(<int64_t>i32)
        elif field_num == 17 and wire == 0:  # sint64_val
            if not _read_varint(data, end, &pos, &v):
                return False
            i64 = <int64_t>((v >> 1) ^ (<uint64_t>(-(<int64_t>(v & 1)))))
            val_kind = 1
            int_val = _wide_i64(i64)
        elif field_num == 19 and wire == 5:  # fixed32_val
            if end - pos < 4:
                return False
            u32 = _read_le32(data + pos)
            pos += 4
            val_kind = 1
            int_val = _wide_u64(u32)
        elif field_num == 21 and wire == 1:  # fixed64_val
            if end - pos < 8:
                return False
            v = _read_le64(data + pos)
            pos += 8
            val_kind = 1
            int_val = _wide_u64(v)
        elif field_num == 23 and wire == 5:  # sfixed32_val
            if end - pos < 4:
                return False
            u32 = _read_le32(data + pos)
            pos += 4
            val_kind = 1
            int_val = _wide_i64(<int64_t>(<int32_t>u32))
        elif field_num == 25 and wire == 1:  # sfixed64_val
            if end - pos < 8:
                return False
            v = _read_le64(data + pos)
            pos += 8
            val_kind = 1
            int_val = _wide_i64(<int64_t>v)
        elif field_num == 27 and wire == 0:  # bool_val
            if not _read_varint(data, end, &pos, &v):
                return False
            val_kind = 1
            int_val = _wide_u64(1 if v != 0 else 0)
        elif field_num == 29 and wire == 2:  # string_val
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            val_kind = 3
            str_ptr = data + pos
            str_len = <size_t>v
            pos += <size_t>v
        elif field_num == 31 and wire == 2:  # bytes_val
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            val_kind = 4
            str_ptr = data + pos
            str_len = <size_t>v
            pos += <size_t>v
        else:
            if field_num >= 4 and field_num <= 32 and (field_num & 1) == 0:
                val_kind = 0  # oneof replaced by a *List field
            if not _skip_field(data, end, &pos, wire):
                return False

    if name_len < 7 or name_len > 11:
        return True

    cdef _WideInt as_int
    if val_kind == 1:
        as_int = int_val
    elif val_kind == 2:
        if isfinite(flt_val) and fabs(flt_val) < 9.2e18:
            as_int = _wide_i64(<int64_t>flt_val)
        else:
            as_int = _wide_zero()
    elif val_kind == 3 or val_kind == 4:
        as_int = _text_as_int(str_ptr, str_len)
    else:
        as_int = _wide_zero()

    if name_len == 9 and memcmp(name_ptr, b"comm_type", 9) == 0:
        out.comm_type_is_int = (val_kind == 1)
        out.comm_type_is_text = (val_kind == 3)
        out.comm_type_int = int_val if val_kind == 1 else _wide_zero()
        out.comm_type_ptr = str_ptr if val_kind == 3 else NULL
        out.comm_type_len = str_len if val_kind == 3 else 0
    elif name_len == 9 and memcmp(name_ptr, b"comm_size", 9) == 0:
        out.has_comm_size = True
        out.comm_size = as_int
    elif name_len == 11 and memcmp(name_ptr, b"tensor_size", 11) == 0:
        out.has_tensor_size = True
        out.tensor_size = as_int
    elif name_len == 8 and memcmp(name_ptr, b"comm_src", 8) == 0:
        out.has_src = True
        out.src = as_int
    elif name_len == 8 and memcmp(name_ptr, b"comm_dst", 8) == 0:
        out.has_dst = True
        out.dst = as_int
    elif name_len == 8 and memcmp(name_ptr, b"comm_tag", 8) == 0:
        out.tag = as_int
    elif name_len == 7 and memcmp(name_ptr, b"num_ops", 7) == 0:
        out.num_ops = as_int
    elif name_len == 7 and memcmp(name_ptr, b"pg_name", 7) == 0:
        out.has_pg_name = True
        out.pg_name_is_text = (val_kind == 3)
        out.pg_name_ptr = str_ptr if val_kind == 3 else NULL
        out.pg_name_len = str_len if val_kind == 3 else 0
        out.pg_name_int = as_int
    return True


cdef bint _parse_single_u64_field(
    const unsigned char* data,
    size_t start,
    size_t end,
    uint32_t want_field,
    uint64_t* out_val,
) noexcept nogil:
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire
    out_val[0] = 0
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            return False
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            return False
        if field_num == want_field and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                return False
            out_val[0] = v
        else:
            if not _skip_field(data, end, &pos, wire):
                return False
    return pos == end


cdef bint _parse_storage(
    const unsigned char* data, size_t start, size_t end, uint64_t* bytes_out
) noexcept nogil:
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, sub_val = 0
    cdef uint32_t field_num, wire
    bytes_out[0] = 0
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            return False
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            return False
        if field_num == 10 and wire == 2:  # FsOp: size_bytes = field 5
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            if not _parse_single_u64_field(data, pos, pos + <size_t>v, 5, &sub_val):
                return False
            bytes_out[0] = sub_val
            pos += <size_t>v
        elif field_num == 11 and wire == 2:  # PageOp: nr_pages = field 4
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            if not _parse_single_u64_field(data, pos, pos + <size_t>v, 4, &sub_val):
                return False
            bytes_out[0] = sub_val * 4096ULL
            pos += <size_t>v
        elif field_num == 12 and wire == 2:  # BlockOp: nr_sectors = field 5
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return False
            if not _parse_single_u64_field(data, pos, pos + <size_t>v, 5, &sub_val):
                return False
            bytes_out[0] = sub_val * 512ULL
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, wire):
                return False
    return pos == end


cdef struct _U64Vec:
    uint64_t* data
    size_t length
    size_t cap


cdef inline bint _u64vec_push(_U64Vec* vec, uint64_t v) noexcept nogil:
    cdef size_t new_cap
    cdef uint64_t* grown
    if vec.length == vec.cap:
        new_cap = vec.cap * 2 if vec.cap >= 16 else 16
        grown = <uint64_t*>realloc(vec.data, new_cap * sizeof(uint64_t))
        if grown == NULL:
            return False
        vec.data = grown
        vec.cap = new_cap
    vec.data[vec.length] = v
    vec.length += 1
    return True


cdef struct _ChakraBuf:
    uint64_t* node_id
    int32_t* name
    uint8_t* op_class
    int32_t* comm_type
    int32_t* pg_name
    uint64_t* duration_ns
    uint64_t* size_bytes
    uint64_t* num_ops
    int32_t* src_rank
    int32_t* dst_rank
    uint32_t* message_tag
    size_t n_nodes
    size_t node_cap

    uint64_t* edge_src
    uint64_t* edge_dst
    uint8_t* edge_kind
    size_t n_edges
    size_t edge_cap


cdef bint _cbuf_grow_nodes(_ChakraBuf* b) noexcept nogil:
    cdef size_t nc = b.node_cap * 2 if b.node_cap >= 256 else 256
    cdef uint64_t* nid = <uint64_t*>realloc(b.node_id, nc * sizeof(uint64_t))
    cdef int32_t* nm = <int32_t*>realloc(b.name, nc * sizeof(int32_t))
    cdef uint8_t* oc = <uint8_t*>realloc(b.op_class, nc * sizeof(uint8_t))
    cdef int32_t* ct = <int32_t*>realloc(b.comm_type, nc * sizeof(int32_t))
    cdef int32_t* pg = <int32_t*>realloc(b.pg_name, nc * sizeof(int32_t))
    cdef uint64_t* dur = <uint64_t*>realloc(b.duration_ns, nc * sizeof(uint64_t))
    cdef uint64_t* sb = <uint64_t*>realloc(b.size_bytes, nc * sizeof(uint64_t))
    cdef uint64_t* no = <uint64_t*>realloc(b.num_ops, nc * sizeof(uint64_t))
    cdef int32_t* sr = <int32_t*>realloc(b.src_rank, nc * sizeof(int32_t))
    cdef int32_t* dr = <int32_t*>realloc(b.dst_rank, nc * sizeof(int32_t))
    cdef uint32_t* mt = <uint32_t*>realloc(b.message_tag, nc * sizeof(uint32_t))
    if nid != NULL: b.node_id = nid
    if nm != NULL: b.name = nm
    if oc != NULL: b.op_class = oc
    if ct != NULL: b.comm_type = ct
    if pg != NULL: b.pg_name = pg
    if dur != NULL: b.duration_ns = dur
    if sb != NULL: b.size_bytes = sb
    if no != NULL: b.num_ops = no
    if sr != NULL: b.src_rank = sr
    if dr != NULL: b.dst_rank = dr
    if mt != NULL: b.message_tag = mt
    if (
        nid == NULL or nm == NULL or oc == NULL or ct == NULL or pg == NULL
        or dur == NULL or sb == NULL or no == NULL or sr == NULL or dr == NULL
        or mt == NULL
    ):
        return False
    b.node_cap = nc
    return True


cdef bint _cbuf_grow_edges(_ChakraBuf* b, size_t need) noexcept nogil:
    cdef size_t nc = b.edge_cap * 2 if b.edge_cap >= 256 else 256
    while nc < need:
        nc *= 2
    cdef uint64_t* es = <uint64_t*>realloc(b.edge_src, nc * sizeof(uint64_t))
    cdef uint64_t* ed = <uint64_t*>realloc(b.edge_dst, nc * sizeof(uint64_t))
    cdef uint8_t* ek = <uint8_t*>realloc(b.edge_kind, nc * sizeof(uint8_t))
    if es != NULL: b.edge_src = es
    if ed != NULL: b.edge_dst = ed
    if ek != NULL: b.edge_kind = ek
    if es == NULL or ed == NULL or ek == NULL:
        return False
    b.edge_cap = nc
    return True


cdef void _cbuf_free(_ChakraBuf* b) noexcept nogil:
    free(b.node_id)
    free(b.name)
    free(b.op_class)
    free(b.comm_type)
    free(b.pg_name)
    free(b.duration_ns)
    free(b.size_bytes)
    free(b.num_ops)
    free(b.src_rank)
    free(b.dst_rank)
    free(b.message_tag)
    free(b.edge_src)
    free(b.edge_dst)
    free(b.edge_kind)


cdef cnp.ndarray _copy_arr(void* ptr, size_t count, int typenum, size_t itemsize):
    cdef cnp.npy_intp dims[1]
    dims[0] = <cnp.npy_intp>count
    arr = cnp.PyArray_EMPTY(1, dims, typenum, 0)
    if count > 0:
        memcpy(cnp.PyArray_DATA(arr), ptr, count * itemsize)
    return arr


cdef int32_t _resolve_comm_type(
    const _NodeAttrs* at,
    uint8_t op_class,
    _Interner* comm_types,
    unsigned char** up_buf,
    size_t* up_cap,
) noexcept nogil:
    cdef char tmp[40]
    cdef size_t k, n
    cdef unsigned char* grown
    cdef unsigned char ch
    if at.comm_type_is_int:
        if not at.comm_type_int.is_neg and at.comm_type_int.mag < 10:
            k = <size_t>at.comm_type_int.mag
            return _interner_intern(
                comm_types, <const unsigned char*>_COLL_NAMES[k], _COLL_LENS[k]
            )
        memcpy(tmp, b"COLL_", 5)
        n = 5 + _wide_to_buf(at.comm_type_int, tmp + 5, 34)
        return _interner_intern(comm_types, <const unsigned char*>tmp, n)
    if at.comm_type_is_text:
        n = at.comm_type_len
        if n > up_cap[0]:
            grown = <unsigned char*>realloc(up_buf[0], n if n > 64 else 64)
            if grown == NULL:
                return -1
            up_buf[0] = grown
            up_cap[0] = n if n > 64 else 64
        for k in range(n):
            ch = at.comm_type_ptr[k]
            if ch >= 97 and ch <= 122:
                up_buf[0][k] = <unsigned char>(ch - 32)
            else:
                up_buf[0][k] = ch
        return _interner_intern(comm_types, up_buf[0], n)
    if op_class == 3:
        return _interner_intern(comm_types, <const unsigned char*>b"SEND", 4)
    if op_class == 4:
        return _interner_intern(comm_types, <const unsigned char*>b"RECV", 4)
    return _interner_intern(comm_types, <const unsigned char*>b"", 0)


def parse_file(
    const unsigned char[::1] data,
    uint32_t rank,
    str path,
) -> dict[str, object]:
    """Decodes one length-delimited Chakra .et file into local columns without GIL."""
    cdef size_t size = <size_t>data.shape[0]
    if size == 0:
        return {
            "rank": int(rank),
            "names": [],
            "comm_types": [],
            "pg_names": [],
            "node_id": np.empty(0, dtype=np.uint64),
            "name": np.empty(0, dtype=np.int32),
            "op_class": np.empty(0, dtype=np.uint8),
            "comm_type": np.empty(0, dtype=np.int32),
            "pg_name": np.empty(0, dtype=np.int32),
            "duration_ns": np.empty(0, dtype=np.uint64),
            "size_bytes": np.empty(0, dtype=np.uint64),
            "num_ops": np.empty(0, dtype=np.uint64),
            "src_rank": np.empty(0, dtype=np.int32),
            "dst_rank": np.empty(0, dtype=np.int32),
            "message_tag": np.empty(0, dtype=np.uint32),
            "edge_src": np.empty(0, dtype=np.uint64),
            "edge_dst": np.empty(0, dtype=np.uint64),
            "edge_kind": np.empty(0, dtype=np.uint8),
        }

    cdef const unsigned char* raw = &data[0]
    cdef _ChakraBuf buf
    memset(&buf, 0, sizeof(_ChakraBuf))
    cdef _Interner names_tab, comm_tab, pg_tab
    memset(&names_tab, 0, sizeof(_Interner))
    memset(&comm_tab, 0, sizeof(_Interner))
    memset(&pg_tab, 0, sizeof(_Interner))
    cdef _U64Vec data_deps, ctrl_deps
    memset(&data_deps, 0, sizeof(_U64Vec))
    memset(&ctrl_deps, 0, sizeof(_U64Vec))
    cdef unsigned char* up_buf = NULL
    cdef size_t up_cap = 0

    if (
        not _interner_init(&names_tab)
        or not _interner_init(&comm_tab)
        or not _interner_init(&pg_tab)
    ):
        _interner_free(&names_tab)
        _interner_free(&comm_tab)
        _interner_free(&pg_tab)
        raise MemoryError()

    cdef int err = _CERR_NONE
    cdef size_t pos = 0, msg_end, npos, sub_end, i, idx
    cdef uint64_t msg_len = 0, tag = 0, v = 0
    cdef uint32_t field_num, wire
    cdef uint64_t node_id, dur_us, storage_b, size_b
    cdef int64_t node_type
    cdef uint8_t op_class
    cdef const unsigned char* node_name_ptr
    cdef size_t node_name_len
    cdef _NodeAttrs attrs
    cdef _WideInt chosen_size, def_src, def_dst
    cdef int32_t name_code, ct_code, pg_code
    cdef char pg_tmp[40]
    cdef size_t pg_tmp_len

    try:
        with nogil:
            # 1. GlobalMetadata delimited message.
            if not _read_varint(raw, size, &pos, &msg_len) or msg_len > <uint64_t>(size - pos):
                err = _CERR_META
            else:
                msg_end = pos + <size_t>msg_len
                if not _validate_message(raw, pos, msg_end):
                    err = _CERR_META
                pos = msg_end

            # 2. Repeated delimited Node messages until EOF.
            while err == _CERR_NONE and pos < size:
                if not _read_varint(raw, size, &pos, &msg_len) or msg_len > <uint64_t>(size - pos):
                    err = _CERR_NODE
                    break
                msg_end = pos + <size_t>msg_len
                npos = pos
                pos = msg_end

                node_id = 0
                node_name_ptr = <const unsigned char*>b""
                node_name_len = 0
                node_type = 0
                dur_us = 0
                storage_b = 0
                data_deps.length = 0
                ctrl_deps.length = 0
                memset(&attrs, 0, sizeof(_NodeAttrs))

                while npos < msg_end:
                    if not _read_varint(raw, msg_end, &npos, &tag):
                        err = _CERR_NODE
                        break
                    field_num = <uint32_t>(tag >> 3)
                    wire = <uint32_t>(tag & 7)
                    if field_num == 0:
                        err = _CERR_NODE
                        break
                    if field_num == 1 and wire == 0:  # id
                        if not _read_varint(raw, msg_end, &npos, &node_id):
                            err = _CERR_NODE
                            break
                    elif field_num == 2 and wire == 2:  # name
                        if not _read_varint(raw, msg_end, &npos, &v) or v > <uint64_t>(msg_end - npos):
                            err = _CERR_NODE
                            break
                        node_name_ptr = raw + npos
                        node_name_len = <size_t>v
                        npos += <size_t>v
                    elif field_num == 3 and wire == 0:  # type
                        if not _read_varint(raw, msg_end, &npos, &v):
                            err = _CERR_NODE
                            break
                        node_type = <int64_t>(<int32_t>(<uint32_t>v))
                    elif field_num == 4 and wire == 0:  # ctrl_deps unpacked
                        if not _read_varint(raw, msg_end, &npos, &v):
                            err = _CERR_NODE
                            break
                        if not _u64vec_push(&ctrl_deps, v):
                            err = _CERR_OOM
                            break
                    elif field_num == 4 and wire == 2:  # ctrl_deps packed
                        if not _read_varint(raw, msg_end, &npos, &v) or v > <uint64_t>(msg_end - npos):
                            err = _CERR_NODE
                            break
                        sub_end = npos + <size_t>v
                        while npos < sub_end:
                            if not _read_varint(raw, sub_end, &npos, &v):
                                err = _CERR_NODE
                                break
                            if not _u64vec_push(&ctrl_deps, v):
                                err = _CERR_OOM
                                break
                        if err != _CERR_NONE:
                            break
                    elif field_num == 5 and wire == 0:  # data_deps unpacked
                        if not _read_varint(raw, msg_end, &npos, &v):
                            err = _CERR_NODE
                            break
                        if not _u64vec_push(&data_deps, v):
                            err = _CERR_OOM
                            break
                    elif field_num == 5 and wire == 2:  # data_deps packed
                        if not _read_varint(raw, msg_end, &npos, &v) or v > <uint64_t>(msg_end - npos):
                            err = _CERR_NODE
                            break
                        sub_end = npos + <size_t>v
                        while npos < sub_end:
                            if not _read_varint(raw, sub_end, &npos, &v):
                                err = _CERR_NODE
                                break
                            if not _u64vec_push(&data_deps, v):
                                err = _CERR_OOM
                                break
                        if err != _CERR_NONE:
                            break
                    elif field_num == 7 and wire == 0:  # duration_micros
                        if not _read_varint(raw, msg_end, &npos, &dur_us):
                            err = _CERR_NODE
                            break
                    elif field_num == 10 and wire == 2:  # attr
                        if not _read_varint(raw, msg_end, &npos, &v) or v > <uint64_t>(msg_end - npos):
                            err = _CERR_NODE
                            break
                        if not _parse_attr(raw, npos, npos + <size_t>v, &attrs):
                            err = _CERR_NODE
                            break
                        npos += <size_t>v
                    elif field_num == 11 and wire == 2:  # storage
                        if not _read_varint(raw, msg_end, &npos, &v) or v > <uint64_t>(msg_end - npos):
                            err = _CERR_NODE
                            break
                        if not _parse_storage(raw, npos, npos + <size_t>v, &storage_b):
                            err = _CERR_NODE
                            break
                        npos += <size_t>v
                    else:
                        if not _skip_field(raw, msg_end, &npos, wire):
                            err = _CERR_NODE
                            break

                if err != _CERR_NONE:
                    break

                op_class = _op_class_of(node_type)
                if attrs.has_comm_size:
                    chosen_size = attrs.comm_size
                elif attrs.has_tensor_size:
                    chosen_size = attrs.tensor_size
                else:
                    chosen_size = _wide_zero()
                size_b = _clamp_u64(chosen_size)
                if node_type == 8 and size_b == 0:
                    size_b = storage_b

                def_src = _wide_u64(rank) if op_class == 3 else _wide_i64(-1)
                def_dst = _wide_u64(rank) if op_class == 4 else _wide_i64(-1)

                name_code = _interner_intern(&names_tab, node_name_ptr, node_name_len)
                ct_code = _resolve_comm_type(&attrs, op_class, &comm_tab, &up_buf, &up_cap)
                if not attrs.has_pg_name:
                    pg_code = _interner_intern(&pg_tab, <const unsigned char*>b"", 0)
                elif attrs.pg_name_is_text:
                    pg_code = _interner_intern(&pg_tab, attrs.pg_name_ptr, attrs.pg_name_len)
                else:
                    pg_tmp_len = _wide_to_buf(attrs.pg_name_int, pg_tmp, 40)
                    pg_code = _interner_intern(&pg_tab, <const unsigned char*>pg_tmp, pg_tmp_len)

                if name_code < 0 or ct_code < 0 or pg_code < 0:
                    err = _CERR_OOM
                    break
                if buf.n_nodes == buf.node_cap:
                    if not _cbuf_grow_nodes(&buf):
                        err = _CERR_OOM
                        break
                idx = buf.n_nodes
                buf.node_id[idx] = node_id
                buf.name[idx] = name_code
                buf.op_class[idx] = op_class
                buf.comm_type[idx] = ct_code
                buf.pg_name[idx] = pg_code
                buf.duration_ns[idx] = dur_us * 1000ULL
                buf.size_bytes[idx] = size_b
                buf.src_rank[idx] = _clamp_i32(attrs.src if attrs.has_src else def_src)
                buf.dst_rank[idx] = _clamp_i32(attrs.dst if attrs.has_dst else def_dst)
                buf.message_tag[idx] = _clamp_u32(attrs.tag)
                buf.num_ops[idx] = _clamp_u64(attrs.num_ops)
                buf.n_nodes += 1

                if data_deps.length + ctrl_deps.length > 0:
                    if buf.n_edges + data_deps.length + ctrl_deps.length > buf.edge_cap:
                        if not _cbuf_grow_edges(
                            &buf, buf.n_edges + data_deps.length + ctrl_deps.length
                        ):
                            err = _CERR_OOM
                            break
                    for i in range(data_deps.length):
                        idx = buf.n_edges
                        buf.edge_src[idx] = data_deps.data[i]
                        buf.edge_dst[idx] = node_id
                        buf.edge_kind[idx] = 0
                        buf.n_edges += 1
                    for i in range(ctrl_deps.length):
                        idx = buf.n_edges
                        buf.edge_src[idx] = ctrl_deps.data[i]
                        buf.edge_dst[idx] = node_id
                        buf.edge_kind[idx] = 1
                        buf.n_edges += 1

        if err == _CERR_OOM:
            raise MemoryError()
        if err == _CERR_META:
            raise ValueError(f"{path}: truncated or corrupt Chakra metadata")
        if err == _CERR_NODE:
            raise ValueError(f"{path}: truncated or corrupt Chakra node")

        return {
            "rank": int(rank),
            "names": _interner_to_list(&names_tab),
            "comm_types": _interner_to_list(&comm_tab),
            "pg_names": _interner_to_list(&pg_tab),
            "node_id": _copy_arr(buf.node_id, buf.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "name": _copy_arr(buf.name, buf.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "op_class": _copy_arr(buf.op_class, buf.n_nodes, cnp.NPY_UINT8, sizeof(uint8_t)),
            "comm_type": _copy_arr(buf.comm_type, buf.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "pg_name": _copy_arr(buf.pg_name, buf.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "duration_ns": _copy_arr(buf.duration_ns, buf.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "size_bytes": _copy_arr(buf.size_bytes, buf.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "num_ops": _copy_arr(buf.num_ops, buf.n_nodes, cnp.NPY_UINT64, sizeof(uint64_t)),
            "src_rank": _copy_arr(buf.src_rank, buf.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "dst_rank": _copy_arr(buf.dst_rank, buf.n_nodes, cnp.NPY_INT32, sizeof(int32_t)),
            "message_tag": _copy_arr(buf.message_tag, buf.n_nodes, cnp.NPY_UINT32, sizeof(uint32_t)),
            "edge_src": _copy_arr(buf.edge_src, buf.n_edges, cnp.NPY_UINT64, sizeof(uint64_t)),
            "edge_dst": _copy_arr(buf.edge_dst, buf.n_edges, cnp.NPY_UINT64, sizeof(uint64_t)),
            "edge_kind": _copy_arr(buf.edge_kind, buf.n_edges, cnp.NPY_UINT8, sizeof(uint8_t)),
        }
    finally:
        _cbuf_free(&buf)
        _interner_free(&names_tab)
        _interner_free(&comm_tab)
        _interner_free(&pg_tab)
        free(data_deps.data)
        free(ctrl_deps.data)
        free(up_buf)
