# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Pure-C Cython protobuf wire decoders for JAX XPlane and Perfetto traces."""

from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdio cimport snprintf
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcmp, memcpy

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.unicode cimport PyUnicode_DecodeUTF8

import numpy as np

cdef uint64_t _I64_MAX_U = 0x7FFFFFFFFFFFFFFFULL


cdef inline bint _read_varint(
    const unsigned char* data, size_t end, size_t* pos, uint64_t* out
) noexcept nogil:
    cdef size_t p = pos[0]
    cdef uint64_t val = 0
    cdef int shift = 0
    cdef unsigned char b
    while p < end and shift < 64:
        b = data[p]
        p += 1
        if shift == 63 and (b & 0xFE) != 0:
            return False
        val |= (<uint64_t>(b & 0x7F)) << shift
        if (b & 0x80) == 0:
            pos[0] = p
            out[0] = val
            return True
        shift += 7
    return False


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


cdef inline bint _skip_field(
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


cdef inline str _decode_utf8(const unsigned char* p, size_t n):
    if n == 0:
        return ""
    return PyUnicode_DecodeUTF8(<const char*>p, <Py_ssize_t>n, "surrogateescape")


cdef inline int64_t _ps_to_ns(int64_t ps) noexcept nogil:
    """Exact 64-bit picoseconds to nanoseconds, round half to even."""
    cdef int64_t q = ps / 1000
    cdef int64_t r = ps % 1000
    if r > 500 or (r == 500 and (q & 1)):
        q += 1
    elif r < -500 or (r == -500 and (q & 1)):
        q -= 1
    return q


# ---------------------------------------------------------------------------
# Streaming top-level protobuf length-delimited frame splitter (nogil).

cdef enum _FrameState:
    _FS_TAG = 0
    _FS_LEN = 1
    _FS_PAYLOAD = 2
    _FS_SKIP_VARINT = 3
    _FS_SKIP_LEN = 4
    _FS_SKIP_BYTES = 5


cdef class ProtoFrameSplitter:
    """Extracts repeated length-delimited submessages of ``target_field``."""

    cdef uint32_t target_field
    cdef int state
    cdef uint64_t varint_acc
    cdef int varint_shift
    cdef uint64_t remaining
    cdef unsigned char* payload
    cdef size_t payload_len
    cdef size_t payload_cap

    def __cinit__(self, uint32_t target_field) -> None:
        self.target_field = target_field
        self.state = _FS_TAG
        self.varint_acc = 0
        self.varint_shift = 0
        self.remaining = 0
        self.payload = NULL
        self.payload_len = 0
        self.payload_cap = 0

    def __dealloc__(self) -> None:
        free(self.payload)

    cdef inline bint _ensure_payload(self, size_t need) noexcept nogil:
        cdef unsigned char* grown
        cdef size_t new_cap
        if need <= self.payload_cap:
            return True
        new_cap = self.payload_cap * 2 if self.payload_cap >= 1024 else 1024
        while new_cap < need:
            new_cap *= 2
        grown = <unsigned char*>realloc(self.payload, new_cap)
        if grown == NULL:
            return False
        self.payload = grown
        self.payload_cap = new_cap
        return True

    def feed(self, const unsigned char[::1] block) -> list[bytes]:
        """Feeds bytes and returns complete submessage payloads."""
        cdef size_t n = <size_t>block.shape[0]
        if n == 0:
            return []
        cdef const unsigned char* data = &block[0]
        cdef size_t pos = 0, take
        cdef unsigned char b
        cdef uint64_t tag, v
        cdef uint32_t field_num, wire
        cdef list out = []
        cdef int err = 0
        cdef bint emit_now = False

        while pos < n:
            emit_now = False
            with nogil:
                while pos < n:
                    if self.state == _FS_TAG:
                        b = data[pos]
                        pos += 1
                        if self.varint_shift == 63 and (b & 0xFE) != 0:
                            err = 2  # varint overflow
                            break
                        self.varint_acc |= (<uint64_t>(b & 0x7F)) << self.varint_shift
                        if (b & 0x80) == 0:
                            tag = self.varint_acc
                            self.varint_acc = 0
                            self.varint_shift = 0
                            field_num = <uint32_t>(tag >> 3)
                            wire = <uint32_t>(tag & 7)
                            if field_num == 0:
                                err = 3  # field 0
                                break
                            if field_num == self.target_field and wire == 2:
                                self.state = _FS_LEN
                            elif wire == 0:
                                self.state = _FS_SKIP_VARINT
                            elif wire == 1:
                                self.remaining = 8
                                self.state = _FS_SKIP_BYTES
                            elif wire == 2:
                                self.state = _FS_SKIP_LEN
                            elif wire == 5:
                                self.remaining = 4
                                self.state = _FS_SKIP_BYTES
                            else:
                                err = 4  # unsupported wire
                                break
                        else:
                            self.varint_shift += 7
                            if self.varint_shift >= 64:
                                err = 2
                                break
                    elif self.state == _FS_LEN:
                        b = data[pos]
                        pos += 1
                        if self.varint_shift == 63 and (b & 0xFE) != 0:
                            err = 2
                            break
                        self.varint_acc |= (<uint64_t>(b & 0x7F)) << self.varint_shift
                        if (b & 0x80) == 0:
                            v = self.varint_acc
                            self.varint_acc = 0
                            self.varint_shift = 0
                            if v > 0x7FFFFFFFULL:
                                err = 5  # > 2 GiB
                                break
                            self.remaining = v
                            self.payload_len = 0
                            if v == 0:
                                self.state = _FS_TAG
                                emit_now = True
                                break
                            if not self._ensure_payload(<size_t>v):
                                err = 1
                                break
                            self.state = _FS_PAYLOAD
                        else:
                            self.varint_shift += 7
                            if self.varint_shift >= 64:
                                err = 2
                                break
                    elif self.state == _FS_PAYLOAD:
                        take = n - pos
                        if <uint64_t>take > self.remaining:
                            take = <size_t>self.remaining
                        memcpy(self.payload + self.payload_len, data + pos, take)
                        self.payload_len += take
                        pos += take
                        self.remaining -= take
                        if self.remaining == 0:
                            self.state = _FS_TAG
                            emit_now = True
                            break
                    elif self.state == _FS_SKIP_VARINT:
                        b = data[pos]
                        pos += 1
                        if self.varint_shift == 63 and (b & 0xFE) != 0:
                            err = 2
                            break
                        if (b & 0x80) == 0:
                            self.varint_acc = 0
                            self.varint_shift = 0
                            self.state = _FS_TAG
                        else:
                            self.varint_shift += 7
                            if self.varint_shift >= 64:
                                err = 2
                                break
                    elif self.state == _FS_SKIP_LEN:
                        b = data[pos]
                        pos += 1
                        if self.varint_shift == 63 and (b & 0xFE) != 0:
                            err = 2
                            break
                        self.varint_acc |= (<uint64_t>(b & 0x7F)) << self.varint_shift
                        if (b & 0x80) == 0:
                            self.remaining = self.varint_acc
                            self.varint_acc = 0
                            self.varint_shift = 0
                            self.state = _FS_TAG if self.remaining == 0 else _FS_SKIP_BYTES
                        else:
                            self.varint_shift += 7
                            if self.varint_shift >= 64:
                                err = 2
                                break
                    elif self.state == _FS_SKIP_BYTES:
                        take = n - pos
                        if <uint64_t>take > self.remaining:
                            take = <size_t>self.remaining
                        pos += take
                        self.remaining -= take
                        if self.remaining == 0:
                            self.state = _FS_TAG

            if err == 1:
                raise MemoryError()
            if err == 2:
                raise ValueError("malformed protobuf varint")
            if err == 3:
                raise ValueError("invalid protobuf tag (field 0)")
            if err == 4:
                raise ValueError("unsupported protobuf wire type")
            if err == 5:
                raise ValueError("protobuf submessage exceeds 2 GiB")
            if emit_now:
                out.append(
                    PyBytes_FromStringAndSize(
                        <const char*>self.payload, <Py_ssize_t>self.payload_len
                    )
                )
        return out

    def finish(self) -> None:
        """Raises ValueError if the stream ended mid-tag or mid-payload."""
        if self.state != _FS_TAG or self.varint_shift != 0:
            raise ValueError("truncated protobuf payload")


# ---------------------------------------------------------------------------
# XPlane wire decoder.
# Decodes one XPlane message into structured Python dicts/tuples fast in C.

cdef tuple _decode_xstat(
    const unsigned char* data, size_t start, size_t end
):
    """Decodes one XStat -> (metadata_id, value_kind, value)."""
    # value_kind: 0=none, 1=double, 2=uint64, 3=int64, 4=str, 5=bytes, 6=ref
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, u64_val = 0
    cdef int64_t meta_id = 0, i64_val = 0
    cdef double dbl_val = 0.0
    cdef const unsigned char* s_ptr = NULL
    cdef size_t s_len = 0
    cdef int kind = 0
    cdef uint32_t field_num, wire
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 1 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            meta_id = <int64_t>v
        elif field_num == 2 and wire == 1:
            if end - pos < 8:
                raise ValueError("invalid XPlane protobuf")
            v = _read_le64(data + pos)
            pos += 8
            memcpy(&dbl_val, &v, 8)
            kind = 1
        elif field_num == 3 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            u64_val = v
            kind = 2
        elif field_num == 4 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            i64_val = <int64_t>v
            kind = 3
        elif field_num == 5 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            s_ptr = data + pos
            s_len = <size_t>v
            pos += <size_t>v
            kind = 4
        elif field_num == 6 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            s_ptr = data + pos
            s_len = <size_t>v
            pos += <size_t>v
            kind = 5
        elif field_num == 7 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            u64_val = v
            kind = 6
        else:
            if not _skip_field(data, end, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    if kind == 1:
        return (meta_id, 1, dbl_val)
    if kind == 2:
        return (meta_id, 2, u64_val)
    if kind == 3:
        return (meta_id, 3, i64_val)
    if kind == 4 or kind == 5:
        return (meta_id, kind, _decode_utf8(s_ptr, s_len))
    if kind == 6:
        return (meta_id, 6, u64_val)
    return (meta_id, 0, None)


cdef tuple _decode_xevent_meta(
    const unsigned char* data, size_t start, size_t end
):
    """Decodes XEventMetadata -> (name, display_name, stats_list)."""
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire
    cdef const unsigned char* name_ptr = NULL
    cdef size_t name_len = 0
    cdef const unsigned char* disp_ptr = NULL
    cdef size_t disp_len = 0
    cdef list stats = []
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 2 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            name_ptr = data + pos
            name_len = <size_t>v
            pos += <size_t>v
        elif field_num == 3 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            disp_ptr = data + pos
            disp_len = <size_t>v
            pos += <size_t>v
        elif field_num == 5 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            stats.append(_decode_xstat(data, pos, pos + <size_t>v))
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    return (_decode_utf8(name_ptr, name_len), _decode_utf8(disp_ptr, disp_len), stats)


cdef str _decode_xstat_meta_name(
    const unsigned char* data, size_t start, size_t end
):
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire
    cdef const unsigned char* name_ptr = NULL
    cdef size_t name_len = 0
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 2 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            name_ptr = data + pos
            name_len = <size_t>v
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    return _decode_utf8(name_ptr, name_len)


cdef tuple _decode_xevent(
    const unsigned char* data, size_t start, size_t end
):
    """Decodes XEvent -> (is_occurrences, metadata_id, offset_ns, dur_ns, stats)."""
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire
    cdef int64_t meta_id = 0, offset_ps = 0, dur_ps = 0
    cdef bint is_occ = False
    cdef list stats = []
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 1 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            meta_id = <int64_t>v
        elif field_num == 2 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            offset_ps = <int64_t>v
            is_occ = False
        elif field_num == 3 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            dur_ps = <int64_t>v
        elif field_num == 4 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            stats.append(_decode_xstat(data, pos, pos + <size_t>v))
            pos += <size_t>v
        elif field_num == 5 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            is_occ = True
        else:
            if not _skip_field(data, end, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    return (is_occ, meta_id, _ps_to_ns(offset_ps), _ps_to_ns(dur_ps), stats)


cdef tuple _decode_xline(
    const unsigned char* data, size_t start, size_t end
):
    """Decodes XLine -> (id, name, display_name, timestamp_ns, events)."""
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0
    cdef uint32_t field_num, wire
    cdef int64_t line_id = 0, ts_ns = 0
    cdef const unsigned char* name_ptr = NULL
    cdef size_t name_len = 0
    cdef const unsigned char* disp_ptr = NULL
    cdef size_t disp_len = 0
    cdef list events = []
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 1 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            line_id = <int64_t>v
        elif field_num == 2 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            name_ptr = data + pos
            name_len = <size_t>v
            pos += <size_t>v
        elif field_num == 3 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid XPlane protobuf")
            ts_ns = <int64_t>v
        elif field_num == 4 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            events.append(_decode_xevent(data, pos, pos + <size_t>v))
            pos += <size_t>v
        elif field_num == 11 and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid XPlane protobuf")
            disp_ptr = data + pos
            disp_len = <size_t>v
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    return (
        line_id,
        _decode_utf8(name_ptr, name_len),
        _decode_utf8(disp_ptr, disp_len),
        ts_ns,
        events,
    )


def decode_xplane(const unsigned char[::1] payload) -> tuple[str, list, dict, dict]:
    """Decodes one serialized XPlane protobuf into (name, lines, ev_meta, stat_meta)."""
    cdef size_t size = <size_t>payload.shape[0]
    if size == 0:
        return ("", [], {}, {})
    cdef const unsigned char* data = &payload[0]
    cdef size_t pos = 0, epos, eend
    cdef uint64_t tag = 0, v = 0, etag = 0, ev_len = 0
    cdef uint32_t field_num, wire, ef, ew
    cdef const unsigned char* name_ptr = NULL
    cdef size_t name_len = 0
    cdef list lines = []
    cdef dict event_meta = {}
    cdef dict stat_meta = {}
    cdef int64_t map_key
    cdef tuple em_val
    cdef str sm_val

    while pos < size:
        if not _read_varint(data, size, &pos, &tag):
            raise ValueError("invalid XPlane protobuf")
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            raise ValueError("invalid XPlane protobuf")
        if field_num == 2 and wire == 2:
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid XPlane protobuf")
            name_ptr = data + pos
            name_len = <size_t>v
            pos += <size_t>v
        elif field_num == 3 and wire == 2:
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid XPlane protobuf")
            lines.append(_decode_xline(data, pos, pos + <size_t>v))
            pos += <size_t>v
        elif field_num == 4 and wire == 2:
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid XPlane protobuf")
            epos = pos
            eend = pos + <size_t>v
            pos = eend
            map_key = 0
            em_val = ("", "", [])
            while epos < eend:
                if not _read_varint(data, eend, &epos, &etag):
                    raise ValueError("invalid XPlane protobuf")
                ef = <uint32_t>(etag >> 3)
                ew = <uint32_t>(etag & 7)
                if ef == 0:
                    raise ValueError("invalid XPlane protobuf")
                if ef == 1 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev_len):
                        raise ValueError("invalid XPlane protobuf")
                    map_key = <int64_t>ev_len
                elif ef == 2 and ew == 2:
                    if not _read_varint(data, eend, &epos, &ev_len) or ev_len > <uint64_t>(eend - epos):
                        raise ValueError("invalid XPlane protobuf")
                    em_val = _decode_xevent_meta(data, epos, epos + <size_t>ev_len)
                    epos += <size_t>ev_len
                else:
                    if not _skip_field(data, eend, &epos, ew):
                        raise ValueError("invalid XPlane protobuf")
            event_meta[map_key] = em_val
        elif field_num == 5 and wire == 2:
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid XPlane protobuf")
            epos = pos
            eend = pos + <size_t>v
            pos = eend
            map_key = 0
            sm_val = ""
            while epos < eend:
                if not _read_varint(data, eend, &epos, &etag):
                    raise ValueError("invalid XPlane protobuf")
                ef = <uint32_t>(etag >> 3)
                ew = <uint32_t>(etag & 7)
                if ef == 0:
                    raise ValueError("invalid XPlane protobuf")
                if ef == 1 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev_len):
                        raise ValueError("invalid XPlane protobuf")
                    map_key = <int64_t>ev_len
                elif ef == 2 and ew == 2:
                    if not _read_varint(data, eend, &epos, &ev_len) or ev_len > <uint64_t>(eend - epos):
                        raise ValueError("invalid XPlane protobuf")
                    sm_val = _decode_xstat_meta_name(data, epos, epos + <size_t>ev_len)
                    epos += <size_t>ev_len
                else:
                    if not _skip_field(data, eend, &epos, ew):
                        raise ValueError("invalid XPlane protobuf")
            stat_meta[map_key] = sm_val
        else:
            if not _skip_field(data, size, &pos, wire):
                raise ValueError("invalid XPlane protobuf")
    return (_decode_utf8(name_ptr, name_len), lines, event_meta, stat_meta)


# ---------------------------------------------------------------------------
# Perfetto TracePacket wire decoder.

cdef tuple _decode_iid_name(
    const unsigned char* data, size_t start, size_t end
):
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, iid = 0
    cdef uint32_t f, w
    cdef bint has_iid = False, has_name = False
    cdef const unsigned char* ptr = NULL
    cdef size_t slen = 0
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 0:
            if not _read_varint(data, end, &pos, &iid):
                raise ValueError("invalid Perfetto protobuf")
            has_iid = True
        elif f == 2 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            ptr = data + pos
            slen = <size_t>v
            pos += <size_t>v
            has_name = True
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    return (has_iid, iid, has_name, _decode_utf8(ptr, slen))


cdef tuple _decode_debug_ann(
    const unsigned char* data, size_t start, size_t end, int depth
):
    """Decodes DebugAnnotation -> (name_or_None, name_iid_or_None, vkind, val, dict_entries)."""
    # vkind: 0=none, 1=bool, 2=uint, 3=int, 4=double, 5=str, 6=json, 7=str_iid
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, uval = 0, name_iid = 0
    cdef int64_t ival = 0
    cdef double dval = 0.0
    cdef bint bval = False, has_name = False, has_name_iid = False
    cdef const unsigned char* nptr = NULL
    cdef size_t nlen = 0
    cdef const unsigned char* sptr = NULL
    cdef size_t slen = 0
    cdef int vkind = 0
    cdef uint32_t f, w
    cdef list entries = []
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 0:
            if not _read_varint(data, end, &pos, &name_iid):
                raise ValueError("invalid Perfetto protobuf")
            has_name_iid = True
            has_name = False
        elif f == 10 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            nptr = data + pos
            nlen = <size_t>v
            pos += <size_t>v
            has_name = True
            has_name_iid = False
        elif f == 2 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            bval = v != 0
            vkind = 1
        elif f == 3 and w == 0:
            if not _read_varint(data, end, &pos, &uval):
                raise ValueError("invalid Perfetto protobuf")
            vkind = 2
        elif f == 4 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            ival = <int64_t>v
            vkind = 3
        elif f == 5 and w == 1:
            if end - pos < 8:
                raise ValueError("invalid Perfetto protobuf")
            v = _read_le64(data + pos)
            pos += 8
            memcpy(&dval, &v, 8)
            vkind = 4
        elif f == 6 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            sptr = data + pos
            slen = <size_t>v
            pos += <size_t>v
            vkind = 5
        elif f == 7 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            vkind = 0
        elif f == 9 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            sptr = data + pos
            slen = <size_t>v
            pos += <size_t>v
            vkind = 6
        elif f == 17 and w == 0:
            if not _read_varint(data, end, &pos, &uval):
                raise ValueError("invalid Perfetto protobuf")
            vkind = 7
        elif f == 11 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            if depth < 9:
                entries.append(_decode_debug_ann(data, pos, pos + <size_t>v, depth + 1))
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    name_obj = _decode_utf8(nptr, nlen) if has_name else None
    iid_obj = name_iid if has_name_iid else None
    val_obj: object = None
    if vkind == 1:
        val_obj = bval
    elif vkind == 2 or vkind == 7:
        val_obj = uval
    elif vkind == 3:
        val_obj = ival
    elif vkind == 4:
        val_obj = dval
    elif vkind == 5 or vkind == 6:
        val_obj = _decode_utf8(sptr, slen)
    return (name_obj, iid_obj, vkind, val_obj, entries)


cdef dict _decode_track_descriptor(
    const unsigned char* data, size_t start, size_t end
):
    cdef size_t pos = start, spos, send
    cdef uint64_t tag = 0, v = 0, stag = 0, sv = 0
    cdef uint32_t f, w, sf, sw
    cdef dict out = {}
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["uuid"] = v
        elif f == 5 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["parent_uuid"] = v
        elif f == 2 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["name"] = _decode_utf8(data + pos, <size_t>v)
            pos += <size_t>v
        elif f == 10 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["static_name"] = _decode_utf8(data + pos, <size_t>v)
            pos += <size_t>v
        elif f == 3 and w == 2:  # ProcessDescriptor
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            spos = pos
            send = pos + <size_t>v
            pos = send
            out["has_process"] = True
            while spos < send:
                if not _read_varint(data, send, &spos, &stag):
                    raise ValueError("invalid Perfetto protobuf")
                sf = <uint32_t>(stag >> 3)
                sw = <uint32_t>(stag & 7)
                if sf == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if sf == 1 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    out["pid"] = <int32_t>(<uint32_t>sv)
                elif sf == 6 and sw == 2:
                    if not _read_varint(data, send, &spos, &sv) or sv > <uint64_t>(send - spos):
                        raise ValueError("invalid Perfetto protobuf")
                    out["process_name"] = _decode_utf8(data + spos, <size_t>sv)
                    spos += <size_t>sv
                else:
                    if not _skip_field(data, send, &spos, sw):
                        raise ValueError("invalid Perfetto protobuf")
        elif f == 4 and w == 2:  # ThreadDescriptor
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            spos = pos
            send = pos + <size_t>v
            pos = send
            out["has_thread"] = True
            while spos < send:
                if not _read_varint(data, send, &spos, &stag):
                    raise ValueError("invalid Perfetto protobuf")
                sf = <uint32_t>(stag >> 3)
                sw = <uint32_t>(stag & 7)
                if sf == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if sf == 1 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    out["pid"] = <int32_t>(<uint32_t>sv)
                elif sf == 2 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    out["tid"] = <int32_t>(<uint32_t>sv)
                elif sf == 5 and sw == 2:
                    if not _read_varint(data, send, &spos, &sv) or sv > <uint64_t>(send - spos):
                        raise ValueError("invalid Perfetto protobuf")
                    out["thread_name"] = _decode_utf8(data + spos, <size_t>sv)
                    spos += <size_t>sv
                else:
                    if not _skip_field(data, send, &spos, sw):
                        raise ValueError("invalid Perfetto protobuf")
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    return out


cdef dict _decode_track_event(
    const unsigned char* data, size_t start, size_t end
):
    cdef size_t pos = start, spos, send
    cdef uint64_t tag = 0, v = 0, stag = 0, sv = 0
    cdef uint32_t f, w, sf, sw
    cdef dict out = {"anns": []}
    cdef dict leg
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["ts_delta_us"] = <int64_t>v
            out.pop("ts_abs_us", None)
        elif f == 16 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["ts_abs_us"] = <int64_t>v
            out.pop("ts_delta_us", None)
        elif f == 9 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["type"] = <int32_t>(<uint32_t>v)
        elif f == 10 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["name_iid"] = v
            out.pop("name", None)
        elif f == 23 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["name"] = _decode_utf8(data + pos, <size_t>v)
            out.pop("name_iid", None)
            pos += <size_t>v
        elif f == 11 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["track_uuid"] = v
        elif f == 4 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["anns"].append(_decode_debug_ann(data, pos, pos + <size_t>v, 0))
            pos += <size_t>v
        elif f == 6 and w == 2:  # LegacyEvent
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            spos = pos
            send = pos + <size_t>v
            pos = send
            leg = {}
            while spos < send:
                if not _read_varint(data, send, &spos, &stag):
                    raise ValueError("invalid Perfetto protobuf")
                sf = <uint32_t>(stag >> 3)
                sw = <uint32_t>(stag & 7)
                if sf == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if sf == 1 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    leg["name_iid"] = sv
                elif sf == 2 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    leg["phase"] = <int32_t>(<uint32_t>sv)
                elif sf == 3 and sw == 0:
                    if not _read_varint(data, send, &spos, &sv):
                        raise ValueError("invalid Perfetto protobuf")
                    leg["duration_us"] = <int64_t>sv
                else:
                    if not _skip_field(data, send, &spos, sw):
                        raise ValueError("invalid Perfetto protobuf")
            out["legacy"] = leg
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    return out


cdef tuple _decode_chrome_arg(
    const unsigned char* data, size_t start, size_t end
):
    """Decodes ChromeEvent.Arg -> (name_or_None, name_idx_or_None, vkind, val)."""
    # vkind: 0=none, 1=bool, 2=uint, 3=int, 4=double, 5=str, 6=json
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, uval = 0
    cdef int64_t ival = 0
    cdef double dval = 0.0
    cdef bint bval = False, has_name = False, has_idx = False
    cdef uint32_t name_idx = 0, f, w
    cdef const unsigned char* nptr = NULL
    cdef size_t nlen = 0
    cdef const unsigned char* sptr = NULL
    cdef size_t slen = 0
    cdef int vkind = 0
    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            nptr = data + pos
            nlen = <size_t>v
            pos += <size_t>v
            has_name = True
        elif f == 9 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            name_idx = <uint32_t>v
            has_idx = True
        elif f == 2 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            bval = v != 0
            vkind = 1
        elif f == 3 and w == 0:
            if not _read_varint(data, end, &pos, &uval):
                raise ValueError("invalid Perfetto protobuf")
            vkind = 2
        elif f == 4 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            ival = <int64_t>v
            vkind = 3
        elif f == 5 and w == 1:
            if end - pos < 8:
                raise ValueError("invalid Perfetto protobuf")
            v = _read_le64(data + pos)
            pos += 8
            memcpy(&dval, &v, 8)
            vkind = 4
        elif f == 6 and w == 0:
            if not _read_varint(data, end, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            vkind = 0
        elif f == 7 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            sptr = data + pos
            slen = <size_t>v
            pos += <size_t>v
            vkind = 5
        elif f == 8 and w == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            sptr = data + pos
            slen = <size_t>v
            pos += <size_t>v
            vkind = 6
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    val_obj: object = None
    if vkind == 1:
        val_obj = bval
    elif vkind == 2:
        val_obj = uval
    elif vkind == 3:
        val_obj = ival
    elif vkind == 4:
        val_obj = dval
    elif vkind == 5 or vkind == 6:
        val_obj = _decode_utf8(sptr, slen)
    return (
        _decode_utf8(nptr, nlen) if has_name else None,
        name_idx if has_idx else None,
        vkind,
        val_obj,
    )


cdef tuple _decode_chrome_bundle(
    const unsigned char* data, size_t start, size_t end
):
    cdef size_t pos = start, epos, eend
    cdef uint64_t tag = 0, v = 0, etag = 0, ev = 0
    cdef uint32_t f, w, ef, ew
    cdef list events = []
    cdef list string_table = []
    cdef bint has_name, has_name_idx, has_ts, has_dur
    cdef const unsigned char* nptr
    cdef size_t nlen
    cdef uint32_t name_idx
    cdef int32_t phase, pid, tid
    cdef int64_t ts, dur
    cdef list args

    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 1 and w == 2:  # ChromeEvent
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            epos = pos
            eend = pos + <size_t>v
            pos = eend
            has_name = False
            has_name_idx = False
            has_ts = False
            has_dur = False
            nptr = NULL
            nlen = 0
            name_idx = 0
            phase = 0
            pid = 0
            tid = 0
            ts = 0
            dur = 0
            args = []
            while epos < eend:
                if not _read_varint(data, eend, &epos, &etag):
                    raise ValueError("invalid Perfetto protobuf")
                ef = <uint32_t>(etag >> 3)
                ew = <uint32_t>(etag & 7)
                if ef == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if ef == 1 and ew == 2:
                    if not _read_varint(data, eend, &epos, &ev) or ev > <uint64_t>(eend - epos):
                        raise ValueError("invalid Perfetto protobuf")
                    nptr = data + epos
                    nlen = <size_t>ev
                    epos += <size_t>ev
                    has_name = True
                elif ef == 2 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    ts = <int64_t>ev
                    has_ts = True
                elif ef == 3 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    phase = <int32_t>(<uint32_t>ev)
                elif ef == 4 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    tid = <int32_t>(<uint32_t>ev)
                elif ef == 5 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    dur = <int64_t>ev
                    has_dur = True
                elif ef == 11 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    pid = <int32_t>(<uint32_t>ev)
                elif ef == 14 and ew == 2:
                    if not _read_varint(data, eend, &epos, &ev) or ev > <uint64_t>(eend - epos):
                        raise ValueError("invalid Perfetto protobuf")
                    args.append(_decode_chrome_arg(data, epos, epos + <size_t>ev))
                    epos += <size_t>ev
                elif ef == 15 and ew == 0:
                    if not _read_varint(data, eend, &epos, &ev):
                        raise ValueError("invalid Perfetto protobuf")
                    name_idx = <uint32_t>ev
                    has_name_idx = True
                else:
                    if not _skip_field(data, eend, &epos, ew):
                        raise ValueError("invalid Perfetto protobuf")
            events.append(
                (
                    phase,
                    pid,
                    tid,
                    _decode_utf8(nptr, nlen) if has_name else None,
                    name_idx if has_name_idx else None,
                    ts if has_ts else 0,
                    dur if has_dur else 0,
                    args,
                )
            )
        elif f == 2 and w == 2:  # string_table
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                raise ValueError("invalid Perfetto protobuf")
            string_table.append(_decode_utf8(data + pos, <size_t>v))
            pos += <size_t>v
        else:
            if not _skip_field(data, end, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    return (events, string_table)


def decode_perfetto_packet(const unsigned char[::1] payload) -> dict[str, object]:
    """Decodes one serialized Perfetto TracePacket protobuf into a dict."""
    cdef size_t size = <size_t>payload.shape[0]
    cdef dict out = {}
    if size == 0:
        return out
    cdef const unsigned char* data = &payload[0]
    cdef size_t pos = 0, spos, send, dpos, dend
    cdef uint64_t tag = 0, v = 0, stag = 0, sv = 0, dtag = 0, dv = 0
    cdef uint32_t f, w, sf, sw, df, dw
    cdef list ev_names, ann_names, ann_strs

    while pos < size:
        if not _read_varint(data, size, &pos, &tag):
            raise ValueError("invalid Perfetto protobuf")
        f = <uint32_t>(tag >> 3)
        w = <uint32_t>(tag & 7)
        if f == 0:
            raise ValueError("invalid Perfetto protobuf")
        if f == 8 and w == 0:  # timestamp
            if not _read_varint(data, size, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["timestamp"] = v
        elif f == 10 and w == 0:  # trusted_packet_sequence_id
            if not _read_varint(data, size, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["seq_id"] = <uint32_t>v
        elif f == 13 and w == 0:  # sequence_flags
            if not _read_varint(data, size, &pos, &v):
                raise ValueError("invalid Perfetto protobuf")
            out["seq_flags"] = <uint32_t>v
        elif f == 59 and w == 2:  # trace_packet_defaults
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid Perfetto protobuf")
            spos = pos
            send = pos + <size_t>v
            pos = send
            while spos < send:
                if not _read_varint(data, send, &spos, &stag):
                    raise ValueError("invalid Perfetto protobuf")
                sf = <uint32_t>(stag >> 3)
                sw = <uint32_t>(stag & 7)
                if sf == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if sf == 11 and sw == 2:  # track_event_defaults
                    if not _read_varint(data, send, &spos, &sv) or sv > <uint64_t>(send - spos):
                        raise ValueError("invalid Perfetto protobuf")
                    dpos = spos
                    dend = spos + <size_t>sv
                    spos = dend
                    while dpos < dend:
                        if not _read_varint(data, dend, &dpos, &dtag):
                            raise ValueError("invalid Perfetto protobuf")
                        df = <uint32_t>(dtag >> 3)
                        dw = <uint32_t>(dtag & 7)
                        if df == 0:
                            raise ValueError("invalid Perfetto protobuf")
                        if df == 11 and dw == 0:
                            if not _read_varint(data, dend, &dpos, &dv):
                                raise ValueError("invalid Perfetto protobuf")
                            out["default_track_uuid"] = dv
                        else:
                            if not _skip_field(data, dend, &dpos, dw):
                                raise ValueError("invalid Perfetto protobuf")
                else:
                    if not _skip_field(data, send, &spos, sw):
                        raise ValueError("invalid Perfetto protobuf")
        elif f == 12 and w == 2:  # interned_data
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid Perfetto protobuf")
            spos = pos
            send = pos + <size_t>v
            pos = send
            ev_names = out.setdefault("intern_ev_names", [])
            ann_names = out.setdefault("intern_ann_names", [])
            ann_strs = out.setdefault("intern_ann_strs", [])
            while spos < send:
                if not _read_varint(data, send, &spos, &stag):
                    raise ValueError("invalid Perfetto protobuf")
                sf = <uint32_t>(stag >> 3)
                sw = <uint32_t>(stag & 7)
                if sf == 0:
                    raise ValueError("invalid Perfetto protobuf")
                if (sf == 2 or sf == 3 or sf == 29) and sw == 2:
                    if not _read_varint(data, send, &spos, &sv) or sv > <uint64_t>(send - spos):
                        raise ValueError("invalid Perfetto protobuf")
                    item = _decode_iid_name(data, spos, spos + <size_t>sv)
                    spos += <size_t>sv
                    if item[0] and item[2]:
                        if sf == 2:
                            ev_names.append((item[1], item[3]))
                        elif sf == 3:
                            ann_names.append((item[1], item[3]))
                        else:
                            ann_strs.append((item[1], item[3]))
                else:
                    if not _skip_field(data, send, &spos, sw):
                        raise ValueError("invalid Perfetto protobuf")
        elif f == 60 and w == 2:  # track_descriptor
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["data_kind"] = "td"
            out["data"] = _decode_track_descriptor(data, pos, pos + <size_t>v)
            pos += <size_t>v
        elif f == 11 and w == 2:  # track_event
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["data_kind"] = "te"
            out["data"] = _decode_track_event(data, pos, pos + <size_t>v)
            pos += <size_t>v
        elif f == 5 and w == 2:  # chrome_events
            if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                raise ValueError("invalid Perfetto protobuf")
            out["data_kind"] = "ce"
            out["data"] = _decode_chrome_bundle(data, pos, pos + <size_t>v)
            pos += <size_t>v
        else:
            if not _skip_field(data, size, &pos, w):
                raise ValueError("invalid Perfetto protobuf")
    return out


# ---------------------------------------------------------------------------
# Fast two-pass nogil XPlane -> flat columnar NumPy decoder.

cdef int64_t _XP_I64_MAX = 9223372036854775807
cdef uint64_t _XP_U64_I64_MAX = 9223372036854775807
cdef uint64_t _XP_U64_I64_MIN_ABS = <uint64_t>9223372036854775808

# Interesting stat key enum values.
cdef int8_t _SK_NONE = 0
cdef int8_t _SK_NAME = 1
cdef int8_t _SK_CORR = 2
cdef int8_t _SK_STEP = 3
cdef int8_t _SK_HLO_OP = 4
cdef int8_t _SK_HLO_MOD = 5
cdef int8_t _SK_MOD = 6
cdef int8_t _SK_TF_OP = 7
cdef int8_t _SK_MEMCPY = 8
cdef int8_t _SK_MEMSET = 9
cdef int8_t _SK_DEV_ORD = 10


cdef struct _XpByteBuf:
    uint8_t* data
    size_t length
    size_t cap


cdef inline int _xbb_append(
    _XpByteBuf* b, const uint8_t* src, size_t n
) noexcept nogil:
    cdef size_t need, ncap
    cdef uint8_t* p
    if n == 0:
        return 0
    need = b.length + n
    if need > b.cap:
        ncap = b.cap * 2 if b.cap >= 64 else 128
        while ncap < need:
            ncap *= 2
        p = <uint8_t*>realloc(b.data, ncap)
        if p == NULL:
            return -1
        b.data = p
        b.cap = ncap
    memcpy(b.data + b.length, src, n)
    b.length += n
    return 0


cdef inline void _xbb_free(_XpByteBuf* b) noexcept nogil:
    if b.data != NULL:
        free(b.data)
        b.data = NULL
    b.length = 0
    b.cap = 0


cdef struct _XpI32Vec:
    int32_t* data
    size_t length
    size_t cap


cdef inline int _xi32_push(_XpI32Vec* v, int32_t val) noexcept nogil:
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


cdef inline void _xi32_free(_XpI32Vec* v) noexcept nogil:
    if v.data != NULL:
        free(v.data)
        v.data = NULL


cdef struct _XpI64Vec:
    int64_t* data
    size_t length
    size_t cap


cdef inline int _xi64_push(_XpI64Vec* v, int64_t val) noexcept nogil:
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


cdef inline void _xi64_free(_XpI64Vec* v) noexcept nogil:
    if v.data != NULL:
        free(v.data)
        v.data = NULL


cdef inline object _xi32_np(_XpI32Vec* v):
    arr = np.empty(v.length, dtype=np.int32)
    cdef int32_t[::1] dst = arr
    if v.length > 0:
        memcpy(&dst[0], v.data, v.length * sizeof(int32_t))
    return arr


cdef inline object _xi64_np(_XpI64Vec* v):
    arr = np.empty(v.length, dtype=np.int64)
    cdef int64_t[::1] dst = arr
    if v.length > 0:
        memcpy(&dst[0], v.data, v.length * sizeof(int64_t))
    return arr


cdef struct _XpStrPool:
    _XpByteBuf arena
    size_t* off
    size_t* slen
    uint64_t* hashes
    int32_t count
    int32_t cap
    int32_t* table
    size_t table_cap


cdef inline uint64_t _xp_fnv1a(const uint8_t* s, size_t n) noexcept nogil:
    cdef uint64_t h = <uint64_t>14695981039346656037
    cdef size_t i
    for i in range(n):
        h ^= s[i]
        h *= <uint64_t>1099511628211
    return h


cdef int _xsp_init(_XpStrPool* sp, size_t cap) noexcept nogil:
    cdef size_t i
    sp.arena.data = NULL; sp.arena.length = 0; sp.arena.cap = 0
    sp.count = 0
    sp.cap = <int32_t>cap
    sp.off = <size_t*>malloc(cap * sizeof(size_t))
    sp.slen = <size_t*>malloc(cap * sizeof(size_t))
    sp.hashes = <uint64_t*>malloc(cap * sizeof(uint64_t))
    sp.table_cap = cap * 2
    sp.table = <int32_t*>malloc(sp.table_cap * sizeof(int32_t))
    if sp.off == NULL or sp.slen == NULL or sp.hashes == NULL or sp.table == NULL:
        return -1
    for i in range(sp.table_cap):
        sp.table[i] = -1
    return 0


cdef void _xsp_free(_XpStrPool* sp) noexcept nogil:
    _xbb_free(&sp.arena)
    if sp.off != NULL: free(sp.off)
    if sp.slen != NULL: free(sp.slen)
    if sp.hashes != NULL: free(sp.hashes)
    if sp.table != NULL: free(sp.table)


cdef int32_t _xsp_intern(
    _XpStrPool* sp, const uint8_t* s, size_t n
) noexcept nogil:
    cdef uint64_t h = _xp_fnv1a(s, n)
    cdef size_t mask = sp.table_cap - 1
    cdef size_t slot = <size_t>(h & mask)
    cdef size_t i, new_tcap, nslot
    cdef int32_t idx, ncap
    cdef int32_t* nt
    cdef size_t* noff
    cdef size_t* nslen
    cdef uint64_t* nhash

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
        new_tcap = sp.table_cap * 2
        nt = <int32_t*>malloc(new_tcap * sizeof(int32_t))
        if nt == NULL:
            return -1
        for i in range(new_tcap):
            nt[i] = -1
        mask = new_tcap - 1
        for idx in range(sp.count):
            nslot = <size_t>(sp.hashes[idx] & mask)
            while nt[nslot] != -1:
                nslot = (nslot + 1) & mask
            nt[nslot] = idx
        free(sp.table)
        sp.table = nt
        sp.table_cap = new_tcap
        slot = <size_t>(h & mask)
        while sp.table[slot] != -1:
            slot = (slot + 1) & mask

    if sp.count >= sp.cap:
        ncap = sp.cap * 2
        noff = <size_t*>realloc(sp.off, ncap * sizeof(size_t))
        nslen = <size_t*>realloc(sp.slen, ncap * sizeof(size_t))
        nhash = <uint64_t*>realloc(sp.hashes, ncap * sizeof(uint64_t))
        if noff == NULL or nslen == NULL or nhash == NULL:
            if noff != NULL: sp.off = noff
            if nslen != NULL: sp.slen = nslen
            if nhash != NULL: sp.hashes = nhash
            return -1
        sp.off = noff
        sp.slen = nslen
        sp.hashes = nhash
        sp.cap = ncap

    idx = sp.count
    sp.off[idx] = sp.arena.length
    sp.slen[idx] = n
    sp.hashes[idx] = h
    if _xbb_append(&sp.arena, s, n) != 0:
        return -1
    sp.count += 1
    sp.table[slot] = idx
    return idx


cdef inline int8_t _classify_stat_key(
    const unsigned char* s, size_t n
) noexcept nogil:
    if n == 4 and memcmp(s, b"name", 4) == 0:
        return _SK_NAME
    if n == 5 and memcmp(s, b"tf_op", 5) == 0:
        return _SK_TF_OP
    if n == 6:
        if memcmp(s, b"hlo_op", 6) == 0:
            return _SK_HLO_OP
        if memcmp(s, b"module", 6) == 0:
            return _SK_MOD
    elif n == 8 and memcmp(s, b"step_num", 8) == 0:
        return _SK_STEP
    elif n == 10 and memcmp(s, b"hlo_module", 10) == 0:
        return _SK_HLO_MOD
    elif n == 14:
        if memcmp(s, b"correlation_id", 14) == 0:
            return _SK_CORR
        if memcmp(s, b"memcpy_details", 14) == 0:
            return _SK_MEMCPY
        if memcmp(s, b"Memset_details", 14) == 0:
            return _SK_MEMSET
        if memcmp(s, b"device_ordinal", 14) == 0:
            return _SK_DEV_ORD
    return _SK_NONE


cdef inline int _xp_parse_nonneg(
    const unsigned char* s, size_t n, int64_t* out
) noexcept nogil:
    cdef size_t i
    cdef uint64_t acc = 0
    cdef unsigned char c
    if n == 0:
        return 0
    for i in range(n):
        c = s[i]
        if not (48 <= c <= 57):
            return 0
        if acc > (_XP_U64_I64_MAX - <uint64_t>(c - 48)) // 10:
            return 0
        acc = acc * 10 + <uint64_t>(c - 48)
    out[0] = <int64_t>acc
    return 1


cdef inline int _xp_parse_signed(
    const unsigned char* s, size_t n, int64_t* out
) noexcept nogil:
    cdef size_t i = 0
    cdef bint neg = False
    cdef uint64_t acc = 0, limit
    cdef unsigned char c
    if n == 0:
        return 0
    if s[0] == 45:
        neg = True
        i = 1
        if n == 1:
            return 0
    limit = _XP_U64_I64_MIN_ABS if neg else _XP_U64_I64_MAX
    while i < n:
        c = s[i]
        if not (48 <= c <= 57):
            return 0
        if acc > (limit - <uint64_t>(c - 48)) // 10:
            return 0
        acc = acc * 10 + <uint64_t>(c - 48)
        i += 1
    if neg:
        out[0] = (-_XP_I64_MAX - 1) if acc == _XP_U64_I64_MIN_ABS else -(<int64_t>acc)
    else:
        out[0] = <int64_t>acc
    return 1


cdef inline int _xp_parse_device_ordinal(
    const unsigned char* s, size_t n, int64_t* out
) noexcept nogil:
    """Matches ``/device:(?:[A-Za-z]+):(\\d+)``."""
    cdef size_t i, j, dstart
    cdef unsigned char c
    if n < 11:
        return 0
    for i in range(n - 10):
        if s[i] == 47 and memcmp(s + i, b"/device:", 8) == 0:
            j = i + 8
            while j < n and (
                (65 <= s[j] <= 90) or (97 <= s[j] <= 122)
            ):
                j += 1
            if j == i + 8 or j >= n or s[j] != 58:
                continue
            j += 1
            dstart = j
            while j < n and (48 <= s[j] <= 57):
                j += 1
            if j > dstart:
                return _xp_parse_nonneg(s + dstart, j - dstart, out)
    return 0


cdef struct _StatMetaEntry:
    uint8_t used
    int64_t key
    int8_t sk_kind
    size_t name_off
    size_t name_len


cdef struct _StatMetaMap:
    _StatMetaEntry* entries
    size_t cap
    size_t count


cdef int _sm_init(_StatMetaMap* m, size_t cap) noexcept nogil:
    m.entries = <_StatMetaEntry*>calloc(cap, sizeof(_StatMetaEntry))
    m.cap = cap
    m.count = 0
    return 0 if m.entries != NULL else -1


cdef void _sm_free(_StatMetaMap* m) noexcept nogil:
    if m.entries != NULL:
        free(m.entries)
        m.entries = NULL


cdef int _sm_put(
    _StatMetaMap* m, int64_t key, int8_t sk_kind, size_t off, size_t nlen
) noexcept nogil:
    cdef size_t mask, slot, ncap, i
    cdef uint64_t h
    cdef _StatMetaEntry* ne
    if (m.count + 1) * 10 >= m.cap * 7:
        ncap = m.cap * 2
        ne = <_StatMetaEntry*>calloc(ncap, sizeof(_StatMetaEntry))
        if ne == NULL:
            return -1
        mask = ncap - 1
        for i in range(m.cap):
            if m.entries[i].used:
                h = (<uint64_t>m.entries[i].key) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while ne[slot].used:
                    slot = (slot + 1) & mask
                ne[slot] = m.entries[i]
        free(m.entries)
        m.entries = ne
        m.cap = ncap
    mask = m.cap - 1
    h = (<uint64_t>key) * <uint64_t>11400714819323198485
    slot = <size_t>((h ^ (h >> 32)) & mask)
    while m.entries[slot].used and m.entries[slot].key != key:
        slot = (slot + 1) & mask
    if not m.entries[slot].used:
        m.count += 1
    m.entries[slot].used = 1
    m.entries[slot].key = key
    m.entries[slot].sk_kind = sk_kind
    m.entries[slot].name_off = off
    m.entries[slot].name_len = nlen
    return 0


cdef inline _StatMetaEntry* _sm_get(_StatMetaMap* m, int64_t key) noexcept nogil:
    cdef size_t mask = m.cap - 1
    cdef uint64_t h = (<uint64_t>key) * <uint64_t>11400714819323198485
    cdef size_t slot = <size_t>((h ^ (h >> 32)) & mask)
    while m.entries[slot].used:
        if m.entries[slot].key == key:
            return &m.entries[slot]
        slot = (slot + 1) & mask
    return NULL


cdef struct _EvMetaEntry:
    uint8_t used
    int64_t key
    size_t name_off
    size_t name_len
    size_t disp_off
    size_t disp_len
    size_t msg_start
    size_t msg_end
    uint8_t has_stats


cdef struct _EvMetaMap:
    _EvMetaEntry* entries
    size_t cap
    size_t count


cdef int _em_init(_EvMetaMap* m, size_t cap) noexcept nogil:
    m.entries = <_EvMetaEntry*>calloc(cap, sizeof(_EvMetaEntry))
    m.cap = cap
    m.count = 0
    return 0 if m.entries != NULL else -1


cdef void _em_free(_EvMetaMap* m) noexcept nogil:
    if m.entries != NULL:
        free(m.entries)
        m.entries = NULL


cdef int _em_put(_EvMetaMap* m, _EvMetaEntry entry) noexcept nogil:
    cdef size_t mask, slot, ncap, i
    cdef uint64_t h
    cdef _EvMetaEntry* ne
    if (m.count + 1) * 10 >= m.cap * 7:
        ncap = m.cap * 2
        ne = <_EvMetaEntry*>calloc(ncap, sizeof(_EvMetaEntry))
        if ne == NULL:
            return -1
        mask = ncap - 1
        for i in range(m.cap):
            if m.entries[i].used:
                h = (<uint64_t>m.entries[i].key) * <uint64_t>11400714819323198485
                slot = <size_t>((h ^ (h >> 32)) & mask)
                while ne[slot].used:
                    slot = (slot + 1) & mask
                ne[slot] = m.entries[i]
        free(m.entries)
        m.entries = ne
        m.cap = ncap
    mask = m.cap - 1
    h = (<uint64_t>entry.key) * <uint64_t>11400714819323198485
    slot = <size_t>((h ^ (h >> 32)) & mask)
    while m.entries[slot].used and m.entries[slot].key != entry.key:
        slot = (slot + 1) & mask
    if not m.entries[slot].used:
        m.count += 1
    entry.used = 1
    m.entries[slot] = entry
    return 0


cdef inline _EvMetaEntry* _em_get(_EvMetaMap* m, int64_t key) noexcept nogil:
    cdef size_t mask = m.cap - 1
    cdef uint64_t h = (<uint64_t>key) * <uint64_t>11400714819323198485
    cdef size_t slot = <size_t>((h ^ (h >> 32)) & mask)
    while m.entries[slot].used:
        if m.entries[slot].key == key:
            return &m.entries[slot]
        slot = (slot + 1) & mask
    return NULL


cdef struct _LineSpan:
    size_t start
    size_t end
    int64_t line_id
    int64_t ts_ns
    size_t eff_off
    size_t eff_len


cdef struct _XpEvAcc:
    uint8_t has_step_num
    uint8_t has_hlo_op
    int64_t step_num
    int64_t corr_id
    int64_t dev_ord
    int32_t arg_name
    int32_t tf_op
    int32_t hlo_op
    int32_t hlo_module
    int32_t module
    int32_t memcpy_det
    int32_t memset_det


cdef int _apply_xstat_nogil(
    const unsigned char* data,
    size_t start,
    size_t end,
    _StatMetaMap* sm,
    _XpStrPool* sp,
    int32_t empty_code,
    _XpEvAcc* acc,
) noexcept nogil:
    cdef size_t pos = start
    cdef uint64_t tag = 0, v = 0, u64_val = 0
    cdef uint32_t field_num, wire
    cdef int64_t meta_id = 0, i64_val = 0, iv = 0
    cdef double dbl_val = 0.0
    cdef uint64_t raw64
    cdef const unsigned char* s_ptr = NULL
    cdef size_t s_len = 0
    cdef int8_t kind = 0
    cdef _StatMetaEntry* sme
    cdef _StatMetaEntry* ref_e
    cdef int8_t sk
    cdef int32_t scode
    cdef char fbuf[64]
    cdef int flen

    while pos < end:
        if not _read_varint(data, end, &pos, &tag):
            return -1
        field_num = <uint32_t>(tag >> 3)
        wire = <uint32_t>(tag & 7)
        if field_num == 0:
            return -1
        if field_num == 1 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                return -1
            meta_id = <int64_t>v
        elif field_num == 2 and wire == 1:
            if end - pos < 8:
                return -1
            raw64 = _read_le64(data + pos)
            memcpy(&dbl_val, &raw64, 8)
            pos += 8
            kind = 1
        elif field_num == 3 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                return -1
            u64_val = v
            kind = 2
        elif field_num == 4 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                return -1
            i64_val = <int64_t>v
            kind = 3
        elif (field_num == 5 or field_num == 6) and wire == 2:
            if not _read_varint(data, end, &pos, &v) or v > <uint64_t>(end - pos):
                return -1
            s_ptr = data + pos
            s_len = <size_t>v
            pos += <size_t>v
            kind = 4 if field_num == 5 else 5
        elif field_num == 7 and wire == 0:
            if not _read_varint(data, end, &pos, &v):
                return -1
            u64_val = v
            kind = 6
        else:
            if not _skip_field(data, end, &pos, wire):
                return -1

    sme = _sm_get(sm, meta_id)
    if sme == NULL or sme.sk_kind == _SK_NONE:
        return 0
    sk = sme.sk_kind

    if sk == _SK_STEP:
        if kind == 3:
            acc.has_step_num = 1; acc.step_num = i64_val
        elif kind == 2:
            if u64_val <= _XP_U64_I64_MAX:
                acc.has_step_num = 1; acc.step_num = <int64_t>u64_val
        elif kind == 4 or kind == 5:
            if _xp_parse_signed(s_ptr, s_len, &iv):
                acc.has_step_num = 1; acc.step_num = iv
        elif kind == 6:
            ref_e = _sm_get(sm, <int64_t>u64_val)
            if ref_e != NULL and _xp_parse_signed(
                data + ref_e.name_off, ref_e.name_len, &iv
            ):
                acc.has_step_num = 1; acc.step_num = iv
        return 0

    if sk == _SK_CORR or sk == _SK_DEV_ORD:
        if kind == 3:
            if i64_val >= 0:
                if sk == _SK_CORR: acc.corr_id = i64_val
                else: acc.dev_ord = i64_val
        elif kind == 2:
            if u64_val <= _XP_U64_I64_MAX:
                if sk == _SK_CORR: acc.corr_id = <int64_t>u64_val
                else: acc.dev_ord = <int64_t>u64_val
        elif kind == 4 or kind == 5:
            if _xp_parse_nonneg(s_ptr, s_len, &iv):
                if sk == _SK_CORR: acc.corr_id = iv
                else: acc.dev_ord = iv
        elif kind == 6:
            ref_e = _sm_get(sm, <int64_t>u64_val)
            if ref_e != NULL and _xp_parse_nonneg(
                data + ref_e.name_off, ref_e.name_len, &iv
            ):
                if sk == _SK_CORR: acc.corr_id = iv
                else: acc.dev_ord = iv
        return 0

    # String-valued stat.
    if kind == 4 or kind == 5:
        scode = _xsp_intern(sp, s_ptr, s_len) if s_len > 0 else empty_code
    elif kind == 6:
        ref_e = _sm_get(sm, <int64_t>u64_val)
        if ref_e != NULL and ref_e.name_len > 0:
            scode = _xsp_intern(sp, data + ref_e.name_off, ref_e.name_len)
        else:
            scode = empty_code
    elif kind == 2:
        if u64_val == 0:
            scode = empty_code
        else:
            flen = snprintf(fbuf, 64, "%llu", <unsigned long long>u64_val)
            scode = _xsp_intern(sp, <const uint8_t*>fbuf, <size_t>flen)
    elif kind == 3:
        if i64_val == 0:
            scode = empty_code
        else:
            flen = snprintf(fbuf, 64, "%lld", <long long>i64_val)
            scode = _xsp_intern(sp, <const uint8_t*>fbuf, <size_t>flen)
    elif kind == 1:
        if dbl_val == 0.0:
            scode = empty_code
        else:
            flen = snprintf(fbuf, 64, "%.17g", dbl_val)
            scode = _xsp_intern(sp, <const uint8_t*>fbuf, <size_t>flen)
    else:
        scode = empty_code
    if scode < 0:
        return -2

    if sk == _SK_HLO_OP:
        acc.has_hlo_op = 1; acc.hlo_op = scode
    elif sk == _SK_HLO_MOD:
        acc.hlo_module = scode
    elif sk == _SK_MOD:
        acc.module = scode
    elif sk == _SK_NAME:
        acc.arg_name = scode
    elif sk == _SK_TF_OP:
        acc.tf_op = scode
    elif sk == _SK_MEMCPY:
        acc.memcpy_det = scode
    elif sk == _SK_MEMSET:
        acc.memset_det = scode
    return 0


def parse_xplane_fast(const unsigned char[::1] payload):
    """Decodes one XPlane protobuf directly into flat NumPy columns in ``nogil`` C."""
    cdef size_t size = <size_t>payload.shape[0]
    if size == 0:
        return None
    cdef const unsigned char* data = &payload[0]
    cdef _StatMetaMap sm
    cdef _EvMetaMap em
    cdef _XpStrPool sp
    cdef _LineSpan* lines = NULL
    cdef size_t n_lines = 0, lines_cap = 0

    cdef _XpI64Vec s_id, s_start, s_end
    cdef _XpI32Vec ex_mod
    cdef _XpI64Vec ex_start, ex_end
    cdef _XpI32Vec rc_name
    cdef _XpI64Vec rc_start, rc_end, rc_thread, rc_corr
    cdef _XpI32Vec op_name, op_arg_name, op_tf_op, op_hlo_op, op_mod, op_det
    cdef _XpI64Vec op_start, op_end, op_stream, op_dev, op_corr

    cdef size_t pos = 0, epos, eend, spos, send, lpos, lend, mpos, mend
    cdef uint64_t tag = 0, v = 0, etag = 0, ev_len = 0, stag = 0, sv = 0
    cdef uint32_t field_num, wire, ef, ew, sf, sw
    cdef const unsigned char* plane_ptr = NULL
    cdef size_t plane_len = 0
    cdef int64_t map_key, dev_ord = 0, line_id, ts_ns, meta_id, offset_ps, dur_ps
    cdef int64_t start_ns, dur_ns, end_ns, stream_val
    cdef bint is_device = False, has_stream_prefix = False, has_xla_ops = False
    cdef bint is_occ
    cdef int line_mode = 0  # 0=all, 1="Stream #", 2="XLA Ops"
    cdef _LineSpan* n_lines_ptr
    cdef _LineSpan* ls
    cdef _EvMetaEntry eme
    cdef _EvMetaEntry* em_hit
    cdef _XpEvAcc acc
    cdef size_t name_off, name_len, disp_off, disp_len, li
    cdef int32_t empty_code = 0, ename_code, mod_code, det_code
    cdef const unsigned char* ename_ptr
    cdef size_t ename_len
    cdef int err = 0  # 0=ok, 1=invalid proto, 2=oom
    cdef int rc
    cdef list str_list
    cdef int32_t si

    sm.entries = NULL; em.entries = NULL
    sp.off = NULL; sp.slen = NULL; sp.hashes = NULL; sp.table = NULL; sp.arena.data = NULL
    s_id.data = NULL; s_id.length = 0; s_id.cap = 0
    s_start.data = NULL; s_start.length = 0; s_start.cap = 0
    s_end.data = NULL; s_end.length = 0; s_end.cap = 0
    ex_mod.data = NULL; ex_mod.length = 0; ex_mod.cap = 0
    ex_start.data = NULL; ex_start.length = 0; ex_start.cap = 0
    ex_end.data = NULL; ex_end.length = 0; ex_end.cap = 0
    rc_name.data = NULL; rc_name.length = 0; rc_name.cap = 0
    rc_start.data = NULL; rc_start.length = 0; rc_start.cap = 0
    rc_end.data = NULL; rc_end.length = 0; rc_end.cap = 0
    rc_thread.data = NULL; rc_thread.length = 0; rc_thread.cap = 0
    rc_corr.data = NULL; rc_corr.length = 0; rc_corr.cap = 0
    op_name.data = NULL; op_name.length = 0; op_name.cap = 0
    op_arg_name.data = NULL; op_arg_name.length = 0; op_arg_name.cap = 0
    op_tf_op.data = NULL; op_tf_op.length = 0; op_tf_op.cap = 0
    op_hlo_op.data = NULL; op_hlo_op.length = 0; op_hlo_op.cap = 0
    op_mod.data = NULL; op_mod.length = 0; op_mod.cap = 0
    op_det.data = NULL; op_det.length = 0; op_det.cap = 0
    op_start.data = NULL; op_start.length = 0; op_start.cap = 0
    op_end.data = NULL; op_end.length = 0; op_end.cap = 0
    op_stream.data = NULL; op_stream.length = 0; op_stream.cap = 0
    op_dev.data = NULL; op_dev.length = 0; op_dev.cap = 0
    op_corr.data = NULL; op_corr.length = 0; op_corr.cap = 0

    try:
        with nogil:
            if _sm_init(&sm, 128) != 0 or _em_init(&em, 256) != 0 or _xsp_init(&sp, 256) != 0:
                err = 2
            else:
                empty_code = _xsp_intern(&sp, NULL, 0)
                if empty_code < 0:
                    err = 2

            # Pass 1: parse top-level XPlane, metadata maps, and line headers.
            while err == 0 and pos < size:
                if not _read_varint(data, size, &pos, &tag):
                    err = 1; break
                field_num = <uint32_t>(tag >> 3)
                wire = <uint32_t>(tag & 7)
                if field_num == 0:
                    err = 1; break
                if field_num == 2 and wire == 2:
                    if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                        err = 1; break
                    plane_ptr = data + pos
                    plane_len = <size_t>v
                    pos += <size_t>v
                elif field_num == 3 and wire == 2:
                    if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                        err = 1; break
                    lpos = pos
                    lend = pos + <size_t>v
                    pos = lend
                    line_id = 0; ts_ns = 0
                    name_off = 0; name_len = 0; disp_off = 0; disp_len = 0
                    while lpos < lend:
                        if not _read_varint(data, lend, &lpos, &etag):
                            err = 1; break
                        ef = <uint32_t>(etag >> 3)
                        ew = <uint32_t>(etag & 7)
                        if ef == 0:
                            err = 1; break
                        if ef == 1 and ew == 0:
                            if not _read_varint(data, lend, &lpos, &ev_len):
                                err = 1; break
                            line_id = <int64_t>ev_len
                        elif ef == 2 and ew == 2:
                            if not _read_varint(data, lend, &lpos, &ev_len) or ev_len > <uint64_t>(lend - lpos):
                                err = 1; break
                            name_off = lpos; name_len = <size_t>ev_len
                            lpos += <size_t>ev_len
                        elif ef == 3 and ew == 0:
                            if not _read_varint(data, lend, &lpos, &ev_len):
                                err = 1; break
                            ts_ns = <int64_t>ev_len
                        elif ef == 11 and ew == 2:
                            if not _read_varint(data, lend, &lpos, &ev_len) or ev_len > <uint64_t>(lend - lpos):
                                err = 1; break
                            disp_off = lpos; disp_len = <size_t>ev_len
                            lpos += <size_t>ev_len
                        else:
                            if not _skip_field(data, lend, &lpos, ew):
                                err = 1; break
                    if err != 0:
                        break
                    if n_lines >= lines_cap:
                        lines_cap = lines_cap * 2 if lines_cap >= 16 else 32
                        n_lines_ptr = <_LineSpan*>realloc(lines, lines_cap * sizeof(_LineSpan))
                        if n_lines_ptr == NULL:
                            err = 2; break
                        lines = n_lines_ptr
                    ls = &lines[n_lines]
                    ls.start = lend - <size_t>v
                    ls.end = lend
                    ls.line_id = line_id
                    ls.ts_ns = ts_ns
                    if disp_len > 0:
                        ls.eff_off = disp_off; ls.eff_len = disp_len
                    else:
                        ls.eff_off = name_off; ls.eff_len = name_len
                    n_lines += 1
                elif field_num == 4 and wire == 2:  # event_metadata map entry
                    if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                        err = 1; break
                    epos = pos; eend = pos + <size_t>v; pos = eend
                    map_key = 0
                    eme.name_off = 0; eme.name_len = 0
                    eme.disp_off = 0; eme.disp_len = 0
                    eme.msg_start = 0; eme.msg_end = 0; eme.has_stats = 0
                    while epos < eend:
                        if not _read_varint(data, eend, &epos, &etag):
                            err = 1; break
                        ef = <uint32_t>(etag >> 3)
                        ew = <uint32_t>(etag & 7)
                        if ef == 0:
                            err = 1; break
                        if ef == 1 and ew == 0:
                            if not _read_varint(data, eend, &epos, &ev_len):
                                err = 1; break
                            map_key = <int64_t>ev_len
                        elif ef == 2 and ew == 2:
                            if not _read_varint(data, eend, &epos, &ev_len) or ev_len > <uint64_t>(eend - epos):
                                err = 1; break
                            mpos = epos; mend = epos + <size_t>ev_len; epos = mend
                            eme.msg_start = mpos; eme.msg_end = mend
                            eme.name_off = 0; eme.name_len = 0
                            eme.disp_off = 0; eme.disp_len = 0
                            eme.has_stats = 0
                            while mpos < mend:
                                if not _read_varint(data, mend, &mpos, &stag):
                                    err = 1; break
                                sf = <uint32_t>(stag >> 3)
                                sw = <uint32_t>(stag & 7)
                                if sf == 0:
                                    err = 1; break
                                if sf == 2 and sw == 2:
                                    if not _read_varint(data, mend, &mpos, &sv) or sv > <uint64_t>(mend - mpos):
                                        err = 1; break
                                    eme.name_off = mpos; eme.name_len = <size_t>sv
                                    mpos += <size_t>sv
                                elif sf == 3 and sw == 2:
                                    if not _read_varint(data, mend, &mpos, &sv) or sv > <uint64_t>(mend - mpos):
                                        err = 1; break
                                    eme.disp_off = mpos; eme.disp_len = <size_t>sv
                                    mpos += <size_t>sv
                                elif sf == 5 and sw == 2:
                                    if not _read_varint(data, mend, &mpos, &sv) or sv > <uint64_t>(mend - mpos):
                                        err = 1; break
                                    eme.has_stats = 1
                                    mpos += <size_t>sv
                                else:
                                    if not _skip_field(data, mend, &mpos, sw):
                                        err = 1; break
                            if err != 0:
                                break
                        else:
                            if not _skip_field(data, eend, &epos, ew):
                                err = 1; break
                    if err != 0:
                        break
                    eme.key = map_key
                    if _em_put(&em, eme) != 0:
                        err = 2; break
                elif field_num == 5 and wire == 2:  # stat_metadata map entry
                    if not _read_varint(data, size, &pos, &v) or v > <uint64_t>(size - pos):
                        err = 1; break
                    epos = pos; eend = pos + <size_t>v; pos = eend
                    map_key = 0
                    name_off = 0; name_len = 0
                    while epos < eend:
                        if not _read_varint(data, eend, &epos, &etag):
                            err = 1; break
                        ef = <uint32_t>(etag >> 3)
                        ew = <uint32_t>(etag & 7)
                        if ef == 0:
                            err = 1; break
                        if ef == 1 and ew == 0:
                            if not _read_varint(data, eend, &epos, &ev_len):
                                err = 1; break
                            map_key = <int64_t>ev_len
                        elif ef == 2 and ew == 2:
                            if not _read_varint(data, eend, &epos, &ev_len) or ev_len > <uint64_t>(eend - epos):
                                err = 1; break
                            mpos = epos; mend = epos + <size_t>ev_len; epos = mend
                            name_off = 0; name_len = 0
                            while mpos < mend:
                                if not _read_varint(data, mend, &mpos, &stag):
                                    err = 1; break
                                sf = <uint32_t>(stag >> 3)
                                sw = <uint32_t>(stag & 7)
                                if sf == 0:
                                    err = 1; break
                                if sf == 2 and sw == 2:
                                    if not _read_varint(data, mend, &mpos, &sv) or sv > <uint64_t>(mend - mpos):
                                        err = 1; break
                                    name_off = mpos; name_len = <size_t>sv
                                    mpos += <size_t>sv
                                else:
                                    if not _skip_field(data, mend, &mpos, sw):
                                        err = 1; break
                            if err != 0:
                                break
                        else:
                            if not _skip_field(data, eend, &epos, ew):
                                err = 1; break
                    if err != 0:
                        break
                    if _sm_put(
                        &sm,
                        map_key,
                        _classify_stat_key(data + name_off, name_len),
                        name_off,
                        name_len,
                    ) != 0:
                        err = 2; break
                else:
                    if not _skip_field(data, size, &pos, wire):
                        err = 1; break

            # Pass 2: decode events on allowed lines into flat C columns.
            if err == 0 and n_lines > 0:
                if plane_ptr != NULL and _xp_parse_device_ordinal(plane_ptr, plane_len, &dev_ord):
                    is_device = True
                    for li in range(n_lines):
                        ls = &lines[li]
                        if ls.eff_len >= 8 and memcmp(data + ls.eff_off, b"Stream #", 8) == 0:
                            has_stream_prefix = True
                            break
                        if ls.eff_len == 7 and memcmp(data + ls.eff_off, b"XLA Ops", 7) == 0:
                            has_xla_ops = True
                    if has_stream_prefix:
                        line_mode = 1
                    elif has_xla_ops:
                        line_mode = 2

                for li in range(n_lines):
                    if err != 0:
                        break
                    ls = &lines[li]
                    if is_device:
                        if line_mode == 1:
                            if ls.eff_len < 8 or memcmp(data + ls.eff_off, b"Stream #", 8) != 0:
                                continue
                        elif line_mode == 2:
                            if ls.eff_len < 7 or memcmp(data + ls.eff_off, b"XLA Ops", 7) != 0:
                                continue
                    stream_val = <int64_t>((<uint64_t>ls.line_id) & <uint64_t>0x7FFFFFFF)
                    lpos = ls.start
                    lend = ls.end
                    while lpos < lend:
                        if not _read_varint(data, lend, &lpos, &tag):
                            err = 1; break
                        field_num = <uint32_t>(tag >> 3)
                        wire = <uint32_t>(tag & 7)
                        if field_num == 4 and wire == 2:  # XEvent
                            if not _read_varint(data, lend, &lpos, &v) or v > <uint64_t>(lend - lpos):
                                err = 1; break
                            epos = lpos; eend = lpos + <size_t>v; lpos = eend
                            meta_id = 0; offset_ps = 0; dur_ps = 0; is_occ = False
                            acc.has_step_num = 0; acc.has_hlo_op = 0
                            acc.step_num = 0; acc.corr_id = -1; acc.dev_ord = 0
                            acc.arg_name = empty_code; acc.tf_op = empty_code
                            acc.hlo_op = empty_code; acc.hlo_module = empty_code
                            acc.module = empty_code; acc.memcpy_det = empty_code
                            acc.memset_det = empty_code
                            # First scan XEvent fields for metadata_id/offset/dur/occ
                            spos = epos
                            while spos < eend:
                                if not _read_varint(data, eend, &spos, &etag):
                                    err = 1; break
                                ef = <uint32_t>(etag >> 3)
                                ew = <uint32_t>(etag & 7)
                                if ef == 0:
                                    err = 1; break
                                if ef == 1 and ew == 0:
                                    if not _read_varint(data, eend, &spos, &ev_len):
                                        err = 1; break
                                    meta_id = <int64_t>ev_len
                                elif ef == 2 and ew == 0:
                                    if not _read_varint(data, eend, &spos, &ev_len):
                                        err = 1; break
                                    offset_ps = <int64_t>ev_len
                                    is_occ = False
                                elif ef == 3 and ew == 0:
                                    if not _read_varint(data, eend, &spos, &ev_len):
                                        err = 1; break
                                    dur_ps = <int64_t>ev_len
                                elif ef == 5 and ew == 0:
                                    if not _read_varint(data, eend, &spos, &ev_len):
                                        err = 1; break
                                    is_occ = True
                                else:
                                    if not _skip_field(data, eend, &spos, ew):
                                        err = 1; break
                            if err != 0:
                                break
                            dur_ns = _ps_to_ns(dur_ps)
                            if is_occ or dur_ns <= 0:
                                continue
                            start_ns = ls.ts_ns + _ps_to_ns(offset_ps)
                            end_ns = start_ns + dur_ns

                            em_hit = _em_get(&em, meta_id)
                            if em_hit != NULL and em_hit.has_stats:
                                mpos = em_hit.msg_start; mend = em_hit.msg_end
                                while mpos < mend:
                                    if not _read_varint(data, mend, &mpos, &stag):
                                        err = 1; break
                                    sf = <uint32_t>(stag >> 3)
                                    sw = <uint32_t>(stag & 7)
                                    if sf == 5 and sw == 2:
                                        if not _read_varint(data, mend, &mpos, &sv) or sv > <uint64_t>(mend - mpos):
                                            err = 1; break
                                        rc = _apply_xstat_nogil(
                                            data, mpos, mpos + <size_t>sv, &sm, &sp, empty_code, &acc
                                        )
                                        mpos += <size_t>sv
                                        if rc != 0:
                                            err = 2 if rc == -2 else 1; break
                                    else:
                                        if not _skip_field(data, mend, &mpos, sw):
                                            err = 1; break
                                if err != 0:
                                    break

                            # Apply XEvent's own stats (field 4).
                            spos = epos
                            while spos < eend:
                                if not _read_varint(data, eend, &spos, &etag):
                                    err = 1; break
                                ef = <uint32_t>(etag >> 3)
                                ew = <uint32_t>(etag & 7)
                                if ef == 4 and ew == 2:
                                    if not _read_varint(data, eend, &spos, &ev_len) or ev_len > <uint64_t>(eend - spos):
                                        err = 1; break
                                    rc = _apply_xstat_nogil(
                                        data, spos, spos + <size_t>ev_len, &sm, &sp, empty_code, &acc
                                    )
                                    spos += <size_t>ev_len
                                    if rc != 0:
                                        err = 2 if rc == -2 else 1; break
                                else:
                                    if not _skip_field(data, eend, &spos, ew):
                                        err = 1; break
                            if err != 0:
                                break

                            if acc.has_step_num and not is_device:
                                if (
                                    _xi64_push(&s_id, acc.step_num) != 0
                                    or _xi64_push(&s_start, start_ns) != 0
                                    or _xi64_push(&s_end, end_ns) != 0
                                ):
                                    err = 2; break
                                continue

                            if em_hit != NULL:
                                if em_hit.disp_len > 0:
                                    ename_ptr = data + em_hit.disp_off
                                    ename_len = em_hit.disp_len
                                else:
                                    ename_ptr = data + em_hit.name_off
                                    ename_len = em_hit.name_len
                            else:
                                ename_ptr = NULL; ename_len = 0

                            if (
                                not is_device
                                and acc.arg_name != empty_code
                                and ename_len >= 37
                                and memcmp(ename_ptr, b"CommonPjRtLoadedExecutable::Execute (", 37) == 0
                            ):
                                if (
                                    _xi32_push(&ex_mod, acc.arg_name) != 0
                                    or _xi64_push(&ex_start, start_ns) != 0
                                    or _xi64_push(&ex_end, end_ns) != 0
                                ):
                                    err = 2; break

                            if not is_device and not acc.has_hlo_op:
                                if acc.corr_id >= 0:
                                    ename_code = _xsp_intern(&sp, ename_ptr, ename_len) if ename_len > 0 else empty_code
                                    if (
                                        ename_code < 0
                                        or _xi32_push(&rc_name, ename_code) != 0
                                        or _xi64_push(&rc_start, start_ns) != 0
                                        or _xi64_push(&rc_end, end_ns) != 0
                                        or _xi64_push(&rc_thread, ls.line_id) != 0
                                        or _xi64_push(&rc_corr, acc.corr_id) != 0
                                    ):
                                        err = 2; break
                                continue

                            ename_code = _xsp_intern(&sp, ename_ptr, ename_len) if ename_len > 0 else empty_code
                            mod_code = acc.hlo_module if acc.hlo_module != empty_code else acc.module
                            det_code = acc.memcpy_det if acc.memcpy_det != empty_code else acc.memset_det
                            if (
                                ename_code < 0
                                or _xi32_push(&op_name, ename_code) != 0
                                or _xi32_push(&op_arg_name, acc.arg_name) != 0
                                or _xi32_push(&op_tf_op, acc.tf_op) != 0
                                or _xi32_push(&op_hlo_op, acc.hlo_op) != 0
                                or _xi32_push(&op_mod, mod_code) != 0
                                or _xi32_push(&op_det, det_code) != 0
                                or _xi64_push(&op_start, start_ns) != 0
                                or _xi64_push(&op_end, end_ns) != 0
                                or _xi64_push(&op_stream, stream_val) != 0
                                or _xi64_push(&op_dev, dev_ord if is_device else acc.dev_ord) != 0
                                or _xi64_push(&op_corr, acc.corr_id) != 0
                            ):
                                err = 2; break
                        else:
                            if not _skip_field(data, lend, &lpos, wire):
                                err = 1; break

        if err == 2:
            raise MemoryError()
        if err == 1:
            raise ValueError("invalid XPlane protobuf")

        str_list = []
        for si in range(sp.count):
            str_list.append(_decode_utf8(sp.arena.data + sp.off[si], sp.slen[si]))

        return {
            "strings": str_list,
            "s_id": _xi64_np(&s_id),
            "s_start": _xi64_np(&s_start),
            "s_end": _xi64_np(&s_end),
            "ex_mod": _xi32_np(&ex_mod),
            "ex_start": _xi64_np(&ex_start),
            "ex_end": _xi64_np(&ex_end),
            "rc_name": _xi32_np(&rc_name),
            "rc_start": _xi64_np(&rc_start),
            "rc_end": _xi64_np(&rc_end),
            "rc_thread": _xi64_np(&rc_thread),
            "rc_corr": _xi64_np(&rc_corr),
            "op_name": _xi32_np(&op_name),
            "op_arg_name": _xi32_np(&op_arg_name),
            "op_tf_op": _xi32_np(&op_tf_op),
            "op_hlo_op": _xi32_np(&op_hlo_op),
            "op_mod": _xi32_np(&op_mod),
            "op_det": _xi32_np(&op_det),
            "op_start": _xi64_np(&op_start),
            "op_end": _xi64_np(&op_end),
            "op_stream": _xi64_np(&op_stream),
            "op_dev": _xi64_np(&op_dev),
            "op_corr": _xi64_np(&op_corr),
        }
    finally:
        if lines != NULL: free(lines)
        _sm_free(&sm); _em_free(&em); _xsp_free(&sp)
        _xi64_free(&s_id); _xi64_free(&s_start); _xi64_free(&s_end)
        _xi32_free(&ex_mod); _xi64_free(&ex_start); _xi64_free(&ex_end)
        _xi32_free(&rc_name); _xi64_free(&rc_start); _xi64_free(&rc_end)
        _xi64_free(&rc_thread); _xi64_free(&rc_corr)
        _xi32_free(&op_name); _xi32_free(&op_arg_name); _xi32_free(&op_tf_op)
        _xi32_free(&op_hlo_op); _xi32_free(&op_mod); _xi32_free(&op_det)
        _xi64_free(&op_start); _xi64_free(&op_end); _xi64_free(&op_stream)
        _xi64_free(&op_dev); _xi64_free(&op_corr)
