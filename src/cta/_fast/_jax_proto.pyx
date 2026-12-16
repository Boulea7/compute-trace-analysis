# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Pure-C Cython protobuf wire decoders for JAX XPlane and Perfetto traces."""

from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.unicode cimport PyUnicode_DecodeUTF8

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
