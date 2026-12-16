# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Streaming JSON event-array splitter.

Validates top-level JSON structure and traceEvents array punctuation while
splitting the array into valid JSON chunk buffers independent of read block
boundaries.
"""

from libc.stdint cimport uint8_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memchr, memcmp, memcpy

from cpython.bytes cimport PyBytes_FromStringAndSize

cdef size_t _INFO_LIMIT = 4 * 1024 * 1024
cdef size_t _KEY_LIMIT = 256

cdef enum _Slot:
    _SLOT_START = 0
    _SLOT_AFTER_VALUE = 1
    _SLOT_AFTER_COMMA = 2

cdef enum _SplitErr:
    _SERR_NONE = 0
    _SERR_OOM = 1
    _SERR_EXTRA_DATA = 2
    _SERR_ROOT_TYPE = 3
    _SERR_MISSING_COMMA = 4
    _SERR_DUP_EVENTS = 5
    _SERR_UNBALANCED = 6
    _SERR_TRAILING_COMMA = 7
    _SERR_UNEXPECTED_COMMA = 8


cdef struct _ByteBuf:
    unsigned char* data
    size_t length
    size_t cap


cdef inline bint _bb_reserve(_ByteBuf* b, size_t need) noexcept nogil:
    cdef size_t new_cap
    cdef unsigned char* grown
    if need <= b.cap:
        return True
    new_cap = b.cap * 2 if b.cap >= 256 else 256
    while new_cap < need:
        new_cap *= 2
    grown = <unsigned char*>realloc(b.data, new_cap)
    if grown == NULL:
        return False
    b.data = grown
    b.cap = new_cap
    return True


cdef inline bint _bb_push(_ByteBuf* b, unsigned char c) noexcept nogil:
    if b.length == b.cap:
        if not _bb_reserve(b, b.length + 1):
            return False
    b.data[b.length] = c
    b.length += 1
    return True


cdef inline bint _bb_append(
    _ByteBuf* b, const unsigned char* src, size_t n
) noexcept nogil:
    if n == 0:
        return True
    if b.length + n > b.cap:
        if not _bb_reserve(b, b.length + n):
            return False
    memcpy(b.data + b.length, src, n)
    b.length += n
    return True


cdef class JsonSplitter:
    """Streaming JSON splitter cutting ``traceEvents`` into chunk buffers."""

    cdef size_t chunk_bytes
    cdef bint want_info
    cdef _ByteBuf buf
    cdef _ByteBuf stack
    cdef _ByteBuf key
    cdef _ByteBuf info
    cdef bint in_string
    cdef bint escape
    cdef bint started
    cdef bint done
    cdef bint expect_key
    cdef bint capture_key
    cdef bint in_events
    cdef bint events_seen
    cdef bint in_unquoted
    cdef int nested
    cdef size_t events_depth
    cdef uint8_t slot
    cdef bint in_scalar
    cdef bint capture_info

    def __cinit__(
        self, size_t chunk_bytes, bint capture_distributed_info=False
    ) -> None:
        self.chunk_bytes = chunk_bytes
        self.want_info = capture_distributed_info
        self.buf.data = NULL
        self.buf.length = 0
        self.buf.cap = 0
        self.stack.data = NULL
        self.stack.length = 0
        self.stack.cap = 0
        self.key.data = NULL
        self.key.length = 0
        self.key.cap = 0
        self.info.data = NULL
        self.info.length = 0
        self.info.cap = 0
        self.in_string = False
        self.escape = False
        self.started = False
        self.done = False
        self.expect_key = False
        self.capture_key = False
        self.in_events = False
        self.events_seen = False
        self.in_unquoted = False
        self.nested = 0
        self.events_depth = 0
        self.slot = _SLOT_START
        self.in_scalar = False
        self.capture_info = False

    def __dealloc__(self) -> None:
        free(self.buf.data)
        free(self.stack.data)
        free(self.key.data)
        free(self.info.data)

    cdef inline bint _key_is(self, const char* lit, size_t n) noexcept nogil:
        return self.key.length == n and memcmp(self.key.data, lit, n) == 0

    cdef inline int _check_start(self, unsigned char c) noexcept nogil:
        if self.stack.length == 0:
            if self.done:
                return _SERR_EXTRA_DATA
            if not self.started:
                if c != 123 and c != 91:  # '{', '['
                    return _SERR_ROOT_TYPE
                self.started = True
        return _SERR_NONE

    cdef inline int _event_value(self) noexcept nogil:
        if self.slot == _SLOT_AFTER_VALUE:
            return _SERR_MISSING_COMMA
        self.slot = _SLOT_AFTER_VALUE
        return _SERR_NONE

    cdef inline bint _note(self, unsigned char c) noexcept nogil:
        if self.capture_key and self.key.length < _KEY_LIMIT:
            if not _bb_push(&self.key, c):
                return False
        if self.capture_info and self.info.length < _INFO_LIMIT:
            if not _bb_push(&self.info, c):
                return False
        return True

    cdef inline bint _reserve_chunk(self) noexcept nogil:
        cdef size_t target = self.chunk_bytes + (self.chunk_bytes >> 3)
        cdef size_t cap_limit = <size_t>1 << 27
        if target > cap_limit:
            target = cap_limit
        target += 64
        if target < 128:
            target = 128
        return _bb_reserve(&self.buf, target)

    cdef const unsigned char* _skip_event(
        self, const unsigned char* p, const unsigned char* end
    ) noexcept nogil:
        cdef int depth = self.nested
        cdef unsigned char c
        cdef const unsigned char* content
        cdef const unsigned char* hit
        cdef const unsigned char* r
        cdef size_t slashes
        while p < end:
            c = p[0]
            if c == 34:  # '"'
                p += 1
                content = p
                while True:
                    hit = <const unsigned char*>memchr(p, 34, <size_t>(end - p))
                    if hit == NULL:
                        slashes = 0
                        r = end
                        while r > content and (r - 1)[0] == 92:  # '\\'
                            slashes += 1
                            r -= 1
                        self.in_string = True
                        self.escape = (slashes & 1) == 1
                        self.nested = depth
                        return end
                    slashes = 0
                    r = hit
                    while r > content and (r - 1)[0] == 92:
                        slashes += 1
                        r -= 1
                    p = hit + 1
                    if (slashes & 1) == 0:
                        break
                continue
            p += 1
            if c == 123 or c == 91:  # '{' or '['
                depth += 1
            elif c == 125 or c == 93:  # '}' or ']'
                depth -= 1
                if depth == 0:
                    self.in_unquoted = False
                    self.nested = 0
                    return p
        self.nested = depth
        return p

    def feed(self, const unsigned char[::1] block) -> list[bytes]:
        """Feeds the next input block and returns any complete JSON chunk bytes."""
        cdef size_t n = <size_t>block.shape[0]
        if n == 0:
            return []
        cdef const unsigned char* base = &block[0]
        cdef const unsigned char* p = base
        cdef const unsigned char* end = base + n
        cdef const unsigned char* seg = base if self.in_events else NULL
        cdef list emitted = []
        cdef int err = _SERR_NONE
        cdef unsigned char c
        cdef bint capturing, was_capturing_info
        cdef size_t pending
        cdef bint emit_now = False

        while p < end:
            emit_now = False
            with nogil:
                while p < end:
                    c = p[0]
                    if self.in_string:
                        capturing = self.capture_key or self.capture_info
                        if self.escape:
                            self.escape = False
                            if capturing and not self._note(c):
                                err = _SERR_OOM
                                break
                            p += 1
                            continue
                        if not capturing:
                            while p < end and p[0] != 34 and p[0] != 92:
                                p += 1
                            if p == end:
                                break
                            c = p[0]
                        if c == 92:  # '\\'
                            self.escape = True
                            if capturing and not self._note(c):
                                err = _SERR_OOM
                                break
                        elif c == 34:  # '"'
                            self.in_string = False
                            self.capture_key = False
                            if self.capture_info and not self._note(c):
                                err = _SERR_OOM
                                break
                        elif capturing:
                            if not self._note(c):
                                err = _SERR_OOM
                                break
                        p += 1
                        continue

                    if self.in_unquoted:
                        p = self._skip_event(p, end)
                        continue

                    was_capturing_info = self.capture_info
                    if (
                        c == 34 or c == 123 or c == 91 or c == 125 or c == 93
                        or c == 44 or c == 58 or c == 32 or c == 9
                        or c == 10 or c == 13
                    ):
                        self.in_scalar = False

                    if c == 34:  # '"'
                        if self.stack.length == 0:
                            err = self._check_start(c)
                            if err != _SERR_NONE:
                                break
                        if self.in_events and self.stack.length == self.events_depth:
                            err = self._event_value()
                            if err != _SERR_NONE:
                                break
                        self.in_string = True
                        if (
                            self.stack.length == 1
                            and self.stack.data[0] == 123
                            and self.expect_key
                        ):
                            self.capture_key = True
                            self.key.length = 0
                        p += 1
                    elif c == 123 or c == 91:  # '{' or '['
                        if self.in_events and self.stack.length == self.events_depth:
                            err = self._event_value()
                            if err != _SERR_NONE:
                                break
                            self.in_unquoted = True
                            self.nested = 1
                            p += 1
                        else:
                            err = self._check_start(c)
                            if err != _SERR_NONE:
                                break
                            if (
                                self.events_seen
                                and c == 91
                                and self.stack.length == 1
                                and self.stack.data[0] == 123
                                and self._key_is("traceEvents", 11)
                            ):
                                err = _SERR_DUP_EVENTS
                                break
                            if not _bb_push(&self.stack, c):
                                err = _SERR_OOM
                                break
                            p += 1
                            if (
                                not self.events_seen
                                and c == 91
                                and (
                                    self.stack.length == 1
                                    or (
                                        self.stack.length == 2
                                        and self.stack.data[0] == 123
                                        and self._key_is("traceEvents", 11)
                                    )
                                )
                            ):
                                self.in_events = True
                                self.events_seen = True
                                self.events_depth = self.stack.length
                                self.slot = _SLOT_START
                                self.buf.length = 0
                                if not self._reserve_chunk() or not _bb_push(&self.buf, 91):
                                    err = _SERR_OOM
                                    break
                                seg = p
                            elif (
                                self.want_info
                                and self.stack.length == 2
                                and self.stack.data[0] == 123
                                and c == 123
                                and self._key_is("distributedInfo", 15)
                            ):
                                self.capture_info = True
                                self.info.length = 0
                            elif self.stack.length == 1 and c == 123:
                                self.expect_key = True
                    elif c == 125 or c == 93:  # '}' or ']'
                        if self.stack.length == 0:
                            err = _SERR_UNBALANCED
                            break
                        if self.in_events and self.stack.length == self.events_depth:
                            if self.slot == _SLOT_AFTER_COMMA:
                                err = _SERR_TRAILING_COMMA
                                break
                            if seg != NULL and p > seg:
                                if not _bb_append(&self.buf, seg, <size_t>(p - seg)):
                                    err = _SERR_OOM
                                    break
                            seg = NULL
                            self.in_events = False
                            if not _bb_push(&self.buf, 93):  # ']'
                                err = _SERR_OOM
                                break
                            self.stack.length -= 1
                            if self.capture_info and self.stack.length == 1:
                                self.capture_info = False
                            p += 1
                            if self.stack.length == 0:
                                self.done = True
                            if was_capturing_info or self.capture_info:
                                if self.info.length < _INFO_LIMIT:
                                    if not _bb_push(&self.info, c):
                                        err = _SERR_OOM
                                        break
                            emit_now = True
                            break
                        self.stack.length -= 1
                        if self.capture_info and self.stack.length == 1:
                            self.capture_info = False
                        p += 1
                        if self.stack.length == 0:
                            self.done = True
                    elif c == 44:  # ','
                        if self.stack.length == 0:
                            err = self._check_start(c)
                            if err != _SERR_NONE:
                                break
                        if self.stack.length == 1 and self.stack.data[0] == 123:
                            self.expect_key = True
                            p += 1
                        elif self.in_events and self.stack.length == self.events_depth:
                            if self.slot != _SLOT_AFTER_VALUE:
                                err = _SERR_UNEXPECTED_COMMA
                                break
                            self.slot = _SLOT_AFTER_COMMA
                            pending = self.buf.length + (
                                <size_t>(p - seg) if seg != NULL else 0
                            )
                            if pending >= self.chunk_bytes:
                                if seg != NULL and p > seg:
                                    if not _bb_append(&self.buf, seg, <size_t>(p - seg)):
                                        err = _SERR_OOM
                                        break
                                if not _bb_push(&self.buf, 93):  # ']'
                                    err = _SERR_OOM
                                    break
                                p += 1
                                seg = p
                                emit_now = True
                                break
                            p += 1
                        else:
                            p += 1
                    elif c == 58:  # ':'
                        if self.stack.length == 0:
                            err = self._check_start(c)
                            if err != _SERR_NONE:
                                break
                        if self.stack.length == 1 and self.stack.data[0] == 123:
                            self.expect_key = False
                        p += 1
                    elif c == 32 or c == 9 or c == 10 or c == 13:
                        p += 1
                    else:
                        err = self._check_start(c)
                        if err != _SERR_NONE:
                            break
                        if (
                            self.in_events
                            and self.stack.length == self.events_depth
                            and not self.in_scalar
                        ):
                            err = self._event_value()
                            if err != _SERR_NONE:
                                break
                            self.in_scalar = True
                        p += 1

                    if was_capturing_info or self.capture_info:
                        if self.info.length < _INFO_LIMIT:
                            if not _bb_push(&self.info, c):
                                err = _SERR_OOM
                                break

            if err != _SERR_NONE:
                self._raise_err(err)
            if emit_now:
                emitted.append(
                    PyBytes_FromStringAndSize(
                        <const char*>self.buf.data, <Py_ssize_t>self.buf.length
                    )
                )
                self.buf.length = 0
                if self.in_events:
                    if not self._reserve_chunk() or not _bb_push(&self.buf, 91):
                        raise MemoryError()

        if seg != NULL and end > seg:
            if not _bb_append(&self.buf, seg, <size_t>(end - seg)):
                raise MemoryError()
        return emitted

    cdef void _raise_err(self, int err) except *:
        if err == _SERR_OOM:
            raise MemoryError()
        if err == _SERR_EXTRA_DATA:
            raise ValueError("extra data after the trace JSON")
        if err == _SERR_ROOT_TYPE:
            raise ValueError("trace JSON must be an object or an array")
        if err == _SERR_MISSING_COMMA:
            raise ValueError("missing comma between trace events")
        if err == _SERR_DUP_EVENTS:
            raise ValueError("trace JSON has more than one traceEvents array")
        if err == _SERR_UNBALANCED:
            raise ValueError("unbalanced brackets in trace JSON")
        if err == _SERR_TRAILING_COMMA:
            raise ValueError("trailing comma in the trace events")
        if err == _SERR_UNEXPECTED_COMMA:
            raise ValueError("unexpected comma in the trace events")

    def finish(self) -> None:
        """Validates that the JSON stream ended cleanly outside any open value."""
        if (
            self.in_string
            or self.in_unquoted
            or self.stack.length != 0
            or not self.started
        ):
            raise ValueError("trace JSON ends early")

    def info_bytes(self) -> bytes:
        """Returns the captured top-level ``distributedInfo`` JSON bytes."""
        if self.info.length == 0:
            return b""
        return PyBytes_FromStringAndSize(
            <const char*>self.info.data, <Py_ssize_t>self.info.length
        )
