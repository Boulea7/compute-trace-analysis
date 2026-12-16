# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Zero-copy Arrow C Data Interface exporter for flat UTF-8 string buffers.

Implements the Arrow PyCapsule Interface (``__arrow_c_array__``) directly in C
so Polars ingests ``(offsets, utf8_bytes)`` buffers without needing ``pyarrow``.
"""

from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport calloc, free
from cpython.ref cimport PyObject, Py_INCREF, Py_XDECREF
from cpython.pycapsule cimport PyCapsule_New, PyCapsule_GetPointer

import numpy as np


cdef struct ArrowSchema:
    const char* format
    const char* name
    const char* metadata
    int64_t flags
    int64_t n_children
    ArrowSchema** children
    ArrowSchema* dictionary
    void (*release)(ArrowSchema*) noexcept nogil
    void* private_data


cdef struct ArrowArray:
    int64_t length
    int64_t null_count
    int64_t offset
    int64_t n_buffers
    int64_t n_children
    const void** buffers
    ArrowArray** children
    ArrowArray* dictionary
    void (*release)(ArrowArray*) noexcept nogil
    void* private_data


cdef struct _ArrayPrivate:
    PyObject* offsets_owner
    PyObject* data_owner
    const void* buffers[3]


cdef void _release_schema(ArrowSchema* schema) noexcept nogil:
    if schema == NULL or schema.release == NULL:
        return
    schema.release = NULL


cdef void _release_array(ArrowArray* arr) noexcept nogil:
    cdef _ArrayPrivate* priv
    if arr == NULL or arr.release == NULL:
        return
    priv = <_ArrayPrivate*>arr.private_data
    arr.release = NULL
    arr.private_data = NULL
    if priv != NULL:
        with gil:
            Py_XDECREF(priv.offsets_owner)
            Py_XDECREF(priv.data_owner)
        free(priv)


cdef void _schema_capsule_destructor(object capsule) noexcept:
    cdef ArrowSchema* schema = <ArrowSchema*>PyCapsule_GetPointer(
        capsule, "arrow_schema"
    )
    if schema != NULL:
        if schema.release != NULL:
            schema.release(schema)
        free(schema)


cdef void _array_capsule_destructor(object capsule) noexcept:
    cdef ArrowArray* arr = <ArrowArray*>PyCapsule_GetPointer(
        capsule, "arrow_array"
    )
    if arr != NULL:
        if arr.release != NULL:
            arr.release(arr)
        free(arr)


cdef class LargeStringArray:
    """Zero-copy Arrow C Data Interface wrapper for a UTF-8 LargeString array.

    Polars consumes this directly via ``pl.from_arrow(arr)`` using the standard
    Arrow PyCapsule protocol (``__arrow_c_array__``).
    """

    cdef object _offsets
    cdef object _data
    cdef Py_ssize_t _length

    def __cinit__(self, object offsets_i64, object data_u8):
        cdef int64_t[::1] off_view = np.ascontiguousarray(
            offsets_i64, dtype=np.int64
        )
        cdef uint8_t[::1] dat_view = np.ascontiguousarray(
            data_u8, dtype=np.uint8
        )
        if off_view.shape[0] < 1:
            raise ValueError("offsets must have length >= 1")
        self._offsets = np.asarray(off_view)
        self._data = np.asarray(dat_view)
        self._length = off_view.shape[0] - 1

    def __arrow_c_array__(self, requested_schema=None):
        cdef int64_t[::1] off_view = self._offsets
        cdef uint8_t[::1] dat_view = self._data
        cdef ArrowSchema* schema = <ArrowSchema*>calloc(1, sizeof(ArrowSchema))
        cdef ArrowArray* arr = <ArrowArray*>calloc(1, sizeof(ArrowArray))
        cdef _ArrayPrivate* priv = <_ArrayPrivate*>calloc(
            1, sizeof(_ArrayPrivate)
        )
        if schema == NULL or arr == NULL or priv == NULL:
            if schema != NULL:
                free(schema)
            if arr != NULL:
                free(arr)
            if priv != NULL:
                free(priv)
            raise MemoryError()

        schema.format = "U"  # Arrow LargeUtf8 (int64 offsets)
        schema.name = ""
        schema.metadata = NULL
        schema.flags = 0
        schema.n_children = 0
        schema.children = NULL
        schema.dictionary = NULL
        schema.release = _release_schema
        schema.private_data = NULL

        Py_INCREF(self._offsets)
        Py_INCREF(self._data)
        priv.offsets_owner = <PyObject*>self._offsets
        priv.data_owner = <PyObject*>self._data
        priv.buffers[0] = NULL
        priv.buffers[1] = <const void*>&off_view[0]
        priv.buffers[2] = (
            <const void*>&dat_view[0] if dat_view.shape[0] > 0 else NULL
        )

        arr.length = self._length
        arr.null_count = 0
        arr.offset = 0
        arr.n_buffers = 3
        arr.n_children = 0
        arr.buffers = priv.buffers
        arr.children = NULL
        arr.dictionary = NULL
        arr.release = _release_array
        arr.private_data = priv

        schema_cap = PyCapsule_New(
            schema, "arrow_schema", _schema_capsule_destructor
        )
        array_cap = PyCapsule_New(
            arr, "arrow_array", _array_capsule_destructor
        )
        return (schema_cap, array_cap)


def large_string_from_ends(object ends, object byte_buf) -> LargeStringArray:
    """Builds a zero-copy Arrow LargeString wrapper from end offsets + bytes."""
    cdef object ends_arr = np.ascontiguousarray(ends)
    cdef Py_ssize_t n = ends_arr.shape[0]
    cdef object offsets_arr = np.empty(n + 1, dtype=np.int64)
    cdef int64_t[::1] out = offsets_arr
    cdef int64_t[::1] src_i64
    cdef uint64_t[::1] src_u64
    cdef Py_ssize_t i

    out[0] = 0
    if n > 0:
        if ends_arr.dtype == np.int64:
            src_i64 = ends_arr
            with nogil:
                for i in range(n):
                    out[i + 1] = src_i64[i]
        elif ends_arr.dtype == np.uint64:
            src_u64 = ends_arr
            with nogil:
                for i in range(n):
                    out[i + 1] = <int64_t>src_u64[i]
        else:
            src_i64 = np.ascontiguousarray(ends_arr, dtype=np.int64)
            with nogil:
                for i in range(n):
                    out[i + 1] = src_i64[i]
    return LargeStringArray(offsets_arr, byte_buf)
