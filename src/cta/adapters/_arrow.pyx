# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Arrow C Data Interface exporter for flat UTF-8 string buffers.

Implements the Arrow PyCapsule Interface (``__arrow_c_array__``) for
ingesting ``(offsets, utf8_bytes)`` string columns into Polars.
"""

from libc.stdint cimport int64_t, uint8_t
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
        self._offsets = np.ascontiguousarray(offsets_i64, dtype=np.int64)
        self._data = np.ascontiguousarray(data_u8, dtype=np.uint8)
        cdef const int64_t[::1] off = self._offsets
        cdef Py_ssize_t n = off.shape[0]
        cdef Py_ssize_t i
        if n < 1:
            raise ValueError("offsets must have length >= 1")
        if off[0] < 0 or off[n - 1] > self._data.shape[0]:
            raise ValueError("offsets must lie within the data buffer")
        for i in range(n - 1):
            if off[i] > off[i + 1]:
                raise ValueError("offsets must be non-decreasing")
        self._length = n - 1

    def __arrow_c_array__(self, requested_schema=None):
        cdef const int64_t[::1] off_view = self._offsets
        cdef const uint8_t[::1] dat_view = self._data
        cdef ArrowSchema* schema = <ArrowSchema*>calloc(1, sizeof(ArrowSchema))
        cdef ArrowArray* arr = <ArrowArray*>calloc(1, sizeof(ArrowArray))
        cdef _ArrayPrivate* priv = <_ArrayPrivate*>calloc(
            1, sizeof(_ArrayPrivate)
        )
        if schema == NULL or arr == NULL or priv == NULL:
            free(schema)
            free(arr)
            free(priv)
            raise MemoryError()

        schema.format = "U"  # Arrow LargeUtf8 (int64 offsets)
        schema.name = ""
        schema.release = _release_schema

        priv.offsets_owner = <PyObject*>self._offsets
        priv.data_owner = <PyObject*>self._data
        priv.buffers[0] = NULL
        priv.buffers[1] = <const void*>&off_view[0]
        priv.buffers[2] = (
            <const void*>&dat_view[0] if dat_view.shape[0] > 0 else NULL
        )

        arr.length = self._length
        arr.n_buffers = 3
        arr.buffers = priv.buffers
        arr.release = _release_array
        arr.private_data = priv

        try:
            schema_cap = PyCapsule_New(
                schema, "arrow_schema", _schema_capsule_destructor
            )
        except BaseException:
            free(schema)
            free(arr)
            free(priv)
            raise
        try:
            array_cap = PyCapsule_New(
                arr, "arrow_array", _array_capsule_destructor
            )
        except BaseException:
            free(arr)
            free(priv)
            raise
        Py_INCREF(self._offsets)
        Py_INCREF(self._data)
        return (schema_cap, array_cap)


def large_string_from_ends(object ends, object byte_buf) -> LargeStringArray:
    """Builds a zero-copy Arrow LargeString wrapper from end offsets + bytes."""
    offsets = np.zeros(len(ends) + 1, dtype=np.int64)
    offsets[1:] = ends
    return LargeStringArray(offsets, byte_buf)
