#pragma once

#include <pybind11/pybind11.h>

#include "compressed/detail/scratch_buffer_pool.h"

namespace py = pybind11;


namespace compressed_py
{

    /// \brief Bind the functions for the scratch pool, which holds host buffers.
    inline void bind_scratch_pool(py::module_& m)
    {
        m.def("clear_scratch_pool", []() { compressed::clear_scratch_pool(); }, R"doc(
Release the buffers currently cached by the global scratch pool.

Compression and decompression reuse temporary buffers, which stay allocated until the pool is
cleared. This can be useful after processing a large batch.

Buffers that are in use are not affected and are returned to the pool as normal.
        )doc");

        m.def("scratch_pool_cached_bytes", []() { return compressed::scratch_pool_cached_bytes(); }, R"doc(
:returns: The number of bytes currently cached by the scratch pool, excluding buffers checked out
          by in-flight operations. 0 if no pool is alive.
        )doc");

        m.def("scratch_pool_cached_buffers", []() { return compressed::scratch_pool_cached_buffers(); }, R"doc(
:returns: The number of buffers currently cached by the scratch pool, excluding buffers checked out
          by in-flight operations. 0 if no pool is alive.
        )doc");
    }

} // namespace compressed_py
