#pragma once

#include <pybind11/pybind11.h>

#include "compressed/detail/scratch_buffer_pool.h"

namespace py = pybind11;


namespace compressed_py
{

    /// Bind the module-level scratch pool controls.
    ///
    /// These sit at `compressed_image.` rather than under `compressed_image.cuda` on purpose: the
    /// scratch pool holds host buffers and exists whether or not a gpu is involved.
    void bind_scratch_pool(py::module_& m)
    {
        m.def("clear_scratch_pool", []()
        {
            compressed::clear_scratch_pool();
        }, R"doc(
Release the buffers currently cached by the global scratch pool.

Compression and decompression reuse pooled temporary buffers instead of reallocating per call, so
the pool grows to the high-water mark of the work done so far and stays there. Clearing it hands
that memory back - useful after a large batch, before handing the process over to something else.

This does not invalidate any live channels or in-flight operations: buffers currently checked out
are unaffected and are returned to the pool as normal.
        )doc");

        m.def("scratch_pool_cached_bytes", []()
        {
            return compressed::scratch_pool_cached_bytes();
        }, R"doc(
:returns: The number of bytes currently cached by the scratch pool, excluding buffers checked out
          by in-flight operations. 0 if no pool is alive.
        )doc");

        m.def("scratch_pool_cached_buffers", []()
        {
            return compressed::scratch_pool_cached_buffers();
        }, R"doc(
:returns: The number of buffers currently cached by the scratch pool, excluding buffers checked out
          by in-flight operations. 0 if no pool is alive.
        )doc");
    }

} // compressed_py
