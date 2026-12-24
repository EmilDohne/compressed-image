/*
Calling a python function with the pixels of an image while it is being read.

This header file includes the following:

clear_frames
    Removes the local variables of the functions an exception was raised from.

call_postprocess
    Calls the function and checks that it modified the pixels in place and did not keep them.

make_postprocess
    Wraps a python function for compressed::read_options::postprocess.
*/

#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <span>
#include <stdexcept>


namespace py = pybind11;

namespace compressed_py
{
    /// \brief Remove the local variables of all functions that `error` was raised from.
    ///
    /// The traceback of an exception holds these, so the pixels could be accessed after they were freed. It still names
    /// the functions and lines afterwards.
    inline void clear_frames(const py::error_already_set& error)
    {
        const py::object clear = py::module_::import("traceback").attr("clear_frames");
        if (error.trace())
        {
            clear(error.trace());
        }
        // The exceptions that were being handled when this one was raised.
        py::object context = error.value().attr("__context__");
        while (!context.is_none())
        {
            clear(context.attr("__traceback__"));
            context = context.attr("__context__");
        }
    }

    /// \brief Call the python function `postprocess`. The GIL has to be held.
    ///
    /// \param postprocess The function to call.
    /// \param channel_idx The index of the channel in the file.
    /// \param pixels      A view of the pixels, which are freed after this call.
    ///
    /// \throws py::type_error if the function returns anything but None or `pixels`.
    /// \throws std::runtime_error if there are still references to `pixels` after the call.
    inline void call_postprocess(const py::function& postprocess, const size_t channel_idx, const py::array& pixels)
    {
        try
        {
            const py::object result = postprocess(channel_idx, pixels);
            if (!result.is_none() && !result.is(pixels))
            {
                throw py::type_error(
                    "postprocess has to modify the pixels in place and must not return anything else, "
                    "e.g. use 'pixels *= 2' instead of 'return pixels * 2'.");
            }
        }
        catch (const py::error_already_set& error)
        {
            clear_frames(error);
            throw;
        }

        if (pixels.ref_count() > 1)
        {
            // The reference may be part of a cycle that is no longer in use.
            py::module_::import("gc").attr("collect")();
        }
        if (pixels.ref_count() > 1)
        {
            throw std::runtime_error(
                "postprocess kept a reference to the pixels, which are only valid during the call. "
                "Use 'pixels.copy()' to keep them.");
        }
    }

    /// \brief Wrap a python function for `compressed::read_options::postprocess`, which is empty for a nullopt.
    ///
    /// \param postprocess The function, which has to outlive the returned one.
    template<typename T>
    std::function<void(size_t, std::span<T>)> make_postprocess(const std::optional<py::function>& postprocess)
    {
        if (!postprocess)
        {
            return {};
        }
        // This is copied and destroyed without the GIL, so it only refers to the python function.
        return [&function = *postprocess](const size_t channel_idx, const std::span<T> pixels)
        {
            const py::gil_scoped_acquire acquire;
            // This would copy the pixels if it did not have a base.
            const py::array_t<T> view(static_cast<py::ssize_t>(pixels.size()), pixels.data(), py::none());
            call_postprocess(function, channel_idx, view);
        };
    }
} // namespace compressed_py
