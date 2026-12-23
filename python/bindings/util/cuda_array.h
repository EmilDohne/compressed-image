#pragma once

#include <Imath/half.h>
#include <compressed/cuda/memory.h>
#include <cstdint>
#include <format>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace compressed_py
{
    /// \brief Device memory from python, described by the `__cuda_array_interface__` of CuPy, PyTorch, Numba and
    /// others.
    ///
    /// See https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html
    struct cuda_array
    {
        std::uintptr_t ptr = 0;
        bool readonly = false;
        std::vector<size_t> shape;
        std::string typestr;
        /// The stream that may still access the memory, or nullopt if no synchronization is required.
        std::optional<cudaStream_t> stream;

        /// \brief The number of elements of the array.
        [[nodiscard]] size_t size() const
        {
            size_t count = 1;
            for (const auto extent : shape)
            {
                count *= extent;
            }
            return count;
        }

        /// \brief The width and height of a 2D (height, width) array.
        [[nodiscard]] std::pair<size_t, size_t> width_height(std::string_view what) const
        {
            if (shape.size() != 2)
            {
                throw py::value_error(
                    std::format("{}: expected a 2D (height, width) array, got {} dimensions", what, shape.size()));
            }
            return {shape[1], shape[0]};
        }

        /// \brief The elements of the array.
        template<typename T>
        [[nodiscard]] compressed::cuda::device_span<T> span() const
        {
            return compressed::cuda::device_span<T>(reinterpret_cast<T*>(ptr), this->size());
        }
    };

    /// \brief Read and validate the `__cuda_array_interface__` of `obj`.
    ///
    /// \param obj The array to describe.
    /// \param writable Whether the array has to be writable.
    /// \param what The function that was called, for error messages.
    ///
    /// \throws TypeError if `obj` does not implement the interface, ValueError for non-contiguous or read-only
    ///         (when `writable`) arrays.
    inline cuda_array parse_cuda_array(const py::handle& obj, bool writable, std::string_view what)
    {
        if (!py::hasattr(obj, "__cuda_array_interface__"))
        {
            throw py::type_error(
                std::format(
                    "{}: expected a CUDA array (an object implementing __cuda_array_interface__, e.g. a CuPy array "
                    "or a PyTorch cuda tensor), got '{}'",
                    what,
                    py::str(py::type::of(obj)).cast<std::string>()));
        }
        const py::dict description = obj.attr("__cuda_array_interface__");

        cuda_array out;
        const py::tuple data = description["data"];
        out.ptr = data[0].cast<std::uintptr_t>();
        out.readonly = data[1].cast<bool>();
        out.typestr = description["typestr"].cast<std::string>();
        for (const auto extent : description["shape"].cast<py::tuple>())
        {
            out.shape.push_back(extent.cast<size_t>());
        }

        if (!out.typestr.empty() && out.typestr[0] == '>')
        {
            throw py::value_error(std::format("{}: big-endian arrays ('{}') are not supported", what, out.typestr));
        }
        if (writable && out.readonly)
        {
            throw py::value_error(std::format("{}: the output array is read-only", what));
        }

        if (description.contains("strides") && !description["strides"].is_none())
        {
            const auto strides = description["strides"].cast<py::tuple>();
            const size_t item = std::stoul(out.typestr.substr(2));
            size_t expected = item;
            for (size_t dim = out.shape.size(); dim-- > 0;)
            {
                if (out.shape[dim] > 1 && strides[dim].cast<size_t>() != expected)
                {
                    throw py::value_error(std::format("{}: the array must be C-contiguous", what));
                }
                expected *= out.shape[dim];
            }
        }

        // The interface uses None if no synchronization is needed, 1 for the legacy default stream, 2 for the default
        // stream of the thread and the cudaStream_t itself otherwise.
        if (description.contains("stream") && !description["stream"].is_none())
        {
            const auto value = description["stream"].cast<std::uintptr_t>();
            if (value == 1)
            {
                out.stream = cudaStreamLegacy;
            }
            else if (value == 2)
            {
                out.stream = cudaStreamPerThread;
            }
            else if (value != 0)
            {
                out.stream = reinterpret_cast<cudaStream_t>(value);
            }
        }
        return out;
    }

    /// \brief Call `f` with a value of the C++ type described by `typestr`, such as "<f4".
    template<typename Func>
    auto dispatch_by_typestr(const std::string& typestr, Func&& f)
    {
        const std::string kind = typestr.size() > 1 ? typestr.substr(1) : typestr;
        if (kind == "f2")
        {
            return f(Imath::half{});
        }
        if (kind == "f4")
        {
            return f(float{});
        }
        if (kind == "f8")
        {
            return f(double{});
        }
        if (kind == "u1")
        {
            return f(uint8_t{});
        }
        if (kind == "i1")
        {
            return f(int8_t{});
        }
        if (kind == "u2")
        {
            return f(uint16_t{});
        }
        if (kind == "i2")
        {
            return f(int16_t{});
        }
        if (kind == "u4")
        {
            return f(uint32_t{});
        }
        if (kind == "i4")
        {
            return f(int32_t{});
        }
        throw py::type_error(std::format("Unsupported CUDA array dtype '{}'", typestr));
    }

    /// \brief The typestr of T without the byte order, such as "f4".
    template<typename T>
    std::string typestr_of()
    {
        if constexpr (std::is_same_v<T, Imath::half>)
        {
            return "f2";
        }
        else if constexpr (std::is_floating_point_v<T>)
        {
            return std::format("f{}", sizeof(T));
        }
        else if constexpr (std::is_signed_v<T>)
        {
            return std::format("i{}", sizeof(T));
        }
        else
        {
            return std::format("u{}", sizeof(T));
        }
    }

    /// \brief Whether `obj` is a numpy array and not a CUDA array.
    inline bool is_host_array(const py::handle& obj)
    {
        return !py::hasattr(obj, "__cuda_array_interface__") && py::isinstance<py::array>(obj);
    }

    /// \brief View a numpy array as `count` elements of T, which can be written to.
    ///
    /// \throws TypeError on a dtype mismatch, ValueError for a wrong size, big-endian, non-contiguous or read-only
    ///         array.
    template<typename T>
    std::span<T> host_array_span(const py::handle& obj, size_t count, std::string_view what)
    {
        auto array = py::reinterpret_borrow<py::array>(obj);
        const auto typestr = py::str(array.dtype().attr("str")).cast<std::string>();
        if (!typestr.empty() && typestr[0] == '>')
        {
            throw py::value_error(std::format("{}: big-endian arrays ('{}') are not supported", what, typestr));
        }
        if (typestr.substr(1) != typestr_of<T>())
        {
            throw py::type_error(
                std::format(
                    "{}: the output dtype '{}' does not match the stored '{}'",
                    what,
                    typestr,
                    typestr_of<T>()));
        }
        if (!(array.flags() & py::array::c_style))
        {
            throw py::value_error(std::format("{}: the array must be C-contiguous", what));
        }
        if (!array.writeable())
        {
            throw py::value_error(std::format("{}: the output array is read-only", what));
        }
        if (static_cast<size_t>(array.size()) != count)
        {
            throw py::value_error(std::format("{}: expected {} elements, got {}", what, count, array.size()));
        }
        return std::span<T>(static_cast<T*>(array.mutable_data()), count);
    }
} // namespace compressed_py
