#pragma once

#include <concepts>
#include <format>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <variant>

#include "Imath/half.h"
#include "npy_half.h"

namespace py = pybind11;

namespace compressed_py
{

    /// \brief Call `f` with a value of the C++ type of `dtype`.
    ///
    /// Usage:
    /// dispatch_by_dtype(dtype, [&](auto tag) -> dynamic_channel
    /// {
    ///     using T = decltype(tag);
    /// });
    ///
    /// \throws std::invalid_argument if the dtype is not supported.
    template<typename Func>
    auto dispatch_by_dtype(const py::dtype& dtype, Func&& f)
    {
        if (dtype.is(py::dtype::of<Imath::half>()))
        {
            return std::invoke(std::forward<Func>(f), Imath::half{});
        }
        else if (dtype.is(py::dtype::of<float>()))
        {
            return std::invoke(std::forward<Func>(f), float{});
        }
        else if (dtype.is(py::dtype::of<double>()))
        {
            return std::invoke(std::forward<Func>(f), double{});
        }
        else if (dtype.is(py::dtype::of<uint8_t>()))
        {
            return std::invoke(std::forward<Func>(f), uint8_t{});
        }
        else if (dtype.is(py::dtype::of<int8_t>()))
        {
            return std::invoke(std::forward<Func>(f), int8_t{});
        }
        else if (dtype.is(py::dtype::of<uint16_t>()))
        {
            return std::invoke(std::forward<Func>(f), uint16_t{});
        }
        else if (dtype.is(py::dtype::of<int16_t>()))
        {
            return std::invoke(std::forward<Func>(f), int16_t{});
        }
        else if (dtype.is(py::dtype::of<uint32_t>()))
        {
            return std::invoke(std::forward<Func>(f), uint32_t{});
        }
        else if (dtype.is(py::dtype::of<int32_t>()))
        {
            return std::invoke(std::forward<Func>(f), int32_t{});
        }
        else
        {
            throw std::invalid_argument(
                std::format(
                    "Unsupported dtype: kind='{}', itemsize={}.\n"
                    "Supported types are: np.float16, np.float32, np.float64, np.uint8, np.int8, "
                    "np.uint16, np.int16, np.uint32, np.int32.",
                    dtype.kind(),
                    dtype.itemsize()));
        }
    }


    /// \brief The types that `dispatch_by_dtype` supports.
    template<typename T>
    concept np_bitdepth = std::is_same_v<T, Imath::half> || std::is_same_v<T, float> || std::is_same_v<T, double> ||
                          std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, uint16_t> ||
                          std::is_same_v<T, int16_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>;

    /// \brief One of the classes instantiated for every type that python can use.
    template<template<typename> class Class>
    using variant_t = std::variant<
        std::shared_ptr<Class<Imath::half>>, // python equivalent: np.float16
        std::shared_ptr<Class<float>>,       // python equivalent: np.float32
        std::shared_ptr<Class<double>>,      // python equivalent: np.float64
        std::shared_ptr<Class<uint8_t>>,     // python equivalent: np.uint8
        std::shared_ptr<Class<int8_t>>,      // python equivalent: np.int8
        std::shared_ptr<Class<uint16_t>>,    // python equivalent: np.uint16
        std::shared_ptr<Class<int16_t>>,     // python equivalent: np.int16
        std::shared_ptr<Class<uint32_t>>,    // python equivalent: np.uint32
        std::shared_ptr<Class<int32_t>>      // python equivalent: np.int32
        >;


    /// \brief The base class for binding a templated class to a single python type.
    ///
    /// The type of the elements is available through the `dtype` property.
    template<template<typename> class Class>
    class base_variant_class
    {
    protected:
        variant_t<Class> m_class_variant;

    public:
        /// \brief Hold an empty `Class<uint8_t>`, so the pointer is always valid.
        base_variant_class()
        {
            this->m_class_variant = std::make_shared<Class<uint8_t>>();
        }

        explicit base_variant_class(variant_t<Class> variant)
            : m_class_variant(std::move(variant))
        {
        }

        /// \brief The numpy dtype of the elements.
        py::dtype dtype() const
        {
            return std::visit(
                [](const auto& ptr)
                {
                    using T = typename std::decay_t<decltype(*ptr)>::value_type;
                    return py::dtype::of<T>();
                },
                this->m_class_variant);
        }

        /// \brief The typed instance.
        const variant_t<Class>& variant() const noexcept
        {
            return this->m_class_variant;
        }
    };

} // namespace compressed_py
