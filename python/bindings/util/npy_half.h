#pragma once

#include <Imath/half.h>
#include <pybind11/cast.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace pybind11::detail
{

    /// The value of NPY_HALF in numpy's NPY_TYPES.
    constexpr int s_npy_float16 = 23;

    /// \brief Maps Imath::half to numpy's float16, which has the same layout.
    template<>
    struct npy_format_descriptor<Imath::half>
    {
        static pybind11::dtype dtype()
        {
            handle ptr = npy_api::get().PyArray_DescrFromType_(s_npy_float16);
            return reinterpret_borrow<pybind11::dtype>(ptr);
        }
        static std::string format()
        {
            // See https://docs.python.org/3/library/struct.html#format-characters
            return "e";
        }
        static constexpr auto name = _("float16");
    };


    template<>
    struct type_caster<Imath::half>
    {
    public:
        PYBIND11_TYPE_CASTER(Imath::half, _("float16"));

        /// \brief Convert from python to C++.
        bool load(handle src, bool)
        {
            try
            {
                value = Imath::half(pybind11::cast<float>(src));
                return true;
            }
            catch (...)
            {
                return false;
            }
        }

        /// \brief Convert from C++ to python.
        static handle cast(const Imath::half& src, return_value_policy, handle)
        {
            return pybind11::float_(static_cast<float>(src)).release();
        }
    };

} // namespace pybind11::detail
