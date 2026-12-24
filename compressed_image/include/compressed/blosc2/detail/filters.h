/*
The filters we register with blosc2. Their kernels are in kernels/residual.h and kernels/residual_avx2.h.
*/

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "blosc2.h"

#include "compressed/blosc2/detail/format.h"
#include "compressed/blosc2/kernels/residual.h"
#include "compressed/blosc2/kernels/residual_avx2.h"
#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace blosc2
    {
        namespace detail
        {
            /// Store `length` bytes as bit planes with the fastest kernel the cpu supports.
            ///
            /// \tparam U       The unsigned integer of the size of an element.
            /// \tparam Fmap    Whether to map floating point values to integers of the same order first.
            /// \tparam Signmag Whether to store the sign of the residuals in the lowest bit instead of as zigzag.
            /// \tparam Delta   Whether to store the residuals instead of the values.
            template<typename U, bool Fmap, bool Signmag, bool Delta = true>
            void planes_forward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_forward_avx2<U, Fmap, Signmag, Delta>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_forward_scalar<U, Fmap, Signmag, Delta>(src, dest, length);
            }

            /// The inverse of `planes_forward`.
            template<typename U, bool Fmap, bool Signmag, bool Delta = true>
            void planes_backward(const uint8_t* src, uint8_t* dest, const size_t length)
            {
#if defined(COMPRESSED_RESIDUAL_AVX2)
                if constexpr (sizeof(U) <= 4)
                {
                    if (has_avx2())
                    {
                        planes_backward_avx2<U, Fmap, Signmag, Delta>(src, dest, length);
                        return;
                    }
                }
#endif
                planes_backward_scalar<U, Fmap, Signmag, Delta>(src, dest, length);
            }

            /// Run the residual filter for the flags in the meta byte.
            template<bool Forward, typename U>
            int residual_dispatch_flags(const uint8_t* src, uint8_t* dest, const size_t length, const uint8_t meta)
            {
                const bool fmap = (meta & s_residual_fmap) != 0;
                const bool signmag = (meta & s_residual_signmag) != 0;
                const bool planes = (meta & s_residual_planes) != 0;
                if (planes && (meta & s_residual_raw) != 0)
                {
                    if constexpr (Forward)
                    {
                        planes_forward<U, false, false, false>(src, dest, length);
                    }
                    else
                    {
                        planes_backward<U, false, false, false>(src, dest, length);
                    }
                    return BLOSC2_ERROR_SUCCESS;
                }
                auto run = [&]<bool F, bool S>()
                {
                    if constexpr (Forward)
                    {
                        if (planes)
                        {
                            planes_forward<U, F, S>(src, dest, length);
                        }
                        else
                        {
                            residual_forward<U, F, S>(src, dest, length);
                        }
                    }
                    else
                    {
                        if (planes)
                        {
                            planes_backward<U, F, S>(src, dest, length);
                        }
                        else
                        {
                            residual_backward<U, F, S>(src, dest, length);
                        }
                    }
                };
                if (fmap && signmag)
                {
                    run.template operator()<true, true>();
                }
                else if (fmap)
                {
                    run.template operator()<true, false>();
                }
                else if (signmag)
                {
                    run.template operator()<false, true>();
                }
                else
                {
                    run.template operator()<false, false>();
                }
                return BLOSC2_ERROR_SUCCESS;
            }

            /// Run the residual filter over a buffer. The meta byte holds the size of an element as blosc2 does not
            /// pass it when decompressing.
            ///
            /// \return A blosc2 error code.
            template<bool Forward>
            int residual_run(const uint8_t* src, uint8_t* dest, const int32_t length, const uint8_t meta)
            {
                if (length < 0)
                {
                    return BLOSC2_ERROR_INVALID_PARAM;
                }
                if (length == 0)
                {
                    // Empty buffers may be a nullptr, which must not be passed to memcpy.
                    return BLOSC2_ERROR_SUCCESS;
                }
                const auto bytes = static_cast<size_t>(length);
                switch (meta & 0x0f)
                {
                case 1:
                    return residual_dispatch_flags<Forward, uint8_t>(src, dest, bytes, meta);
                case 2:
                    return residual_dispatch_flags<Forward, uint16_t>(src, dest, bytes, meta);
                case 4:
                    return residual_dispatch_flags<Forward, uint32_t>(src, dest, bytes, meta);
                case 8:
                    return residual_dispatch_flags<Forward, uint64_t>(src, dest, bytes, meta);
                default:
                    return BLOSC2_ERROR_INVALID_PARAM;
                }
            }

            inline int residual_forward_cb(
                const uint8_t* src,
                uint8_t* dest,
                int32_t length,
                uint8_t meta,
                blosc2_cparams* /* cparams */,
                uint8_t /* id */)
            {
                return residual_run<true>(src, dest, length, meta);
            }

            inline int residual_backward_cb(
                const uint8_t* src,
                uint8_t* dest,
                int32_t length,
                uint8_t meta,
                blosc2_dparams* /* dparams */,
                uint8_t /* id */)
            {
                return residual_run<false>(src, dest, length, meta);
            }

            /// The filter for `s_colour_filter_id`, which only copies the data.
            inline int colour_marker_cb(
                const uint8_t* src,
                uint8_t* dest,
                int32_t length,
                uint8_t /* meta */,
                blosc2_cparams* /* cparams */,
                uint8_t /* id */)
            {
                std::memcpy(dest, src, static_cast<size_t>(length));
                return 0;
            }

            inline int colour_backward_cb(
                const uint8_t* src,
                uint8_t* dest,
                int32_t length,
                uint8_t /* meta */,
                blosc2_dparams* /* dparams */,
                uint8_t /* id */)
            {
                std::memcpy(dest, src, static_cast<size_t>(length));
                return 0;
            }

            /// Register our filters with blosc2. This has to be called before they are used and may be called
            /// repeatedly.
            inline void register_user_filters()
            {
                static char name[] = "compressed_residual";
                blosc2_filter filter{};
                filter.id = s_residual_filter_id;
                filter.name = name;
                filter.version = 1;
                filter.forward = &residual_forward_cb;
                filter.backward = &residual_backward_cb;
                blosc2_register_filter(&filter);

                static char planes_name[] = "compressed_planes";
                filter.id = s_planes_filter_id;
                filter.name = planes_name;
                blosc2_register_filter(&filter);

                static char colour_name[] = "compressed_colour";
                filter.id = s_colour_filter_id;
                filter.name = colour_name;
                filter.forward = &colour_marker_cb;
                filter.backward = &colour_backward_cb;
                blosc2_register_filter(&filter);
            }
        } // namespace detail

        /// The meta byte of the residual filter for elements of type T.
        ///
        /// The residuals are stored as signmag, as this keeps their trailing zero bits. 8-bit integers and half use
        /// zigzag as they usually have none.
        template<typename T>
        constexpr uint8_t residual_meta()
        {
            constexpr bool is_float = !std::is_integral_v<T>;
            constexpr bool zigzag = sizeof(T) == 1 || (is_float && sizeof(T) == 2);
            return static_cast<uint8_t>(
                sizeof(T) | s_residual_planes | (is_float ? s_residual_fmap : 0) | (zigzag ? 0 : s_residual_signmag));
        }
    } // namespace blosc2
} // namespace NAMESPACE_COMPRESSED_IMAGE
