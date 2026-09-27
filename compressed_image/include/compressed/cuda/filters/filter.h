#pragma once

#include <vector>

#include "compressed/macros.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/filters/enums.h"
#include "compressed/cuda/filters/struct.h"
#include "compressed/cuda/filters/bytedelta.h"
#include "compressed/cuda/filters/delta.h"
#include "compressed/cuda/filters/xordelta.h"
#include "compressed/cuda/filters/shuffle.h"
#include "compressed/cuda/filters/fmap.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            [[nodiscard]] inline bool apply_fwd_filter(const gpu_filter& filter,
                                                       const uint8_t* input,
                                                       uint8_t* output,
                                                       const size_t length,
                                                       const size_t type_size,
                                                       const size_t row_stride)
            {
                if (filter.type == cuda::enums::filter::bytedelta)
                {
                    if (auto& inst = filter::bytedelta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA bytedelta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter."
                        );
                        return false;
                    }
                    filter::bytedelta::instance().forward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::shuffle)
                {
                    if (auto& inst = filter::shuffle::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA shuffle filter unavailable, likely because of a missing shared library."
                            " Skipping this filter."
                        );
                        return false;
                    }
                    filter::shuffle::instance().forward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::delta)
                {
                    if (auto& inst = filter::delta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA delta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter."
                        );
                        return false;
                    }
                    filter::delta::instance().forward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::xordelta)
                {
                    if (auto& inst = filter::xordelta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA xordelta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter."
                        );
                        return false;
                    }
                    filter::xordelta::instance().forward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::fmap)
                {
                    if (auto& inst = filter::fmap::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA fmap filter unavailable, likely because of a missing shared library."
                            " Skipping this filter."
                        );
                        return false;
                    }
                    filter::fmap::instance().forward(input, output, length, type_size, row_stride);
                }
                else
                {
                    get_logger()->critical(std::format("Unknown filter type: {}", enums::to_string(filter.type)));
                    return false;
                }

                return true;
            }

            [[nodiscard]] inline bool apply_bwd_filter(const gpu_filter& filter,
                                                       const uint8_t* input,
                                                       uint8_t* output,
                                                       const size_t length,
                                                       const size_t type_size,
                                                       const size_t row_stride)
            {
                if (filter.type == cuda::enums::filter::bytedelta)
                {
                    if (auto& inst = filter::bytedelta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA bytedelta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter in backward pipeline."
                        );
                        return false;
                    }
                    filter::bytedelta::instance().backward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::shuffle)
                {
                    if (auto& inst = filter::shuffle::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA shuffle filter unavailable, likely because of a missing shared library."
                            " Skipping this filter in backward pipeline."
                        );
                        return false;
                    }
                    filter::shuffle::instance().backward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::delta)
                {
                    if (auto& inst = filter::delta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA delta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter in backward pipeline."
                        );
                        return false;
                    }
                    filter::delta::instance().backward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::xordelta)
                {
                    if (auto& inst = filter::xordelta::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA xordelta filter unavailable, likely because of a missing shared library."
                            " Skipping this filter in backward pipeline."
                        );
                        return false;
                    }
                    filter::xordelta::instance().backward(input, output, length, type_size, row_stride);
                }
                else if (filter.type == cuda::enums::filter::fmap)
                {
                    if (auto& inst = filter::fmap::instance(); !inst.available())
                    {
                        get_logger()->warn(
                            "CUDA fmap filter unavailable, likely because of a missing shared library."
                            " Skipping this filter in backward pipeline."
                        );
                        return false;
                    }
                    filter::fmap::instance().backward(input, output, length, type_size, row_stride);
                }
                else
                {
                    get_logger()->critical(std::format("Unknown filter type: {}", enums::to_string(filter.type)));
                    return false;
                }

                return true;
            }
        }


        namespace detail
        {
            /// \brief Run `filters` in the given order, ping-ponging between the two buffers.
            ///
            /// No temporary buffer and no copies: each successful filter writes into the buffer that is not holding
            /// the current data. `a` holds the input and is clobbered.
            ///
            /// \return whichever of `a` / `b` holds the final result (`a` if no filter ran).
            template <typename T, typename It, typename Apply>
            void* ping_pong(It begin, It end, void* a, void* b, size_t length, size_t row_stride, Apply apply)
            {
                void* src = a;
                void* dst = b;
                for (auto it = begin; it != end; ++it)
                {
                    // Filters that fail to load are skipped (logged inside `apply`); the data stays where it is.
                    if (apply(*it, static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), length, sizeof(T),
                              row_stride))
                    {
                        std::swap(src, dst);
                    }
                }
                return src;
            }
        }


        /// \brief Apply the forward filter pipeline.
        ///
        /// \param input  Device buffer holding the data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        ///
        /// \return The buffer (`input` or `output`) that holds the filtered data.
        template <typename T>
        void* apply_forward_pipeline(const std::vector<gpu_filter>& filters,
                                     void* input,
                                     void* output,
                                     size_t length,
                                     size_t row_stride = 0)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.begin(), filters.end(), input, output, length, row_stride,
                                        detail::apply_fwd_filter);
        }


        /// \brief Apply the backward filter pipeline (filters in reverse order).
        ///
        /// \param input  Device buffer holding the filtered data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        ///
        /// \return The buffer (`input` or `output`) that holds the unfiltered data.
        template <typename T>
        void* apply_backward_pipeline(const std::vector<gpu_filter>& filters,
                                      void* input,
                                      void* output,
                                      size_t length,
                                      size_t row_stride = 0)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.rbegin(), filters.rend(), input, output, length, row_stride,
                                        detail::apply_bwd_filter);
        }
    }
}

