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
#include "compressed/cuda/filters/zigzag.h"
#include "compressed/cuda/filters/signmag.h"
#include "compressed/cuda/filters/bitshuffle.h"
#include "compressed/cuda/filters/med.h"
#include "compressed/cuda/filters/hilbert.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief Run one filter plugin forward or backward; false (logged) if its plugin is not loaded.
            template <typename Plugin>
            [[nodiscard]] bool apply_plugin(const bool forward,
                                            const uint8_t* input,
                                            uint8_t* output,
                                            const size_t length,
                                            const size_t type_size,
                                            const size_t row_stride,
                                            const cudaStream_t stream)
            {
                auto& inst = Plugin::instance();
                if (!inst.available())
                {
                    get_logger()->warn(std::format(
                        "CUDA {} filter unavailable, likely because of a missing shared library. Skipping this filter{}.",
                        enums::to_string(Plugin::filter_type()),
                        forward ? "" : " in backward pipeline"
                    ));
                    return false;
                }
                if (forward)
                {
                    inst.forward(input, output, length, type_size, row_stride, stream);
                }
                else
                {
                    inst.backward(input, output, length, type_size, row_stride, stream);
                }
                return true;
            }

            [[nodiscard]] inline bool apply_filter(const gpu_filter& filter,
                                                   const bool forward,
                                                   const uint8_t* input,
                                                   uint8_t* output,
                                                   const size_t length,
                                                   const size_t type_size,
                                                   const size_t row_stride,
                                                   const cudaStream_t stream)
            {
                switch (filter.type)
                {
                case enums::filter::bytedelta:
                    return apply_plugin<filter::bytedelta>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::delta:
                    return apply_plugin<filter::delta>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::xordelta:
                    return apply_plugin<filter::xordelta>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::shuffle:
                    return apply_plugin<filter::shuffle>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::fmap:
                    return apply_plugin<filter::fmap>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::zigzag:
                    return apply_plugin<filter::zigzag>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::signmag:
                    return apply_plugin<filter::signmag>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::bitshuffle:
                    return apply_plugin<filter::bitshuffle>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::med:
                    return apply_plugin<filter::med>(forward, input, output, length, type_size, row_stride, stream);
                case enums::filter::hilbert:
                    return apply_plugin<filter::hilbert>(forward, input, output, length, type_size, row_stride, stream);
                }
                get_logger()->critical(std::format("Unknown filter type: {}", enums::to_string(filter.type)));
                return false;
            }
        }


        namespace detail
        {
            /// \brief Run `filters` in the given order and direction, ping-ponging between the two buffers.
            ///
            /// No temporary buffer and no copies: each successful filter writes into the buffer that is not holding
            /// the current data. `a` holds the input and is clobbered.
            ///
            /// \return whichever of `a` / `b` holds the final result (`a` if no filter ran).
            template <typename T, typename It>
            void* ping_pong(It begin,
                            It end,
                            const bool forward,
                            void* a,
                            void* b,
                            const size_t length,
                            const size_t row_stride,
                            const cudaStream_t stream)
            {
                void* src = a;
                void* dst = b;
                for (auto it = begin; it != end; ++it)
                {
                    // Filters that fail to load are skipped (logged inside `apply_filter`); the data stays where it is.
                    if (apply_filter(*it, forward, static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), length,
                                     sizeof(T), row_stride, stream))
                    {
                        std::swap(src, dst);
                    }
                }
                return src;
            }
        }


        /// \brief Apply the forward filter pipeline.
        ///
        /// \param filters The pipeline, in forward order.
        /// \param input  Device buffer holding the data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        /// \param length Bytes in either buffer.
        /// \param row_stride Scanline width in elements for the 2D filters, 0 if unknown.
        /// \param stream The stream the filter kernels are enqueued on.
        ///
        /// \return The buffer (`input` or `output`) that holds the filtered data.
        template <typename T>
        void* apply_forward_pipeline(const std::vector<gpu_filter>& filters,
                                     void* input,
                                     void* output,
                                     size_t length,
                                     size_t row_stride = 0,
                                     cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.begin(), filters.end(), true, input, output, length, row_stride, stream);
        }


        /// \brief Apply the backward filter pipeline (filters in reverse order).
        ///
        /// \param filters The pipeline, in forward order (it is run in reverse).
        /// \param input  Device buffer holding the filtered data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        /// \param length Bytes in either buffer.
        /// \param row_stride Scanline width in elements for the 2D filters, 0 if unknown.
        /// \param stream The stream the filter kernels are enqueued on.
        ///
        /// \return The buffer (`input` or `output`) that holds the unfiltered data.
        template <typename T>
        void* apply_backward_pipeline(const std::vector<gpu_filter>& filters,
                                      void* input,
                                      void* output,
                                      size_t length,
                                      size_t row_stride = 0,
                                      cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.rbegin(), filters.rend(), false, input, output, length, row_stride,
                                        stream);
        }
    }
}
