/*
Downsampling of rectangles in device memory by a factor of 4.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>

#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The hook of the `reduce` plugin.
        ///
        /// The result is identical to two steps of detail::reduce2x on the host, bit by bit.
        class reduce final : public cuda::detail::plugin_library
        {
        public:
            static reduce& instance()
            {
                static reduce hook;
                return hook;
            }

            /// \brief Compute rectangles of a level from the level that is four times as large.
            ///
            /// \param segments The rectangles. The list itself lives on the host and may be freed after the call.
            /// \param kind     How the pixels are combined.
            /// \param typesize The size of an element in bytes.
            /// \param stream   The stream to enqueue the work on.
            ///
            /// \throws std::runtime_error if the plugin is not available.
            void reduce4(
                std::span<const abi::reduce_segment> segments,
                const abi::reduce_kind kind,
                const size_t typesize,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (segments.empty())
                {
                    return;
                }

                uint32_t max_pixels = 0;
                for (const auto& segment : segments)
                {
                    max_pixels = std::max(max_pixels, segment.width * segment.height);
                }
                const auto device_segments = cuda_device_buffer_async<abi::reduce_segment>::from_host(segments, stream);
                plugin_library::call(
                    m_reduce4,
                    device_segments.get(),
                    segments.size(),
                    max_pixels,
                    kind,
                    typesize,
                    stream);
            }

        private:
            reduce()
                : plugin_library("reduce")
            {
            }

            proc::dynamic_function<
                cudaError_t(const abi::reduce_segment*, size_t, uint32_t, abi::reduce_kind, size_t, cudaStream_t)>
                m_reduce4{this->library(), "run_reduce4"};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
