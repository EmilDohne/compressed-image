/*
Many copies between device buffers in a single kernel launch.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>
#include <span>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The hook of the `gather` plugin.
        ///
        /// Without the plugin every copy is enqueued on its own, so the functions can always be called.
        class gather final : public cuda::detail::plugin_library
        {
        public:
            static gather& instance()
            {
                static gather hook;
                return hook;
            }

            /// \brief Copy `sizes[i]` bytes from `srcs[i]` to `dsts[i]`.
            ///
            /// \param dsts   The device pointers to write to.
            /// \param srcs   The device pointers to read from.
            /// \param sizes  The number of bytes of each copy.
            /// \param stream The stream to enqueue the copies on.
            void copy(
                std::span<std::byte* const> dsts,
                std::span<const std::byte* const> srcs,
                std::span<const size_t> sizes,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (dsts.empty())
                {
                    return;
                }

                if (!this->available())
                {
                    for (size_t i = 0; i < dsts.size(); ++i)
                    {
                        cuda_api::instance().memcpy_async(dsts[i], srcs[i], sizes[i], cudaMemcpyDeviceToDevice, stream);
                    }
                    return;
                }

                const auto device_srcs = cuda_device_buffer_async<const std::byte*>::from_host(srcs, stream);
                const auto device_dsts = cuda_device_buffer_async<std::byte*>::from_host(dsts, stream);
                const auto device_sizes = cuda_device_buffer_async<size_t>::from_host(sizes, stream);
                plugin_library::call(
                    m_gather,
                    device_srcs.get(),
                    device_dsts.get(),
                    device_sizes.get(),
                    dsts.size(),
                    stream);
            }

            /// \brief Copy rectangles between device buffers.
            ///
            /// \param rectangles The rectangles to copy. The list itself lives on the host.
            /// \param stream     The stream to enqueue the copies on.
            void copy_2d(
                std::span<const abi::copy_rectangle> rectangles,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (rectangles.empty())
                {
                    return;
                }

                if (!this->available())
                {
                    for (const auto& rectangle : rectangles)
                    {
                        cuda_api::instance().memcpy_2d_async(
                            rectangle.dst,
                            rectangle.dst_pitch,
                            rectangle.src,
                            rectangle.src_pitch,
                            rectangle.row_bytes,
                            rectangle.rows,
                            cudaMemcpyDeviceToDevice,
                            stream);
                    }
                    return;
                }

                size_t max_bytes = 0;
                for (const auto& rectangle : rectangles)
                {
                    max_bytes = std::max(max_bytes, rectangle.row_bytes * rectangle.rows);
                }
                const auto device_rectangles =
                    cuda_device_buffer_async<abi::copy_rectangle>::from_host(rectangles, stream);
                plugin_library::call(m_gather_2d, device_rectangles.get(), rectangles.size(), max_bytes, stream);
            }

        private:
            gather()
                : plugin_library("gather")
            {
            }

            proc::dynamic_function<
                cudaError_t(const std::byte* const*, std::byte* const*, const size_t*, size_t, cudaStream_t)>
                m_gather{this->library(), "run_gather"};
            proc::dynamic_function<cudaError_t(const abi::copy_rectangle*, size_t, size_t, cudaStream_t)> m_gather_2d{
                this->library(),
                "run_gather_2d"};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
