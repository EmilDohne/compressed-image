#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Many device-to-device copies in one kernel launch (the `gather` plugin, cub's batched memcpy).
        ///
        /// Falls back to one cudaMemcpyAsync per copy when the plugin is missing, so it is always safe to call.
        class gather final : public detail::plugin_library
        {
        public:
            static gather& instance()
            {
                static gather inst;
                return inst;
            }

            /// \brief Copy `sizes[i]` bytes from `srcs[i]` to `dsts[i]` (all device memory) on `stream`.
            ///
            /// The pointer and size lists are host vectors; they are uploaded stream-ordered.
            void copy(
                std::span<std::byte* const> dsts,
                std::span<const std::byte* const> srcs,
                std::span<const size_t> sizes,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                if (dsts.empty())
                {
                    return;
                }
                auto& api = cuda_api::instance();
                if (!m_gather)
                {
                    for (size_t i = 0; i < dsts.size(); ++i)
                    {
                        api.memcpy_async(dsts[i], srcs[i], sizes[i], cudaMemcpyDeviceToDevice, stream);
                    }
                    return;
                }
                // One device allocation for the three lists: [srcs | dsts | sizes].
                const size_t n = dsts.size();
                void* lists = nullptr;
                api.malloc_async(lists, 3 * n * sizeof(size_t), stream);
                auto* base = static_cast<std::byte*>(lists);
                auto* d_srcs = reinterpret_cast<const uint8_t**>(base);
                auto* d_dsts = reinterpret_cast<uint8_t**>(base + n * sizeof(void*));
                auto* d_sizes = reinterpret_cast<size_t*>(base + 2 * n * sizeof(void*));
                api.memcpy_async(d_srcs, srcs.data(), n * sizeof(void*), cudaMemcpyHostToDevice, stream);
                api.memcpy_async(d_dsts, dsts.data(), n * sizeof(void*), cudaMemcpyHostToDevice, stream);
                api.memcpy_async(d_sizes, sizes.data(), n * sizeof(size_t), cudaMemcpyHostToDevice, stream);
                const cudaError_t err = m_gather(d_srcs, d_dsts, d_sizes, n, stream);
                api.free_async(lists, stream);
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(std::string("run_gather failed: ") + api.get_error_string(err));
                }
            }

            /// \brief Copy rectangles between device buffers in one launch: `items` holds 6 values per rectangle (dst,
            /// src, dst pitch, src pitch, row bytes, rows; addresses and pitches in bytes).
            ///
            /// The list is a host vector, uploaded stream-ordered.
            void copy_2d(std::span<const size_t> items, cudaStream_t stream = cudaStreamPerThread) const
            {
                if (items.empty())
                {
                    return;
                }
                auto& api = cuda_api::instance();
                const size_t n = items.size() / 6;
                if (!m_gather_2d)
                {
                    for (size_t i = 0; i < n; ++i)
                    {
                        const size_t* item = items.data() + i * 6;
                        api.memcpy_2d_async(
                            reinterpret_cast<void*>(item[0]),
                            item[2],
                            reinterpret_cast<const void*>(item[1]),
                            item[3],
                            item[4],
                            item[5],
                            cudaMemcpyDeviceToDevice,
                            stream);
                    }
                    return;
                }
                size_t max_bytes = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    max_bytes = std::max(max_bytes, items[i * 6 + 4] * items[i * 6 + 5]);
                }
                void* list = nullptr;
                api.malloc_async(list, items.size_bytes(), stream);
                api.memcpy_async(list, items.data(), items.size_bytes(), cudaMemcpyHostToDevice, stream);
                const cudaError_t err = m_gather_2d(static_cast<const size_t*>(list), n, max_bytes, stream);
                api.free_async(list, stream);
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(std::string("run_gather_2d failed: ") + api.get_error_string(err));
                }
            }

        private:
            using gather_function_t =
                cudaError_t (*)(const uint8_t* const*, uint8_t* const*, const size_t*, size_t, cudaStream_t);
            using gather_2d_function_t = cudaError_t (*)(const size_t*, size_t, size_t, cudaStream_t);

            gather()
                : plugin_library("gather")
            {
                if (available())
                {
                    m_gather = symbol<gather_function_t>("run_gather");
                    m_gather_2d = symbol<gather_2d_function_t>("run_gather_2d");
                }
            }

            gather_function_t m_gather = nullptr;
            gather_2d_function_t m_gather_2d = nullptr;
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
