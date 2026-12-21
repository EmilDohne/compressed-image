#pragma once

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

#include "compressed/macros.h"
#include "compressed/cuda/proc_util.h"
#include "compressed/cuda/cuda_hook.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Many device-to-device copies in one kernel launch (the `gather` plugin, cub's batched memcpy).
        ///
        /// Falls back to one cudaMemcpyAsync per copy when the plugin is missing, so it is always safe to call.
        struct gather
        {
#if defined(_WIN32)
            constexpr static std::string_view s_plugin_name = "compressed_gather_plugin.dll";
#else
            constexpr static std::string_view s_plugin_name = "libcompressed_gather_plugin.so";
#endif

            static gather& instance()
            {
                static gather inst;
                return inst;
            }

            /// \brief Whether the plugin is loaded (otherwise `copy` falls back to one cudaMemcpyAsync per copy).
            [[nodiscard]] bool available() const noexcept
            {
                return gather_fn_ && gather_2d_fn_;
            }

            /// \brief The file the plugin was resolved from, or nullopt if it is not loaded.
            [[nodiscard]] std::optional<std::string> library_path() const
            {
                return proc::module_path(handle_);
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
                if (!gather_fn_)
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
                const cudaError_t err = gather_fn_(d_srcs, d_dsts, d_sizes, n, stream);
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
                if (!gather_2d_fn_)
                {
                    for (size_t i = 0; i < n; ++i)
                    {
                        const size_t* item = items.data() + i * 6;
                        api.memcpy_2d_async(reinterpret_cast<void*>(item[0]), item[2], reinterpret_cast<const void*>(item[1]),
                                            item[3], item[4], item[5], cudaMemcpyDeviceToDevice, stream);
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
                const cudaError_t err = gather_2d_fn_(static_cast<const size_t*>(list), n, max_bytes, stream);
                api.free_async(list, stream);
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(std::string("run_gather_2d failed: ") + api.get_error_string(err));
                }
            }

            gather(const gather&) = delete;
            gather& operator=(const gather&) = delete;

        private:
            using gather_function_t = cudaError_t(*)(const uint8_t* const*, uint8_t* const*, const size_t*, size_t, cudaStream_t);
            using gather_2d_function_t = cudaError_t(*)(const size_t*, size_t, size_t, cudaStream_t);

            gather()
            {
                handle_ = proc::load_library(std::string(s_plugin_name));
                if (handle_)
                {
                    gather_fn_ = proc::get_symbol<gather_function_t>(handle_, "run_gather", std::string(s_plugin_name));
                    gather_2d_fn_ = proc::get_symbol<gather_2d_function_t>(handle_, "run_gather_2d", std::string(s_plugin_name));
                }
            }

            proc::library_handle handle_ = nullptr;
            gather_function_t gather_fn_ = nullptr;
            gather_2d_function_t gather_2d_fn_ = nullptr;
        };
    } // namespace cuda
} // NAMESPACE_COMPRESSED_IMAGE
