#pragma once

#include <algorithm>
#include <optional>
#include <cstdint>
#include <span>
#include <stdexcept>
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
        /// One rectangle a `reduce` launch writes: the pixels [x0, x0 + width) x [y0, y0 + height) of a level, each the
        /// result of two 2x2 steps (detail::reduce2x semantics, edges clamped to the source level's full extent)
        /// over the level twice as fine twice over. Must match the plugin's struct byte for byte.
        struct reduce_segment
        {
            /// The source pixel (src_x0, src_y0); the source pixels the rectangle needs lie in [src_x0, ...) x
            /// [src_y0, ...), `src_pitch` elements apart per row. nullptr: fill the rectangle with the value whose
            /// bits are the low bytes of `src_pitch` (a constant chunk's level pixels).
            const void* src = nullptr;
            uint64_t src_pitch = 0;
            uint32_t src_x0 = 0;
            uint32_t src_y0 = 0;
            /// The whole source level's size (the clamp at its right and bottom edges, never a chunk's padding).
            uint32_t src_width = 0;
            uint32_t src_height = 0;
            /// The destination level's pixel (0, 0), `dst_pitch` elements apart per row.
            void* dst = nullptr;
            uint64_t dst_pitch = 0;
            uint32_t x0 = 0;
            uint32_t y0 = 0;
            uint32_t width = 0;
            uint32_t height = 0;
        };
        static_assert(sizeof(reduce_segment) == 64);

        /// How the reduce plugin combines four pixels (typesize alone cannot tell half from uint16).
        enum class reduce_kind : int
        {
            box_uint = 0,
            box_float = 1,
            nearest = 2,
        };

        /// \brief The `reduce` plugin: 4x downsampling of many rectangles in one launch, bit-identical to two
        /// detail::reduce2x steps on the host (no FMA contraction, canonical NaNs, half via float with
        /// round-to-nearest-even).
        struct reduce
        {
#if defined(_WIN32)
            constexpr static std::string_view s_plugin_name = "compressed_reduce_plugin.dll";
#else
            constexpr static std::string_view s_plugin_name = "libcompressed_reduce_plugin.so";
#endif

            static reduce& instance()
            {
                static reduce inst;
                return inst;
            }

            [[nodiscard]] bool available() const noexcept
            {
                return reduce_fn_ != nullptr;
            }

            /// \brief The file the plugin was resolved from, or nullopt if it is not loaded.
            [[nodiscard]] std::optional<std::string> library_path() const
            {
                return proc::module_path(handle_);
            }

            /// \brief Reduce every segment (a host list, uploaded stream-ordered) on `stream`.
            void reduce4(
                std::span<const reduce_segment> segments,
                const reduce_kind kind,
                const size_t typesize,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                if (segments.empty())
                {
                    return;
                }
                if (!reduce_fn_)
                {
                    throw std::runtime_error(std::string(s_plugin_name) + " is not available");
                }
                auto& api = cuda_api::instance();
                uint32_t max_pixels = 0;
                for (const auto& segment : segments)
                {
                    max_pixels = std::max(max_pixels, segment.width * segment.height);
                }
                void* table = nullptr;
                api.malloc_async(table, segments.size_bytes(), stream);
                // A pageable upload returns once the list is staged, so `segments` may go away after this call.
                api.memcpy_async(table, segments.data(), segments.size_bytes(), cudaMemcpyHostToDevice, stream);
                const cudaError_t err = reduce_fn_(
                    static_cast<const reduce_segment*>(table), segments.size(), max_pixels, static_cast<int>(kind), typesize, stream);
                api.free_async(table, stream);
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(std::string("run_reduce4 failed: ") + api.get_error_string(err));
                }
            }

            reduce(const reduce&) = delete;
            reduce& operator=(const reduce&) = delete;

        private:
            using reduce_function_t = cudaError_t(*)(const reduce_segment*, size_t, uint32_t, int, size_t, cudaStream_t);

            reduce()
            {
                handle_ = proc::load_library(std::string(s_plugin_name));
                if (handle_)
                {
                    reduce_fn_ = proc::get_symbol<reduce_function_t>(handle_, "run_reduce4", std::string(s_plugin_name));
                }
            }

            proc::library_handle handle_ = nullptr;
            reduce_function_t reduce_fn_ = nullptr;
        };
    } // namespace cuda
} // NAMESPACE_COMPRESSED_IMAGE
