#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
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
        class reduce final : public detail::plugin_library
        {
        public:
            static reduce& instance()
            {
                static reduce inst;
                return inst;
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
                if (!m_reduce)
                {
                    throw std::runtime_error(file_name() + " is not available");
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
                const cudaError_t err = m_reduce(
                    static_cast<const reduce_segment*>(table),
                    segments.size(),
                    max_pixels,
                    static_cast<int>(kind),
                    typesize,
                    stream);
                api.free_async(table, stream);
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(std::string("run_reduce4 failed: ") + api.get_error_string(err));
                }
            }

        private:
            using reduce_function_t =
                cudaError_t (*)(const reduce_segment*, size_t, uint32_t, int, size_t, cudaStream_t);

            reduce()
                : plugin_library("reduce")
            {
                if (available())
                {
                    m_reduce = symbol<reduce_function_t>("run_reduce4");
                }
            }

            reduce_function_t m_reduce = nullptr;
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
