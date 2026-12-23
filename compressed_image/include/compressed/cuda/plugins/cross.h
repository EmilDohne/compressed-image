#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Cross-channel prediction inside a colour group (the `cross` plugin, see plugins/cross).
        ///
        /// Not a pipeline filter: it runs on the raw batch before the per-chunk pipeline (compress) and after it
        /// (decompress), and a chunk records it through `compressed_chunk::parent`. When the plugin is missing, groups
        /// are simply not formed; decoding a chunk that has a parent then throws.
        class cross final : public detail::plugin_library
        {
        public:
            /// A group's parents value that lets `select` choose among all 16 modes (chains of depth 2 included).
            constexpr static int8_t s_auto = 127;
            /// Like `s_auto`, restricted to the 10 star modes, where every child predicts from a raw channel: the
            /// default (`chunk_group::parents` unset). Measured against `s_auto` on zstd_gpu: 0.7% (1024 mosaics) and
            /// 1.0% (full frames) larger files, but a single channel decodes in 1 + at most 1 channel instead of 2.
            constexpr static int8_t s_auto_star = 126;
            /// The `is_float` key of float32 groups whose chunks take the f2h pipeline: child = f2h(f2h(c) - f2h(p)).
            constexpr static int s_key_f2h = 2;
            /// The `is_float` keys of float groups whose chunks take the q255 / q65535 pipeline: child = q(q(c) -
            /// q(p)).
            constexpr static int s_key_q255 = 3;
            constexpr static int s_key_q65535 = 4;

            static cross& instance()
            {
                static cross inst;
                return inst;
            }

            /// \brief Choose the mode of every group whose parents are `s_auto` and apply all of them in place.
            ///
            /// \param base    The batch buffer (device).
            /// \param groups  4 size_t per group: the byte offsets of its 3 chunks in `base` and their length in bytes.
            /// \param parents 3 per group, -1 raw or the sibling 0..2; `s_auto` / `s_auto_star` entries are chosen
            /// here. Device memory,
            ///                read back by the caller after its next synchronization.
            /// \param is_float The prediction key here and in `estimate` / `backward`: 0 integers, 1 fmap (floats),
            ///                 `s_key_f2h` (float32 groups taking the f2h pipeline).
            /// \param width    The row width of the chunks in elements (for the estimate's 2D residuals).
            /// \param typesize The element size in bytes.
            /// \param stream   The stream to run on.
            void forward(
                std::byte* base,
                std::span<const size_t> groups,
                int8_t* parents,
                const size_t width,
                const size_t typesize,
                const int is_float,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                const size_t count = groups.size() / 4;
                if (count == 0)
                {
                    return;
                }
                auto& api = cuda_api::instance();
                size_t max_length = 0;
                for (size_t g = 0; g < count; ++g)
                {
                    max_length = std::max(max_length, groups[g * 4 + 3]);
                }
                void* scratch = nullptr;
                api.malloc_async(scratch, groups.size_bytes() + count * 6 * sizeof(unsigned long long), stream);
                auto* d_groups = static_cast<size_t*>(scratch);
                auto* d_sums =
                    reinterpret_cast<unsigned long long*>(static_cast<std::byte*>(scratch) + groups.size_bytes());
                api.memcpy_async(d_groups, groups.data(), groups.size_bytes(), cudaMemcpyHostToDevice, stream);
                api.memset_async(d_sums, 0, count * 6 * sizeof(unsigned long long), stream);
                const auto* u8 = reinterpret_cast<uint8_t*>(base);
                check(
                    m_estimate(u8, d_groups, count, max_length, width, typesize, is_float, d_sums, stream),
                    "estimate");
                check(m_select(d_sums, parents, count, stream), "select");
                check(
                    m_forward(
                        reinterpret_cast<uint8_t*>(base),
                        d_groups,
                        parents,
                        count,
                        max_length,
                        typesize,
                        is_float,
                        stream),
                    "forward");
                api.free_async(scratch, stream);
            }

            /// \brief The 6 cost estimates of every group (see plugins/cross), read back: the 3 members raw, then the
            /// differences 0-1, 0-2, 1-2. Synchronizes `stream`.
            std::vector<unsigned long long> estimate(
                const std::byte* base,
                std::span<const size_t> groups,
                const size_t width,
                const size_t typesize,
                const int is_float,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                const size_t count = groups.size() / 4;
                std::vector<unsigned long long> sums(count * 6);
                if (count == 0)
                {
                    return sums;
                }
                auto& api = cuda_api::instance();
                size_t max_length = 0;
                for (size_t g = 0; g < count; ++g)
                {
                    max_length = std::max(max_length, groups[g * 4 + 3]);
                }
                void* scratch = nullptr;
                api.malloc_async(scratch, groups.size_bytes() + sums.size() * sizeof(unsigned long long), stream);
                auto* d_groups = static_cast<size_t*>(scratch);
                auto* d_sums =
                    reinterpret_cast<unsigned long long*>(static_cast<std::byte*>(scratch) + groups.size_bytes());
                api.memcpy_async(d_groups, groups.data(), groups.size_bytes(), cudaMemcpyHostToDevice, stream);
                api.memset_async(d_sums, 0, sums.size() * sizeof(unsigned long long), stream);
                check(
                    m_estimate(
                        reinterpret_cast<const uint8_t*>(base),
                        d_groups,
                        count,
                        max_length,
                        width,
                        typesize,
                        is_float,
                        d_sums,
                        stream),
                    "estimate");
                api.memcpy_async(
                    sums.data(),
                    d_sums,
                    sums.size() * sizeof(unsigned long long),
                    cudaMemcpyDeviceToHost,
                    stream);
                api.free_async(scratch, stream);
                api.stream_synchronize(stream);
                return sums;
            }

            /// \brief Reconstruct children in place: `links` holds {child, parent, bytes} per child (device pointers).
            /// The links of one call must not depend on each other (call once per depth, parents first).
            void backward(
                std::span<const std::array<size_t, 3>> links,
                const size_t typesize,
                const int is_float,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                if (links.empty())
                {
                    return;
                }
                if (!available())
                {
                    throw std::runtime_error(
                        "compressed: decoding a cross-channel predicted chunk needs the cross plugin, which is "
                        "missing");
                }
                auto& api = cuda_api::instance();
                size_t max_length = 0;
                for (const auto& link : links)
                {
                    max_length = std::max(max_length, link[2]);
                }
                void* d_links = nullptr;
                api.malloc_async(d_links, links.size_bytes(), stream);
                api.memcpy_async(d_links, links.data(), links.size_bytes(), cudaMemcpyHostToDevice, stream);
                check(
                    m_backward(
                        static_cast<const size_t*>(d_links),
                        links.size(),
                        max_length,
                        typesize,
                        is_float,
                        stream),
                    "backward");
                api.free_async(d_links, stream);
            }

        private:
            using estimate_t = cudaError_t (*)(
                const uint8_t*,
                const size_t*,
                size_t,
                size_t,
                size_t,
                size_t,
                int,
                unsigned long long*,
                cudaStream_t);
            using select_t = cudaError_t (*)(const unsigned long long*, int8_t*, size_t, cudaStream_t);
            using forward_t =
                cudaError_t (*)(uint8_t*, const size_t*, const int8_t*, size_t, size_t, size_t, int, cudaStream_t);
            using backward_t = cudaError_t (*)(const size_t*, size_t, size_t, size_t, int, cudaStream_t);

            cross()
                : plugin_library("cross")
            {
                if (available())
                {
                    m_estimate = symbol<estimate_t>("run_cross_estimate");
                    m_select = symbol<select_t>("run_cross_select");
                    m_forward = symbol<forward_t>("run_cross_forward");
                    m_backward = symbol<backward_t>("run_cross_backward");
                }
            }

            static void check(const cudaError_t err, const char* what)
            {
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(
                        std::string("run_cross_") + what + " failed: " + cuda_api::instance().get_error_string(err));
                }
            }

            estimate_t m_estimate = nullptr;
            select_t m_select = nullptr;
            forward_t m_forward = nullptr;
            backward_t m_backward = nullptr;
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
