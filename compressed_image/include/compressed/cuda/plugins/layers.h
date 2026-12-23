#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/plugins/cross.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Cross-layer prediction: a render pass's R, G, B from the beauty's (see
        /// plugins/cross/layers_kernels.cu, built into the cross plugin; `params::predict_layers`).
        ///
        /// Runs on the raw batch before cross-channel prediction; a chunk records it through
        /// `compressed_chunk::reference`. Decoding undoes it with the cross plugin's backward (the same addition) once
        /// cross-channel prediction is undone.
        class layers final : public detail::plugin_library
        {
        public:
            static layers& instance()
            {
                static layers inst;
                return inst;
            }

            [[nodiscard]] bool available() const noexcept
            {
                return plugin_library::available() && cross::instance().available();
            }

            /// \brief Choose which members of every layer group to predict and apply that in place.
            ///
            /// \param base   The batch buffer (device).
            /// \param groups 7 size_t per group: the byte offsets in `base` of the layer's 3 chunks, then of the
            ///               beauty's 3 chunks, then their length in bytes.
            /// \param flags  3 per group (device), written: 1 = the member is stored minus the beauty's. Read back by
            ///               the caller after its next synchronization.
            /// \param width    The row width of the chunks in elements (for the estimate's 2D residuals).
            /// \param typesize The element size in bytes.
            /// \param is_float Whether the elements are floats (predicted in the fmap domain).
            /// \param stream   The stream to run on.
            void forward(
                std::byte* base,
                std::span<const size_t> groups,
                int8_t* flags,
                const size_t width,
                const size_t typesize,
                const bool is_float,
                cudaStream_t stream = cudaStreamPerThread) const
            {
                const size_t count = groups.size() / 7;
                if (count == 0)
                {
                    return;
                }
                auto& api = cuda_api::instance();
                size_t max_length = 0;
                for (size_t g = 0; g < count; ++g)
                {
                    max_length = std::max(max_length, groups[g * 7 + 6]);
                }
                const size_t sums_bytes = count * 12 * sizeof(unsigned long long);
                void* scratch = nullptr;
                api.malloc_async(scratch, groups.size_bytes() + sums_bytes, stream);
                auto* d_groups = static_cast<size_t*>(scratch);
                auto* d_sums =
                    reinterpret_cast<unsigned long long*>(static_cast<std::byte*>(scratch) + groups.size_bytes());
                api.memcpy_async(d_groups, groups.data(), groups.size_bytes(), cudaMemcpyHostToDevice, stream);
                api.memset_async(d_sums, 0, sums_bytes, stream);
                auto* u8 = reinterpret_cast<uint8_t*>(base);
                check(
                    m_estimate(u8, d_groups, count, max_length, width, typesize, is_float, d_sums, stream),
                    "estimate");
                check(m_select(d_sums, flags, count, stream), "select");
                check(m_forward(u8, d_groups, flags, count, max_length, typesize, is_float, stream), "forward");
                api.free_async(scratch, stream);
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

            // Built into the cross plugin.
            layers()
                : plugin_library("cross")
            {
                if (plugin_library::available())
                {
                    m_estimate = symbol<estimate_t>("run_layers_estimate");
                    m_select = symbol<select_t>("run_layers_select");
                    m_forward = symbol<forward_t>("run_layers_forward");
                }
            }

            static void check(const cudaError_t err, const char* what)
            {
                if (err != cudaSuccess)
                {
                    throw std::runtime_error(
                        std::string("run_layers_") + what + " failed: " + cuda_api::instance().get_error_string(err));
                }
            }

            estimate_t m_estimate = nullptr;
            select_t m_select = nullptr;
            forward_t m_forward = nullptr;
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
