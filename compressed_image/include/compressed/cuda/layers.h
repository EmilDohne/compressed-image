#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

#include "compressed/macros.h"
#include "compressed/cuda/proc_util.h"
#include "compressed/cuda/cuda_hook.h"
#include "compressed/cuda/cross.h"


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Cross-layer prediction: a render pass's R, G, B from the beauty's (see plugins/cross/layers_kernels.cu,
        /// built into the cross plugin; `params::predict_layers`).
        ///
        /// Runs on the raw batch before cross-channel prediction; a chunk records it through
        /// `compressed_chunk::reference`. Decoding undoes it with the cross plugin's backward (the same addition) once
        /// cross-channel prediction is undone.
        struct layers
        {
            static layers& instance()
            {
                static layers inst;
                return inst;
            }

            [[nodiscard]] bool available() const noexcept
            {
                return estimate_fn_ && select_fn_ && forward_fn_ && cross::instance().available();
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
            void forward(std::byte* base, std::span<const size_t> groups, int8_t* flags, const size_t width,
                         const size_t typesize, const bool is_float, cudaStream_t stream = cudaStreamPerThread) const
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
                auto* d_sums = reinterpret_cast<unsigned long long*>(static_cast<std::byte*>(scratch) + groups.size_bytes());
                api.memcpy_async(d_groups, groups.data(), groups.size_bytes(), cudaMemcpyHostToDevice, stream);
                api.memset_async(d_sums, 0, sums_bytes, stream);
                auto* u8 = reinterpret_cast<uint8_t*>(base);
                check(estimate_fn_(u8, d_groups, count, max_length, width, typesize, is_float, d_sums, stream), "estimate");
                check(select_fn_(d_sums, flags, count, stream), "select");
                check(forward_fn_(u8, d_groups, flags, count, max_length, typesize, is_float, stream), "forward");
                api.free_async(scratch, stream);
            }

            layers(const layers&) = delete;
            layers& operator=(const layers&) = delete;

        private:
            using estimate_t = cudaError_t(*)(const uint8_t*, const size_t*, size_t, size_t, size_t, size_t, int,
                                              unsigned long long*, cudaStream_t);
            using select_t = cudaError_t(*)(const unsigned long long*, int8_t*, size_t, cudaStream_t);
            using forward_t = cudaError_t(*)(uint8_t*, const size_t*, const int8_t*, size_t, size_t, size_t, int,
                                             cudaStream_t);

            layers()
            {
                handle_ = proc::load_library(std::string(cross::s_plugin_name));
                if (handle_)
                {
                    const std::string name(cross::s_plugin_name);
                    estimate_fn_ = proc::get_symbol<estimate_t>(handle_, "run_layers_estimate", name);
                    select_fn_ = proc::get_symbol<select_t>(handle_, "run_layers_select", name);
                    forward_fn_ = proc::get_symbol<forward_t>(handle_, "run_layers_forward", name);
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

            proc::library_handle handle_ = nullptr;
            estimate_t estimate_fn_ = nullptr;
            select_t select_fn_ = nullptr;
            forward_t forward_fn_ = nullptr;
        };
    } // namespace cuda
} // NAMESPACE_COMPRESSED_IMAGE
