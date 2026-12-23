/*
Prediction of the channels of a layer (e.g. a render pass) from the same channels of the beauty.

This runs before the prediction inside of a colour group (see cross.h). The chunk of the beauty is recorded in
`compressed_chunk::reference`.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>

#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/cross.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The hook of the layer prediction, which is part of the `cross` plugin.
        ///
        /// Predicted chunks are reconstructed with cross::backward once the prediction inside of their colour group is
        /// undone, as both are the same addition.
        class layers final : public cuda::detail::plugin_library
        {
        public:
            static layers& instance()
            {
                static layers hook;
                return hook;
            }

            /// \brief Choose which channels of every group to predict from the beauty and predict them in place.
            ///
            /// \param base   The device buffer holding the chunks of all groups.
            /// \param groups The groups. The list itself lives on the host.
            /// \param flags  Three entries per group in device memory, set to 1 for every predicted channel and to 0
            ///               for all others.
            /// \param layout The layout of the chunks.
            /// \param stream The stream to enqueue the work on.
            void forward(
                std::byte* base,
                std::span<const abi::layer_group> groups,
                int8_t* flags,
                const prediction_layout& layout,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (groups.empty())
                {
                    return;
                }

                const auto device_groups = cuda_device_buffer_async<abi::layer_group>::from_host(groups, stream);
                const auto batch = cuda::detail::make_group_batch(base, groups, device_groups, layout, stream);
                auto costs = cuda::detail::make_costs<abi::layer_costs>(groups.size(), stream);

                plugin_library::call(m_estimate, batch, costs.get());
                plugin_library::call(m_select, costs.get(), flags, groups.size(), stream);
                plugin_library::call(m_forward, batch, flags);
            }

        private:
            layers()
                : plugin_library("cross")
            {
            }

            using group_batch = abi::group_batch<abi::layer_group>;

            proc::dynamic_function<cudaError_t(const group_batch&, abi::layer_costs*)> m_estimate{
                this->library(),
                "run_layers_estimate"};
            proc::dynamic_function<cudaError_t(const abi::layer_costs*, int8_t*, size_t, cudaStream_t)> m_select{
                this->library(),
                "run_layers_select"};
            proc::dynamic_function<cudaError_t(const group_batch&, const int8_t*)> m_forward{
                this->library(),
                "run_layers_forward"};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
