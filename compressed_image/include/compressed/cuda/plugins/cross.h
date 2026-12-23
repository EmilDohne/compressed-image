/*
Prediction of the channels of a colour group (e.g. R, G and B) from each other.

A chunk is replaced by the difference to the chunk of another channel before it goes through the filter pipeline. The
chunk it was predicted from is recorded in `compressed_chunk::parent`, so this is not a filter of the pipeline.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>
#include <vector>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief What the prediction plugins need to know about the elements of the chunks.
        struct prediction_layout
        {
            /// The row width of the chunks in elements.
            size_t width = 0;
            /// The size of an element in bytes.
            size_t typesize = 0;
            abi::prediction_domain domain = abi::prediction_domain::integer;
        };


        namespace detail
        {
            /// \brief The arguments of a prediction call for `groups`, whose table was uploaded to `device_groups`.
            template<typename Group>
            [[nodiscard]] abi::group_batch<Group> make_group_batch(
                std::byte* base,
                std::span<const Group> groups,
                const cuda_device_buffer_async<Group>& device_groups,
                const prediction_layout& layout,
                const cudaStream_t stream)
            {
                return {
                    .base = base,
                    .groups = device_groups.get(),
                    .count = groups.size(),
                    .max_length = std::ranges::max(groups, {}, &Group::length).length,
                    .width = layout.width,
                    .typesize = layout.typesize,
                    .domain = layout.domain,
                    .stream = stream,
                };
            }

            /// \brief Device memory for the estimated costs of `count` groups, set to zero.
            template<typename Costs>
            [[nodiscard]] cuda_device_buffer_async<Costs> make_costs(const size_t count, const cudaStream_t stream)
            {
                auto costs = make_device_buffer_async<Costs>(count, stream);
                cuda_api::instance().memset_async(costs.get_raw(), 0, costs.bytes(), stream);
                return costs;
            }
        } // namespace detail


        /// \brief The hook of the `cross` plugin.
        ///
        /// Without the plugin no groups are formed and chunks that were predicted cannot be decoded.
        class cross final : public cuda::detail::plugin_library
        {
        public:
            /// Entries of the parents of a group that let the device choose the prediction (see abi::s_auto).
            static constexpr int8_t s_auto = abi::s_auto;
            /// The default. Decoding a channel then takes at most one other channel instead of two, for files that are
            /// about 1% larger than with `s_auto`.
            static constexpr int8_t s_auto_star = abi::s_auto_star;

            static cross& instance()
            {
                static cross hook;
                return hook;
            }

            /// \brief Predict the chunks of every group in place.
            ///
            /// \param base    The device buffer holding the chunks of all groups.
            /// \param groups  The groups. The list itself lives on the host.
            /// \param parents Three entries per group in device memory: the index of the channel to predict from or -1.
            ///                Entries of `s_auto` or `s_auto_star` are replaced by the choice of the device.
            /// \param layout  The layout of the chunks.
            /// \param stream  The stream to enqueue the work on.
            void forward(
                std::byte* base,
                std::span<const abi::channel_group> groups,
                int8_t* parents,
                const prediction_layout& layout,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (groups.empty())
                {
                    return;
                }

                const auto device_groups = cuda_device_buffer_async<abi::channel_group>::from_host(groups, stream);
                const auto batch = cuda::detail::make_group_batch(base, groups, device_groups, layout, stream);
                auto costs = cuda::detail::make_costs<abi::channel_costs>(groups.size(), stream);

                plugin_library::call(m_estimate, batch, costs.get());
                plugin_library::call(m_select, costs.get(), parents, groups.size(), stream);
                plugin_library::call(m_forward, batch, parents);
            }

            /// \brief Estimate the size of the chunks of every group with and without prediction.
            ///
            /// Blocks until all work on `stream` has completed.
            ///
            /// \param base   The device buffer holding the chunks of all groups. It is only read.
            /// \param groups The groups. The list itself lives on the host.
            /// \param layout The layout of the chunks.
            /// \param stream The stream to enqueue the work on.
            ///
            /// \return The costs of each group.
            [[nodiscard]] std::vector<abi::channel_costs> estimate(
                std::byte* base,
                std::span<const abi::channel_group> groups,
                const prediction_layout& layout,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                std::vector<abi::channel_costs> costs(groups.size());
                if (groups.empty())
                {
                    return costs;
                }

                const auto device_groups = cuda_device_buffer_async<abi::channel_group>::from_host(groups, stream);
                auto device_costs = cuda::detail::make_costs<abi::channel_costs>(groups.size(), stream);
                plugin_library::call(
                    m_estimate,
                    cuda::detail::make_group_batch(base, groups, device_groups, layout, stream),
                    device_costs.get());

                device_costs.to_host(costs, stream);
                cuda_api::instance().stream_synchronize(stream);
                return costs;
            }

            /// \brief Reconstruct predicted chunks in place.
            ///
            /// \param links    The chunks and those they were predicted from. None may be the parent of another, which
            ///                 takes one call per level with the parents first.
            /// \param typesize The size of an element in bytes.
            /// \param domain   The domain the chunks were predicted in.
            /// \param stream   The stream to enqueue the work on.
            void backward(
                std::span<const abi::chunk_link> links,
                const size_t typesize,
                const abi::prediction_domain domain,
                const cudaStream_t stream = cudaStreamPerThread) const
            {
                if (links.empty())
                {
                    return;
                }

                const auto device_links = cuda_device_buffer_async<abi::chunk_link>::from_host(links, stream);
                plugin_library::call(
                    m_backward,
                    abi::link_batch{
                        .links = device_links.get(),
                        .count = links.size(),
                        .max_length = std::ranges::max(links, {}, &abi::chunk_link::length).length,
                        .typesize = typesize,
                        .domain = domain,
                        .stream = stream,
                    });
            }

        private:
            cross()
                : plugin_library("cross")
            {
            }

            using group_batch = abi::group_batch<abi::channel_group>;

            proc::dynamic_function<cudaError_t(const group_batch&, abi::channel_costs*)> m_estimate{
                this->library(),
                "run_cross_estimate"};
            proc::dynamic_function<cudaError_t(const abi::channel_costs*, int8_t*, size_t, cudaStream_t)> m_select{
                this->library(),
                "run_cross_select"};
            proc::dynamic_function<cudaError_t(const group_batch&, const int8_t*)> m_forward{
                this->library(),
                "run_cross_forward"};
            proc::dynamic_function<cudaError_t(const abi::link_batch&)> m_backward{
                this->library(),
                "run_cross_backward"};
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
