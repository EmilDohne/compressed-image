/*
Prediction of the channels of a colour group from each other.

A group consists of the same chunk of three channels, e.g. R, G and B. Each channel is either stored as it is or as the
difference to another one, its parent. The parents never form a cycle. The differences are computed in the domain of the
first filter of the pipeline and mapped back:

    forward, before the pipeline    child = from_ordered(to_ordered(child) - to_ordered(parent))
    backward, after the pipeline    child = from_ordered(to_ordered(child) + to_ordered(parent))

The first filter therefore sees exactly the difference and the rest of the pipeline does not have to know about the
prediction. The maps are bijections and the arithmetic wraps around, so every bit pattern is restored.
*/

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/prediction.cuh"


namespace cross
{
    using plugin::abi::channel_costs;
    using plugin::abi::channel_group;
    using plugin::abi::chunk_link;
    using plugin::abi::prediction_domain;

    /// The parents have to be estimated at least 1% smaller than storing all channels as they are.
    constexpr double s_required_ratio = 0.99;

    // ##########################################################################
    // Kernels
    // ##########################################################################

    /// \brief Add up the costs of every group.
    template<typename U, prediction_domain Domain>
    __global__ void estimate_kernel(
        const std::byte* __restrict__ base,
        const channel_group* __restrict__ groups,
        const size_t width,
        channel_costs* __restrict__ costs,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const plugin::sampled_rows samples(groups[g].length / sizeof(U), width);
        const size_t t = plugin::thread_index();
        // The three channels followed by their three differences, like in channel_costs.
        cuda::std::array<unsigned long long, 6> local{};
        if (t < samples.count)
        {
            const size_t i = samples.index(t);
            cuda::std::array<U, 3> value{};
            cuda::std::array<U, 3> left{};
            for (int c = 0; c < 3; ++c)
            {
                const U* channel = reinterpret_cast<const U*>(base + groups[g].channels[c]);
                value[c] = plugin::to_ordered<U, Domain>(channel[i]);
                left[c] = plugin::to_ordered<U, Domain>(channel[i - 1]);
                local[c] = plugin::folded_bits<U>(static_cast<U>(value[c] - left[c]));
            }

            const auto difference_bits = [&](const int x, const int y)
            {
                return plugin::folded_bits<U>(
                    static_cast<U>(static_cast<U>(value[x] - value[y]) - static_cast<U>(left[x] - left[y])));
            };
            local[3] = difference_bits(0, 1);
            local[4] = difference_bits(0, 2);
            local[5] = difference_bits(1, 2);
        }

        static_assert(sizeof(channel_costs) == sizeof(local));
        plugin::add_costs(local, costs[g].channels);
    }

    /// \brief Choose the parents of the groups that ask for it, one group per thread.
    __global__ void select_kernel(
        const channel_costs* __restrict__ costs,
        int8_t* __restrict__ parents,
        const size_t count)
    {
        const size_t g = plugin::thread_index();
        if (g >= count || (parents[g * 3] != plugin::abi::s_auto && parents[g * 3] != plugin::abi::s_auto_star))
        {
            return;
        }

        const bool star = parents[g * 3] == plugin::abi::s_auto_star;
        const channel_costs& cost = costs[g];
        const unsigned long long none = cost.channels[0] + cost.channels[1] + cost.channels[2];
        unsigned long long best = none;
        cuda::std::array<int, 3> best_parents{-1, -1, -1};
        for (int combination = 1; combination < plugin::s_parent_combinations; ++combination)
        {
            const auto p = plugin::decode_parents(combination);
            bool valid = true;
            for (int c = 0; c < 3; ++c)
            {
                // Following the parents has to end at a channel without one.
                int node = c;
                for (int step = 0; step < 3 && node >= 0; ++step)
                {
                    node = p[node];
                }
                valid = valid && node < 0;
                if (star && p[c] >= 0 && p[p[c]] >= 0)
                {
                    valid = false;
                }
            }
            if (!valid)
            {
                continue;
            }

            unsigned long long sum = 0;
            for (int c = 0; c < 3; ++c)
            {
                sum += p[c] < 0 ? cost.channels[c] : cost.differences[plugin::pair_index(c, p[c])];
            }
            if (sum < best)
            {
                best = sum;
                best_parents = p;
            }
        }

        if (static_cast<double>(best) >= s_required_ratio * static_cast<double>(none))
        {
            best_parents = {-1, -1, -1};
        }
        for (int c = 0; c < 3; ++c)
        {
            parents[g * 3 + static_cast<size_t>(c)] = static_cast<int8_t>(best_parents[c]);
        }
    }

    /// \brief Replace every channel that has a parent by the difference to it.
    template<typename U, prediction_domain Domain>
    __global__ void forward_kernel(
        std::byte* __restrict__ base,
        const channel_group* __restrict__ groups,
        const int8_t* __restrict__ parents,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const int8_t* p = parents + g * 3;
        if (p[0] < 0 && p[1] < 0 && p[2] < 0)
        {
            return;
        }
        const size_t i = plugin::thread_index();
        if (i >= groups[g].length / sizeof(U))
        {
            return;
        }

        // A parent can have a parent itself, so all channels are read before the first one is written.
        cuda::std::array<U*, 3> channels{};
        cuda::std::array<U, 3> values{};
        for (int c = 0; c < 3; ++c)
        {
            channels[c] = reinterpret_cast<U*>(base + groups[g].channels[c]);
            values[c] = plugin::to_ordered<U, Domain>(channels[c][i]);
        }
        for (int c = 0; c < 3; ++c)
        {
            if (p[c] >= 0)
            {
                channels[c][i] = plugin::from_ordered<U, Domain>(static_cast<U>(values[c] - values[p[c]]));
            }
        }
    }

    /// \brief Add the parent to every difference.
    template<typename U, prediction_domain Domain>
    __global__ void backward_kernel(const chunk_link* __restrict__ links, const size_t first)
    {
        const size_t l = first + blockIdx.y;
        const size_t i = plugin::thread_index();
        if (i >= links[l].length / sizeof(U))
        {
            return;
        }
        U* child = reinterpret_cast<U*>(links[l].child);
        const U* parent = reinterpret_cast<const U*>(links[l].parent);
        child[i] = plugin::from_ordered<U, Domain>(
            static_cast<U>(plugin::to_ordered<U, Domain>(child[i]) + plugin::to_ordered<U, Domain>(parent[i])));
    }

    // ##########################################################################
    // Launch
    // ##########################################################################

    /// \brief Call `fn.operator()<U, Domain>()` for an element size and domain.
    ///
    /// \throws plugin::error if the domain does not support the size.
    template<typename Fn>
    void dispatch(const prediction_domain domain, const size_t typesize, Fn&& fn)
    {
        switch (domain)
        {
        case prediction_domain::integer:
            plugin::dispatch<uint8_t, uint16_t, uint32_t>(
                typesize,
                [&]<typename U>() { fn.template operator()<U, prediction_domain::integer>(); });
            break;
        case prediction_domain::fmap:
            plugin::dispatch<uint16_t, uint32_t>(
                typesize,
                [&]<typename U>() { fn.template operator()<U, prediction_domain::fmap>(); });
            break;
        case prediction_domain::f2h:
            plugin::dispatch<uint32_t>(
                typesize,
                [&]<typename U>() { fn.template operator()<U, prediction_domain::f2h>(); });
            break;
        case prediction_domain::q255:
            plugin::dispatch<uint16_t, uint32_t>(
                typesize,
                [&]<typename U>() { fn.template operator()<U, prediction_domain::q255>(); });
            break;
        case prediction_domain::q65535:
            plugin::dispatch<uint16_t, uint32_t>(
                typesize,
                [&]<typename U>() { fn.template operator()<U, prediction_domain::q65535>(); });
            break;
        default:
            throw plugin::error(cudaErrorInvalidValue);
        }
    }

    template<typename U, prediction_domain Domain>
    void launch_estimate(const plugin::abi::group_batch<channel_group>& batch, channel_costs* costs)
    {
        plugin::for_each_slice(
            batch.count,
            plugin::blocks_for(plugin::sampled_rows::max_count(batch.max_length / sizeof(U), batch.width)),
            [&](const dim3& grid, const size_t first)
            {
                estimate_kernel<U, Domain>
                    <<<grid, plugin::s_threads, 0, batch.stream>>>(batch.base, batch.groups, batch.width, costs, first);
            });
    }

    template<typename U, prediction_domain Domain>
    void launch_forward(const plugin::abi::group_batch<channel_group>& batch, const int8_t* parents)
    {
        plugin::for_each_slice(
            batch.count,
            plugin::blocks_for(batch.max_length / sizeof(U)),
            [&](const dim3& grid, const size_t first)
            {
                forward_kernel<U, Domain>
                    <<<grid, plugin::s_threads, 0, batch.stream>>>(batch.base, batch.groups, parents, first);
            });
    }

    template<typename U, prediction_domain Domain>
    void launch_backward(const plugin::abi::link_batch& batch)
    {
        plugin::for_each_slice(
            batch.count,
            plugin::blocks_for(batch.max_length / sizeof(U)),
            [&](const dim3& grid, const size_t first)
            { backward_kernel<U, Domain><<<grid, plugin::s_threads, 0, batch.stream>>>(batch.links, first); });
    }
} // namespace cross


extern "C"
{
    /// Add the costs of every group to `costs`, which has to be zero before the call.
    PLUGIN_EXPORT cudaError_t run_cross_estimate(
        const plugin::abi::group_batch<plugin::abi::channel_group>& batch,
        plugin::abi::channel_costs* costs)
    {
        return plugin::guarded(
            [&]
            {
                cross::dispatch(
                    batch.domain,
                    batch.typesize,
                    [&]<typename U, plugin::abi::prediction_domain Domain>()
                    { cross::launch_estimate<U, Domain>(batch, costs); });
            });
    }

    /// Replace the three parents of every group starting with s_auto or s_auto_star by the cheapest ones. The parents
    /// of all other groups are kept.
    PLUGIN_EXPORT cudaError_t run_cross_select(
        const plugin::abi::channel_costs* costs,
        int8_t* parents,
        const size_t count,
        const cudaStream_t stream)
    {
        return plugin::guarded(
            [&]
            {
                if (count == 0)
                {
                    return;
                }
                cross::select_kernel<<<plugin::blocks_for(count), plugin::s_threads, 0, stream>>>(
                    costs,
                    parents,
                    count);
                plugin::check(cudaGetLastError());
            });
    }

    /// Replace the chunks that have a parent by the difference to it.
    PLUGIN_EXPORT cudaError_t
    run_cross_forward(const plugin::abi::group_batch<plugin::abi::channel_group>& batch, const int8_t* parents)
    {
        return plugin::guarded(
            [&]
            {
                cross::dispatch(
                    batch.domain,
                    batch.typesize,
                    [&]<typename U, plugin::abi::prediction_domain Domain>()
                    { cross::launch_forward<U, Domain>(batch, parents); });
            });
    }

    /// Restore chunks from their parents, which have to be restored already.
    PLUGIN_EXPORT cudaError_t run_cross_backward(const plugin::abi::link_batch& batch)
    {
        return plugin::guarded(
            [&]
            {
                cross::dispatch(
                    batch.domain,
                    batch.typesize,
                    [&]<typename U, plugin::abi::prediction_domain Domain>()
                    { cross::launch_backward<U, Domain>(batch); });
            });
    }
}
