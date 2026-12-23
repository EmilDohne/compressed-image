/*
Prediction of the channels of a layer, e.g. a render pass, from the same channels of the beauty.

A group consists of the same chunk of the three channels of the layer and of the beauty. Each channel of the layer is
either stored as it is or as the difference to that of the beauty, computed like in cross_kernels.cu. The prediction
within the colour group runs on the result, and the backward pass is that of cross_kernels.cu.

The channels to predict are chosen by the cost of the group after the colour prediction. That is only possible between
channels that are either both predicted from the beauty or both stored as they are.
*/

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/launch.cuh"
#include "common/prediction.cuh"


namespace layers
{
    using plugin::abi::layer_costs;
    using plugin::abi::layer_group;
    using plugin::abi::prediction_domain;

    /// The prediction has to be estimated at least 2% smaller. This is more than for the prediction within a group as
    /// the layer can only be decoded together with the beauty.
    constexpr double s_margin = 0.02;
    /// What the colour prediction requires, see cross_kernels.cu.
    constexpr double s_colour_ratio = 0.99;

    // ##########################################################################
    // Kernels
    // ##########################################################################

    /// \brief Add up the costs of every group.
    template<typename U, prediction_domain Domain>
    __global__ void estimate_kernel(
        const std::byte* __restrict__ base,
        const layer_group* __restrict__ groups,
        const size_t width,
        layer_costs* __restrict__ costs,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const plugin::sampled_rows samples(groups[g].length / sizeof(U), width);
        const size_t t = plugin::thread_index();
        // The members of layer_costs in their order.
        cuda::std::array<unsigned long long, 12> local{};
        if (t < samples.count)
        {
            const size_t i = samples.index(t);
            cuda::std::array<U, 3> value{};
            cuda::std::array<U, 3> left{};
            // The same for the difference to the beauty.
            cuda::std::array<U, 3> difference{};
            cuda::std::array<U, 3> difference_left{};
            for (int c = 0; c < 3; ++c)
            {
                const U* channel = reinterpret_cast<const U*>(base + groups[g].channels[c]);
                const U* beauty = reinterpret_cast<const U*>(base + groups[g].beauty[c]);
                value[c] = plugin::to_ordered<U, Domain>(channel[i]);
                left[c] = plugin::to_ordered<U, Domain>(channel[i - 1]);
                difference[c] = static_cast<U>(value[c] - plugin::to_ordered<U, Domain>(beauty[i]));
                difference_left[c] = static_cast<U>(left[c] - plugin::to_ordered<U, Domain>(beauty[i - 1]));
                local[c] = plugin::folded_bits<U>(static_cast<U>(value[c] - left[c]));
                local[3 + c] = plugin::folded_bits<U>(static_cast<U>(difference[c] - difference_left[c]));
            }

            const cuda::std::array<cuda::std::array<int, 2>, 3> pairs{{{0, 1}, {0, 2}, {1, 2}}};
            for (int p = 0; p < 3; ++p)
            {
                const int x = pairs[p][0];
                const int y = pairs[p][1];
                local[6 + p] = plugin::folded_bits<U>(
                    static_cast<U>(static_cast<U>(value[x] - value[y]) - static_cast<U>(left[x] - left[y])));
                local[9 + p] = plugin::folded_bits<U>(static_cast<U>(
                    static_cast<U>(difference[x] - difference[y]) -
                    static_cast<U>(difference_left[x] - difference_left[y])));
            }
        }

        static_assert(sizeof(layer_costs) == sizeof(local));
        plugin::add_costs(local, costs[g].channels);
    }

    /// \brief The cost of a layer after the colour prediction.
    ///
    /// \param costs     The costs of the group.
    /// \param predicted Bit c is set if the channel c is predicted from the beauty.
    __device__ double colour_cost(const layer_costs& costs, const int predicted)
    {
        cuda::std::array<unsigned long long, 3> single{};
        for (int c = 0; c < 3; ++c)
        {
            single[c] = (predicted >> c & 1) ? costs.to_beauty[c] : costs.channels[c];
        }

        const unsigned long long none = single[0] + single[1] + single[2];
        unsigned long long best = none;
        for (int combination = 1; combination < plugin::s_parent_combinations; ++combination)
        {
            const auto p = plugin::decode_parents(combination);
            bool valid = true;
            unsigned long long sum = 0;
            for (int c = 0; c < 3; ++c)
            {
                if (p[c] < 0)
                {
                    sum += single[c];
                    continue;
                }
                const bool same = (predicted >> c & 1) == (predicted >> p[c] & 1);
                valid = valid && p[p[c]] < 0 && same;
                const int pair = plugin::pair_index(c, p[c]);
                sum += (predicted >> c & 1) ? costs.to_beauty_differences[pair] : costs.differences[pair];
            }
            if (valid && sum < best)
            {
                best = sum;
            }
        }

        if (static_cast<double>(best) < s_colour_ratio * static_cast<double>(none))
        {
            return static_cast<double>(best);
        }
        return static_cast<double>(none);
    }

    /// \brief Choose the channels to predict, one group per thread.
    __global__ void select_kernel(const layer_costs* __restrict__ costs, int8_t* __restrict__ flags, const size_t count)
    {
        const size_t g = plugin::thread_index();
        if (g >= count)
        {
            return;
        }

        const double unpredicted = colour_cost(costs[g], 0);
        double best = unpredicted;
        int best_predicted = 0;
        for (int predicted = 1; predicted < 8; ++predicted)
        {
            const double cost = colour_cost(costs[g], predicted);
            if (cost < best)
            {
                best = cost;
                best_predicted = predicted;
            }
        }
        if (best >= (1.0 - s_margin) * unpredicted)
        {
            best_predicted = 0;
        }
        for (int c = 0; c < 3; ++c)
        {
            flags[g * 3 + static_cast<size_t>(c)] = static_cast<int8_t>(best_predicted >> c & 1);
        }
    }

    /// \brief Replace every channel whose flag is set by the difference to the beauty.
    template<typename U, prediction_domain Domain>
    __global__ void forward_kernel(
        std::byte* __restrict__ base,
        const layer_group* __restrict__ groups,
        const int8_t* __restrict__ flags,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const int8_t* f = flags + g * 3;
        const size_t i = plugin::thread_index();
        if ((f[0] | f[1] | f[2]) == 0 || i >= groups[g].length / sizeof(U))
        {
            return;
        }
        for (int c = 0; c < 3; ++c)
        {
            if (f[c] != 0)
            {
                U* channel = reinterpret_cast<U*>(base + groups[g].channels[c]);
                const U* beauty = reinterpret_cast<const U*>(base + groups[g].beauty[c]);
                channel[i] = plugin::from_ordered<U, Domain>(static_cast<U>(
                    plugin::to_ordered<U, Domain>(channel[i]) - plugin::to_ordered<U, Domain>(beauty[i])));
            }
        }
    }

    // ##########################################################################
    // Launch
    // ##########################################################################

    /// \brief Call `fn.operator()<U, Domain>()` for an element size and domain.
    ///
    /// \throws plugin::error if the domain is not supported or does not support the size.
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
        default:
            throw plugin::error(cudaErrorInvalidValue);
        }
    }

    template<typename U, prediction_domain Domain>
    void launch_estimate(const plugin::abi::group_batch<layer_group>& batch, layer_costs* costs)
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
    void launch_forward(const plugin::abi::group_batch<layer_group>& batch, const int8_t* flags)
    {
        plugin::for_each_slice(
            batch.count,
            plugin::blocks_for(batch.max_length / sizeof(U)),
            [&](const dim3& grid, const size_t first)
            {
                forward_kernel<U, Domain>
                    <<<grid, plugin::s_threads, 0, batch.stream>>>(batch.base, batch.groups, flags, first);
            });
    }
} // namespace layers


extern "C"
{
    /// Add the costs of every group to `costs`, which has to be zero before the call.
    PLUGIN_EXPORT cudaError_t run_layers_estimate(
        const plugin::abi::group_batch<plugin::abi::layer_group>& batch,
        plugin::abi::layer_costs* costs)
    {
        return plugin::guarded(
            [&]
            {
                layers::dispatch(
                    batch.domain,
                    batch.typesize,
                    [&]<typename U, plugin::abi::prediction_domain Domain>()
                    { layers::launch_estimate<U, Domain>(batch, costs); });
            });
    }

    /// Write three flags per group, which are 1 for a channel to predict from the beauty and 0 for the others.
    PLUGIN_EXPORT cudaError_t run_layers_select(
        const plugin::abi::layer_costs* costs,
        int8_t* flags,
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
                layers::select_kernel<<<plugin::blocks_for(count), plugin::s_threads, 0, stream>>>(costs, flags, count);
                plugin::check(cudaGetLastError());
            });
    }

    /// Replace the chunks whose flag is set by the difference to the beauty.
    PLUGIN_EXPORT cudaError_t
    run_layers_forward(const plugin::abi::group_batch<plugin::abi::layer_group>& batch, const int8_t* flags)
    {
        return plugin::guarded(
            [&]
            {
                layers::dispatch(
                    batch.domain,
                    batch.typesize,
                    [&]<typename U, plugin::abi::prediction_domain Domain>()
                    { layers::launch_forward<U, Domain>(batch, flags); });
            });
    }
}
