/*
What the prediction of a chunk from another one (cross_kernels.cu, layers_kernels.cu) and the choice of a predictor
(med_kernels.cu) have in common.

This header file includes the following:

to_ordered, from_ordered
    The maps to and from the integers of a prediction_domain, in which two chunks are subtracted.

folded_bits, sampled_rows, add_costs
    The estimate of the size of a chunk: the bits needed for the differences of neighbouring elements, summed over every
    16th row.

decode_parents, pair_index
    The combinations of parents within a group of three channels.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/f2h.cuh"
#include "common/fmap.cuh"
#include "common/launch.cuh"
#include "common/quant.cuh"


namespace plugin
{
    // ##########################################################################
    // Domains
    // ##########################################################################

    /// \brief The integer of an element in `Domain`.
    template<typename U, abi::prediction_domain Domain>
    __device__ __forceinline__ U to_ordered(const U v)
    {
        if constexpr (Domain == abi::prediction_domain::q255)
        {
            return quant::exchange<255>{}(v);
        }
        else if constexpr (Domain == abi::prediction_domain::q65535)
        {
            return quant::exchange<65535>{}(v);
        }
        else if constexpr (Domain == abi::prediction_domain::f2h)
        {
            return f2h::exchange{}(v);
        }
        else if constexpr (Domain == abi::prediction_domain::fmap)
        {
            return fmap::to_ordered{}(v);
        }
        else
        {
            return v;
        }
    }

    /// \brief The inverse of `to_ordered`.
    template<typename U, abi::prediction_domain Domain>
    __device__ __forceinline__ U from_ordered(const U v)
    {
        if constexpr (Domain == abi::prediction_domain::fmap)
        {
            return fmap::from_ordered{}(v);
        }
        else
        {
            // The maps of the other domains are their own inverse.
            return to_ordered<U, Domain>(v);
        }
    }

    // ##########################################################################
    // Estimates
    // ##########################################################################

    /// Every how many rows one is sampled.
    inline constexpr size_t s_sample_rows = 16;
    /// The row width assumed for chunks without one.
    inline constexpr size_t s_fallback_width = 1024;

    /// \brief The bits needed to store the difference `r` after a zigzag fold.
    template<typename U>
    __device__ __forceinline__ unsigned int folded_bits(const U r)
    {
        // Extend the sign to 32 bits.
        constexpr int bits = sizeof(U) * 8;
        const uint32_t shifted = static_cast<uint32_t>(r) << (32 - bits);
        const int32_t value = static_cast<int32_t>(shifted) >> (32 - bits);
        const uint32_t folded = (static_cast<uint32_t>(value) << 1) ^ static_cast<uint32_t>(value >> 31);
        return 32 - __clz(folded);
    }

    /// \brief The sampled elements of a chunk, which all have a left neighbour.
    struct sampled_rows
    {
        /// The row width in elements.
        size_t width;
        /// The number of samples.
        size_t count;

        /// \param elements  The number of elements of the chunk.
        /// \param row_width The row width in elements, 0 if it is unknown.
        __device__ __forceinline__ sampled_rows(const size_t elements, const size_t row_width)
        {
            const size_t w = row_width > 0 ? row_width : s_fallback_width;
            width = w <= elements ? w : elements;
            count = width > 1 ? (elements / width + s_sample_rows - 1) / s_sample_rows * (width - 1) : 0;
        }

        /// \brief The index of the sample `t` in the chunk.
        __device__ __forceinline__ size_t index(const size_t t) const
        {
            return (t / (width - 1)) * s_sample_rows * width + 1 + t % (width - 1);
        }

        /// \brief An upper bound of the number of samples, to size a grid with.
        [[nodiscard]] static size_t max_count(const size_t elements, const size_t row_width)
        {
            const size_t w = row_width > 0 ? row_width : s_fallback_width;
            return (elements / w / s_sample_rows + 1) * w;
        }
    };

    /// \brief Add the costs of the calling thread to the sums of its chunk. All threads of a warp have to call this.
    template<size_t N>
    __device__ __forceinline__ void add_costs(
        const cuda::std::array<unsigned long long, N>& costs,
        unsigned long long* sums)
    {
        for (size_t k = 0; k < N; ++k)
        {
            unsigned long long v = costs[k];
            for (int offset = 16; offset > 0; offset /= 2)
            {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if ((threadIdx.x & 31) == 0 && v != 0)
            {
                atomicAdd(&sums[k], v);
            }
        }
    }

    // ##########################################################################
    // Parents
    // ##########################################################################

    /// Each of the three channels has no parent or one of the other two channels.
    inline constexpr int s_parent_combinations = 27;

    /// \brief The parent of each channel for a combination, -1 for none. Combination 0 has no parents at all.
    __device__ __forceinline__ cuda::std::array<int, 3> decode_parents(const int combination)
    {
        cuda::std::array<int, 3> parents{};
        int rest = combination;
        for (int c = 0; c < 3; ++c)
        {
            const int choice = rest % 3;
            rest /= 3;
            parents[c] = choice == 0 ? -1 : (c + choice) % 3;
        }
        return parents;
    }

    /// \brief The position of the channels i and j in the order (0, 1), (0, 2), (1, 2).
    __device__ __forceinline__ int pair_index(const int i, const int j)
    {
        const int lo = i < j ? i : j;
        const int hi = i < j ? j : i;
        return lo + hi - 1;
    }
} // namespace plugin
