#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/f2h.cuh"
#include "common/quant.cuh"
#include "common/segments.cuh"

// ##########################################################################
// cross: cross-channel prediction within a colour group (compressed_cross_plugin)
//
// A group is chunk k of three channels of one layer (R, G, B or X, Y, Z). Each channel is stored either raw or as
// the wrap-around difference to a sibling ("parent"), in the fmap domain for floats and as plain integers otherwise.
// The parents form a forest (no cycles), so a channel is at most two links away from a raw one: 16 modes. The host
// asks for the 10 "star" modes by default (every child predicts from a raw channel, decode depth 1).
//
//   forward (in place, before the normal filter pipeline):  child = ifmap(fmap(c) - fmap(parent))
//   backward (after the normal backward pipeline):          c     = ifmap(fmap(child) + fmap(parent))
//
// For float32 groups whose members all hold half data the key is f2h instead of fmap (is_float == 2), matching the
// pipeline those chunks take: child = f2h(f2h(c) - f2h(parent)). f2h is an involution, so the same argument holds.
// Likewise q255 / q65535 (is_float == 3 / 4, float32 or half) for groups taking those pipelines.
//
// Writing the difference back through ifmap means the pipeline's own fmap sees exactly fmap(c) - fmap(parent), and
// nothing else in the pipeline or the stored filter list changes. fmap is a bijection and the arithmetic is modular,
// so every bit pattern (NaN payloads, +-Inf, -0.0, denormals) round-trips.
//
// The mode of each group is chosen on the device: `estimate` sums bit_length(zigzag(W-delta)) over every 16th row for
// the three raw channels and the three pairwise differences, `select` picks the cheapest forest (keeping all raw unless
// it is estimated at least 1% smaller).
// ##########################################################################

namespace
{
    /// Parents value of a group whose mode the select kernel still has to choose.
    constexpr int8_t s_auto = 127;
    /// Like `s_auto`, but only modes in which every child predicts from a raw channel (depth 1, "star").
    constexpr int8_t s_auto_star = 126;
    constexpr size_t s_sample_rows = 16;
    constexpr size_t s_fallback_width = 1024;

    template<typename U>
    __device__ __forceinline__ U sign_mask()
    {
        return static_cast<U>(static_cast<U>(1) << (sizeof(U) * 8 - 1));
    }

    /// Float: 0 integer (identity), 1 fmap, 2 f2h (float32 only), 3 q255, 4 q65535 (involutions).
    template<typename U, int Float>
    __device__ __forceinline__ U to_ordered(const U v)
    {
        if constexpr (Float == 3)
        {
            return plugin::quant::apply<255, U>(v);
        }
        else if constexpr (Float == 4)
        {
            return plugin::quant::apply<65535, U>(v);
        }
        else if constexpr (Float == 2)
        {
            return static_cast<U>(plugin::f2h::apply(static_cast<uint32_t>(v)));
        }
        else if constexpr (Float == 1)
        {
            return (v & sign_mask<U>()) ? static_cast<U>(~v) : static_cast<U>(v | sign_mask<U>());
        }
        else
        {
            return v;
        }
    }

    template<typename U, int Float>
    __device__ __forceinline__ U from_ordered(const U v)
    {
        if constexpr (Float >= 3)
        {
            return to_ordered<U, Float>(v);
        }
        else if constexpr (Float == 2)
        {
            return static_cast<U>(plugin::f2h::apply(static_cast<uint32_t>(v)));
        }
        else if constexpr (Float == 1)
        {
            return (v & sign_mask<U>()) ? static_cast<U>(v & static_cast<U>(~sign_mask<U>())) : static_cast<U>(~v);
        }
        else
        {
            return v;
        }
    }

    /// bit_length(zigzag(r)) for a residual r of U's width.
    template<typename U>
    __device__ __forceinline__ unsigned int folded_bits(const U r)
    {
        constexpr int bits = sizeof(U) * 8;
        const uint32_t s = static_cast<uint32_t>(r) << (32 - bits); // sign-extend through the top of 32 bits
        const int32_t signed_r = static_cast<int32_t>(s) >> (32 - bits);
        const uint32_t zz = (static_cast<uint32_t>(signed_r) << 1) ^ static_cast<uint32_t>(signed_r >> 31);
        return 32 - __clz(zz);
    }

    /// Group g: the byte offsets of its three chunks and their (equal) length in bytes.
    struct group_view
    {
        const size_t* table;

        __device__ __forceinline__ size_t offset(const size_t g, const int c) const
        {
            return table[g * 4 + static_cast<size_t>(c)];
        }

        __device__ __forceinline__ size_t length(const size_t g) const
        {
            return table[g * 4 + 3];
        }
    };

    __device__ __forceinline__ size_t row_width(const size_t n, const size_t width)
    {
        const size_t w = width > 0 ? width : s_fallback_width;
        return w <= n ? w : n;
    }

    template<typename U, int Float>
    __global__ void estimate_kernel(
        const uint8_t* __restrict__ base,
        const group_view groups,
        const size_t width,
        unsigned long long* __restrict__ sums,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const size_t n = groups.length(g) / sizeof(U);
        const size_t w = row_width(n, width);
        cuda::std::array<unsigned long long, 6> local{};
        if (w > 1)
        {
            const size_t rows = (n / w + s_sample_rows - 1) / s_sample_rows;
            const size_t items = rows * (w - 1);
            const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t < items)
            {
                const size_t i = (t / (w - 1)) * s_sample_rows * w + 1 + t % (w - 1);
                cuda::std::array<U, 3> a{};
                cuda::std::array<U, 3> b{};
                for (int c = 0; c < 3; ++c)
                {
                    const U* x = reinterpret_cast<const U*>(base + groups.offset(g, c));
                    a[c] = to_ordered<U, Float>(x[i]);
                    b[c] = to_ordered<U, Float>(x[i - 1]);
                    local[c] = folded_bits<U>(static_cast<U>(a[c] - b[c]));
                }
                local[3] = folded_bits<U>(static_cast<U>(static_cast<U>(a[0] - a[1]) - static_cast<U>(b[0] - b[1])));
                local[4] = folded_bits<U>(static_cast<U>(static_cast<U>(a[0] - a[2]) - static_cast<U>(b[0] - b[2])));
                local[5] = folded_bits<U>(static_cast<U>(static_cast<U>(a[1] - a[2]) - static_cast<U>(b[1] - b[2])));
            }
        }
        for (int k = 0; k < 6; ++k)
        {
            unsigned long long v = local[k];
            for (int offset = 16; offset > 0; offset /= 2)
            {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if ((threadIdx.x & 31) == 0 && v != 0)
            {
                atomicAdd(&sums[g * 6 + static_cast<size_t>(k)], v);
            }
        }
    }

    __device__ __forceinline__ size_t pair_index(const int i, const int j)
    {
        // (0,1) -> 3, (0,2) -> 4, (1,2) -> 5
        const int lo = i < j ? i : j;
        const int hi = i < j ? j : i;
        return static_cast<size_t>(lo + hi + 2);
    }

    __global__ void select_kernel(
        const unsigned long long* __restrict__ sums,
        int8_t* __restrict__ parents,
        const size_t count)
    {
        const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (g >= count || (parents[g * 3] != s_auto && parents[g * 3] != s_auto_star))
        {
            return;
        }
        const bool star = parents[g * 3] == s_auto_star;
        const unsigned long long* s = sums + g * 6;
        const unsigned long long none = s[0] + s[1] + s[2];
        unsigned long long best = none;
        cuda::std::array<int, 3> best_p{-1, -1, -1};
        // Every combination of parent in {none, the other two} per channel; the cyclic ones are skipped.
        for (int combo = 1; combo < 27; ++combo)
        {
            cuda::std::array<int, 3> p{};
            int rest = combo;
            for (int c = 0; c < 3; ++c)
            {
                const int choice = rest % 3;
                rest /= 3;
                p[c] = choice == 0 ? -1 : (c + choice) % 3;
            }
            bool acyclic = true;
            for (int c = 0; c < 3; ++c)
            {
                int node = c;
                for (int step = 0; step < 3 && node >= 0; ++step)
                {
                    node = p[node];
                }
                acyclic = acyclic && node < 0;
                if (star && p[c] >= 0 && p[p[c]] >= 0)
                {
                    acyclic = false;
                }
            }
            if (!acyclic)
            {
                continue;
            }
            unsigned long long cost = 0;
            for (int c = 0; c < 3; ++c)
            {
                cost += p[c] < 0 ? s[c] : s[pair_index(c, p[c])];
            }
            if (cost < best)
            {
                best = cost;
                best_p = p;
            }
        }
        // Only leave the raw layout for an estimated gain of at least 1%.
        if (static_cast<double>(best) >= 0.99 * static_cast<double>(none))
        {
            best_p = {-1, -1, -1};
        }
        for (int c = 0; c < 3; ++c)
        {
            parents[g * 3 + static_cast<size_t>(c)] = static_cast<int8_t>(best_p[c]);
        }
    }

    template<typename U, int Float>
    __global__ void forward_kernel(
        uint8_t* __restrict__ base,
        const group_view groups,
        const int8_t* __restrict__ parents,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const int8_t* p = parents + g * 3;
        if (p[0] < 0 && p[1] < 0 && p[2] < 0)
        {
            return;
        }
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= groups.length(g) / sizeof(U))
        {
            return;
        }
        // All three are read before any is written: a child of a child predicts from the original values.
        cuda::std::array<U*, 3> x{};
        cuda::std::array<U, 3> m{};
        for (int c = 0; c < 3; ++c)
        {
            x[c] = reinterpret_cast<U*>(base + groups.offset(g, c));
            m[c] = to_ordered<U, Float>(x[c][i]);
        }
        for (int c = 0; c < 3; ++c)
        {
            if (p[c] >= 0)
            {
                x[c][i] = from_ordered<U, Float>(static_cast<U>(m[c] - m[p[c]]));
            }
        }
    }

    /// links[3 * l] = child pointer, [3 * l + 1] = parent pointer, [3 * l + 2] = bytes.
    template<typename U, int Float>
    __global__ void backward_kernel(const size_t* __restrict__ links, const size_t first)
    {
        const size_t l = first + blockIdx.y;
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= links[l * 3 + 2] / sizeof(U))
        {
            return;
        }
        U* child = reinterpret_cast<U*>(links[l * 3]);
        const U* parent = reinterpret_cast<const U*>(links[l * 3 + 1]);
        child[i] =
            from_ordered<U, Float>(static_cast<U>(to_ordered<U, Float>(child[i]) + to_ordered<U, Float>(parent[i])));
    }

    constexpr size_t s_threads = 256;

    template<typename U, int Float>
    cudaError_t launch(
        const int op,
        uint8_t* base,
        const size_t* table,
        const int8_t* parents,
        const size_t count,
        const size_t max_length,
        const size_t width,
        unsigned long long* sums,
        cudaStream_t stream)
    {
        const size_t n = max_length / sizeof(U);
        return plugin::for_each_slice(
            count,
            [&](const size_t first, const unsigned int slice)
            {
                if (op == 0)
                {
                    const size_t w = width > 0 ? width : s_fallback_width;
                    const size_t items = (n / (w > 1 ? w : 1) / s_sample_rows + 1) * w;
                    estimate_kernel<U, Float>
                        <<<dim3(plugin::blocks_for(items, s_threads), slice), s_threads, 0, stream>>>(
                            base,
                            group_view{table},
                            width,
                            sums,
                            first);
                }
                else if (op == 1)
                {
                    forward_kernel<U, Float><<<dim3(plugin::blocks_for(n, s_threads), slice), s_threads, 0, stream>>>(
                        base,
                        group_view{table},
                        parents,
                        first);
                }
                else
                {
                    backward_kernel<U, Float>
                        <<<dim3(plugin::blocks_for(n, s_threads), slice), s_threads, 0, stream>>>(table, first);
                }
            });
    }

    cudaError_t dispatch(
        const int op,
        uint8_t* base,
        const size_t* table,
        const int8_t* parents,
        const size_t count,
        const size_t max_length,
        const size_t width,
        const size_t typesize,
        const int is_float,
        unsigned long long* sums,
        cudaStream_t stream)
    {
        if (count == 0)
        {
            return cudaSuccess;
        }
        if (is_float == 3 || is_float == 4)
        {
            switch (typesize)
            {
            case 2:
                return is_float == 3
                           ? launch<uint16_t, 3>(op, base, table, parents, count, max_length, width, sums, stream)
                           : launch<uint16_t, 4>(op, base, table, parents, count, max_length, width, sums, stream);
            case 4:
                return is_float == 3
                           ? launch<uint32_t, 3>(op, base, table, parents, count, max_length, width, sums, stream)
                           : launch<uint32_t, 4>(op, base, table, parents, count, max_length, width, sums, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        if (is_float == 2)
        {
            return typesize == 4 ? launch<uint32_t, 2>(op, base, table, parents, count, max_length, width, sums, stream)
                                 : cudaErrorInvalidValue;
        }
        if (is_float != 0)
        {
            switch (typesize)
            {
            case 2:
                return launch<uint16_t, 1>(op, base, table, parents, count, max_length, width, sums, stream);
            case 4:
                return launch<uint32_t, 1>(op, base, table, parents, count, max_length, width, sums, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        switch (typesize)
        {
        case 1:
            return launch<uint8_t, 0>(op, base, table, parents, count, max_length, width, sums, stream);
        case 2:
            return launch<uint16_t, 0>(op, base, table, parents, count, max_length, width, sums, stream);
        case 4:
            return launch<uint32_t, 0>(op, base, table, parents, count, max_length, width, sums, stream);
        default:
            return cudaErrorInvalidValue;
        }
    }
} // namespace

extern "C"
{
    /// Add the 6 cost estimates of every group to `d_sums` (6 per group, zeroed by the caller). `d_groups` holds 4
    /// size_t per group: the byte offsets of its 3 chunks in `d_base` and their length in bytes. `width` is the row
    /// width in elements (0: rows of 1024).
    PLUGIN_EXPORT cudaError_t run_cross_estimate(
        const uint8_t* d_base,
        const size_t* d_groups,
        size_t count,
        size_t max_length,
        size_t width,
        size_t typesize,
        int is_float,
        unsigned long long* d_sums,
        cudaStream_t stream)
    {
        return dispatch(
            0,
            const_cast<uint8_t*>(d_base),
            d_groups,
            nullptr,
            count,
            max_length,
            width,
            typesize,
            is_float,
            d_sums,
            stream);
    }

    /// For every group whose `d_parents` entry is 127 (auto), write the 3 parents (-1 raw, else the sibling 0..2) of
    /// the cheapest forest by `d_sums`; 126 (auto star) restricts that to modes whose children all predict from a raw
    /// channel. Groups with preset parents are left alone.
    PLUGIN_EXPORT cudaError_t
    run_cross_select(const unsigned long long* d_sums, int8_t* d_parents, size_t count, cudaStream_t stream)
    {
        if (count == 0)
        {
            return cudaSuccess;
        }
        select_kernel<<<plugin::blocks_for(count, s_threads), s_threads, 0, stream>>>(d_sums, d_parents, count);
        return cudaGetLastError();
    }

    /// Replace every child chunk of every group in place by its difference to its parent (see the top of the file).
    PLUGIN_EXPORT cudaError_t run_cross_forward(
        uint8_t* d_base,
        const size_t* d_groups,
        const int8_t* d_parents,
        size_t count,
        size_t max_length,
        size_t typesize,
        int is_float,
        cudaStream_t stream)
    {
        return dispatch(1, d_base, d_groups, d_parents, count, max_length, 0, typesize, is_float, nullptr, stream);
    }

    /// Reconstruct children in place from their (already reconstructed) parents. `d_links` holds 3 size_t per link:
    /// child pointer, parent pointer, bytes. All links of one call must be independent of each other.
    PLUGIN_EXPORT cudaError_t run_cross_backward(
        const size_t* d_links,
        size_t count,
        size_t max_length,
        size_t typesize,
        int is_float,
        cudaStream_t stream)
    {
        return dispatch(2, nullptr, d_links, nullptr, count, max_length, 0, typesize, is_float, nullptr, stream);
    }
}
