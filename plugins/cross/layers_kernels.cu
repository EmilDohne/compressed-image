#include <cstdint>
#include <cuda/std/array>
#include <cuda_runtime.h>

#include "common/segments.cuh"

// ##########################################################################
// layers: cross-layer prediction of a render pass from the beauty (compiled into compressed_cross_plugin)
//
// A layer group is chunk k of a layer's R, G, B (e.g. VRayDiffuseFilter) and chunk k of the beauty's R, G, B. Each
// member c is stored either as it is or as the wrap-around difference to the beauty's c, in the fmap domain for
// floats (plain integers otherwise), chosen per member:
//
//   forward (in place, before cross-channel prediction):  M.c = ifmap(fmap(M.c) - fmap(c))
//   backward: cross's backward kernel (the same addition), after cross-channel prediction is undone.
//
// The colour stage (plugins/cross) then runs on the result, so a member predicted from the beauty and a colour
// sibling predicted from it give the parallelogram M.R - R - (M.G - G) where that is cheaper.
//
// The members' choice is made on the device from bit_length(zigzag(W-delta)) sums over every 16th row (like cross's
// estimate): the 3 members raw, the 3 differences to the beauty, and the pairwise colour differences of both. `select`
// takes, of the 8 member subsets, the one with the cheapest best star colour mode (colour pairs only between members
// with the same choice), if it is at least `s_margin` cheaper than predicting nothing.
// ##########################################################################

namespace
{
    constexpr size_t s_sample_rows = 16;
    constexpr size_t s_fallback_width = 1024;
    constexpr size_t s_sums = 12;
    constexpr size_t s_table = 7;
    /// A layer is only predicted for an estimated gain of at least 2% (cross-channel prediction uses 1%): a wrong
    /// choice costs a decode dependency as well as bytes. 1024 mosaics, zstd_gpu: 0 and 2% gave the same bytes; 5%
    /// was +0.1% on f16 but -2.7% on f32 (Monza effectsResult), 10% -5%.
    constexpr double s_margin = 0.02;

    template<typename U>
    __device__ __forceinline__ U sign_mask()
    {
        return static_cast<U>(static_cast<U>(1) << (sizeof(U) * 8 - 1));
    }

    template<typename U, bool Float>
    __device__ __forceinline__ U to_ordered(const U v)
    {
        if constexpr (Float)
        {
            return (v & sign_mask<U>()) ? static_cast<U>(~v) : static_cast<U>(v | sign_mask<U>());
        }
        else
        {
            return v;
        }
    }

    template<typename U, bool Float>
    __device__ __forceinline__ U from_ordered(const U v)
    {
        if constexpr (Float)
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
        const uint32_t s = static_cast<uint32_t>(r) << (32 - bits);
        const int32_t signed_r = static_cast<int32_t>(s) >> (32 - bits);
        const uint32_t zz = (static_cast<uint32_t>(signed_r) << 1) ^ static_cast<uint32_t>(signed_r >> 31);
        return 32 - __clz(zz);
    }

    /// Group g: the byte offsets of the layer's 3 chunks (0..2) and the beauty's (3..5), and their length in bytes.
    struct group_view
    {
        const size_t* table;

        __device__ __forceinline__ size_t offset(const size_t g, const int c) const
        {
            return table[g * s_table + static_cast<size_t>(c)];
        }

        __device__ __forceinline__ size_t length(const size_t g) const
        {
            return table[g * s_table + 6];
        }
    };

    __device__ __forceinline__ size_t row_width(const size_t n, const size_t width)
    {
        const size_t w = width > 0 ? width : s_fallback_width;
        return w <= n ? w : n;
    }

    /// sums[g * 12 + k]: k 0..2 the members raw, 3..5 minus the beauty, 6..8 the raw colour pairs (01, 02, 12),
    /// 9..11 the colour pairs of the differences.
    template<typename U, bool Float>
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
        cuda::std::array<unsigned long long, s_sums> local{};
        if (w > 1)
        {
            const size_t rows = (n / w + s_sample_rows - 1) / s_sample_rows;
            const size_t items = rows * (w - 1);
            const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t < items)
            {
                const size_t i = (t / (w - 1)) * s_sample_rows * w + 1 + t % (w - 1);
                // Per member: the W-delta of the raw value (a) and of the difference to the beauty (d).
                cuda::std::array<U, 3> a{};
                cuda::std::array<U, 3> a_left{};
                cuda::std::array<U, 3> d{};
                cuda::std::array<U, 3> d_left{};
                for (int c = 0; c < 3; ++c)
                {
                    const U* m = reinterpret_cast<const U*>(base + groups.offset(g, c));
                    const U* r = reinterpret_cast<const U*>(base + groups.offset(g, c + 3));
                    a[c] = to_ordered<U, Float>(m[i]);
                    a_left[c] = to_ordered<U, Float>(m[i - 1]);
                    d[c] = static_cast<U>(a[c] - to_ordered<U, Float>(r[i]));
                    d_left[c] = static_cast<U>(a_left[c] - to_ordered<U, Float>(r[i - 1]));
                    local[c] = folded_bits<U>(static_cast<U>(a[c] - a_left[c]));
                    local[3 + c] = folded_bits<U>(static_cast<U>(d[c] - d_left[c]));
                }
                const cuda::std::array<cuda::std::array<int, 2>, 3> pairs{{{0, 1}, {0, 2}, {1, 2}}};
                for (int p = 0; p < 3; ++p)
                {
                    const int x = pairs[p][0];
                    const int y = pairs[p][1];
                    local[6 + p] = folded_bits<U>(
                        static_cast<U>(static_cast<U>(a[x] - a[y]) - static_cast<U>(a_left[x] - a_left[y])));
                    local[9 + p] = folded_bits<U>(
                        static_cast<U>(static_cast<U>(d[x] - d[y]) - static_cast<U>(d_left[x] - d_left[y])));
                }
            }
        }
        for (size_t k = 0; k < s_sums; ++k)
        {
            unsigned long long v = local[k];
            for (int offset = 16; offset > 0; offset /= 2)
            {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if ((threadIdx.x & 31) == 0 && v != 0)
            {
                atomicAdd(&sums[g * s_sums + k], v);
            }
        }
    }

    __device__ __forceinline__ int pair_index(const int i, const int j)
    {
        // (0,1) -> 0, (0,2) -> 1, (1,2) -> 2
        const int lo = i < j ? i : j;
        const int hi = i < j ? j : i;
        return lo + hi - 1;
    }

    /// The cost of the cheapest star colour mode (each child predicts from a raw sibling) of members whose choice is
    /// `pattern` (bit c set: member c minus the beauty), with cross's 1% margin over all raw.
    __device__ double colour_cost(const unsigned long long* s, const int pattern)
    {
        cuda::std::array<unsigned long long, 3> single{};
        for (int c = 0; c < 3; ++c)
        {
            single[c] = (pattern >> c & 1) ? s[3 + c] : s[c];
        }
        const unsigned long long none = single[0] + single[1] + single[2];
        unsigned long long best = none;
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
            bool valid = true;
            unsigned long long cost = 0;
            for (int c = 0; c < 3; ++c)
            {
                if (p[c] < 0)
                {
                    cost += single[c];
                    continue;
                }
                const bool same = (pattern >> c & 1) == (pattern >> p[c] & 1);
                valid = valid && p[p[c]] < 0 && same;
                cost += (pattern >> c & 1) ? s[9 + pair_index(c, p[c])] : s[6 + pair_index(c, p[c])];
            }
            if (valid && cost < best)
            {
                best = cost;
            }
        }
        return static_cast<double>(best) < 0.99 * static_cast<double>(none) ? static_cast<double>(best)
                                                                            : static_cast<double>(none);
    }

    __global__ void select_kernel(
        const unsigned long long* __restrict__ sums,
        int8_t* __restrict__ flags,
        const size_t count)
    {
        const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (g >= count)
        {
            return;
        }
        const unsigned long long* s = sums + g * s_sums;
        const double unpredicted = colour_cost(s, 0);
        double best = unpredicted;
        int best_pattern = 0;
        for (int pattern = 1; pattern < 8; ++pattern)
        {
            const double cost = colour_cost(s, pattern);
            if (cost < best)
            {
                best = cost;
                best_pattern = pattern;
            }
        }
        if (best >= (1.0 - s_margin) * unpredicted)
        {
            best_pattern = 0;
        }
        for (int c = 0; c < 3; ++c)
        {
            flags[g * 3 + static_cast<size_t>(c)] = static_cast<int8_t>(best_pattern >> c & 1);
        }
    }

    template<typename U, bool Float>
    __global__ void forward_kernel(
        uint8_t* __restrict__ base,
        const group_view groups,
        const int8_t* __restrict__ flags,
        const size_t first)
    {
        const size_t g = first + blockIdx.y;
        const int8_t* f = flags + g * 3;
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if ((f[0] | f[1] | f[2]) == 0 || i >= groups.length(g) / sizeof(U))
        {
            return;
        }
        for (int c = 0; c < 3; ++c)
        {
            if (f[c] != 0)
            {
                U* m = reinterpret_cast<U*>(base + groups.offset(g, c));
                const U* r = reinterpret_cast<const U*>(base + groups.offset(g, c + 3));
                m[i] = from_ordered<U, Float>(static_cast<U>(to_ordered<U, Float>(m[i]) - to_ordered<U, Float>(r[i])));
            }
        }
    }

    constexpr size_t s_threads = 256;

    template<typename U, bool Float>
    cudaError_t launch(
        const bool estimate,
        uint8_t* base,
        const size_t* table,
        const int8_t* flags,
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
                if (estimate)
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
                else
                {
                    forward_kernel<U, Float><<<dim3(plugin::blocks_for(n, s_threads), slice), s_threads, 0, stream>>>(
                        base,
                        group_view{table},
                        flags,
                        first);
                }
            });
    }

    cudaError_t dispatch(
        const bool estimate,
        uint8_t* base,
        const size_t* table,
        const int8_t* flags,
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
        if (is_float != 0)
        {
            switch (typesize)
            {
            case 2:
                return launch<uint16_t, true>(estimate, base, table, flags, count, max_length, width, sums, stream);
            case 4:
                return launch<uint32_t, true>(estimate, base, table, flags, count, max_length, width, sums, stream);
            default:
                return cudaErrorInvalidValue;
            }
        }
        switch (typesize)
        {
        case 1:
            return launch<uint8_t, false>(estimate, base, table, flags, count, max_length, width, sums, stream);
        case 2:
            return launch<uint16_t, false>(estimate, base, table, flags, count, max_length, width, sums, stream);
        case 4:
            return launch<uint32_t, false>(estimate, base, table, flags, count, max_length, width, sums, stream);
        default:
            return cudaErrorInvalidValue;
        }
    }
} // namespace

extern "C"
{
    /// Add the 12 cost estimates of every layer group to `d_sums` (12 per group, zeroed by the caller). `d_groups`
    /// holds 7 size_t per group: the byte offsets in `d_base` of the layer's 3 chunks, then of the beauty's 3, then
    /// their length in bytes. `width` is the row width in elements (0: rows of 1024).
    PLUGIN_EXPORT cudaError_t run_layers_estimate(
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
            true,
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

    /// Write the choice of every layer group's 3 members to `d_flags` (3 per group: 1 = minus the beauty, 0 = as is).
    PLUGIN_EXPORT cudaError_t
    run_layers_select(const unsigned long long* d_sums, int8_t* d_flags, size_t count, cudaStream_t stream)
    {
        if (count == 0)
        {
            return cudaSuccess;
        }
        select_kernel<<<plugin::blocks_for(count, s_threads), s_threads, 0, stream>>>(d_sums, d_flags, count);
        return cudaGetLastError();
    }

    /// Replace every flagged member in place by its difference to the beauty's (see the top of the file).
    PLUGIN_EXPORT cudaError_t run_layers_forward(
        uint8_t* d_base,
        const size_t* d_groups,
        const int8_t* d_flags,
        size_t count,
        size_t max_length,
        size_t typesize,
        int is_float,
        cudaStream_t stream)
    {
        return dispatch(false, d_base, d_groups, d_flags, count, max_length, 0, typesize, is_float, nullptr, stream);
    }
}
