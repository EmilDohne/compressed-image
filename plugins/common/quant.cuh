#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ##########################################################################
// quant: the involutions over float32 / half bit patterns shared by the q255 / q65535 filters and the cross plugin.
//
// Integer images read as float or half (OpenImageIO: v * float(1 / N), N = 255 or 65535) hold levels k / N that are
// not evenly spaced as bits, so predicting their bits leaves large residuals. Here every level becomes its integer k:
//
//   table(k) = bits of float(k) * float(1 / N) (half: rounded to half), k = 1 .. K   (K = N; half: min(N, 255))
//   H = { table(k) },  L = 1 .. K (float32 / half denormal patterns, never in H: table(1) > K)
//
//   x in H -> k        x in L -> table(x)        else -> x      (0 = table(0) stays 0)
//
// table is strictly increasing on 1 .. K, so this is a bijection H <-> L and quant(quant(x)) == x for all patterns:
// lossless on any data, forward == backward.
// ##########################################################################

namespace plugin::quant
{
    template<uint32_t N, typename U>
    __device__ __forceinline__ constexpr uint32_t limit()
    {
        return (sizeof(U) == 2 && N > 255u) ? 255u : N;
    }

    template<uint32_t N, typename U>
    __device__ __forceinline__ U table(const uint32_t k)
    {
        const float value = __fmul_rn(static_cast<float>(k), 1.0f / static_cast<float>(N));
        if constexpr (sizeof(U) == 2)
        {
            return static_cast<U>(__half_as_ushort(__float2half_rn(value)));
        }
        else
        {
            return static_cast<U>(__float_as_uint(value));
        }
    }

    /// The involution itself: forward == backward. U is uint16_t (half) or uint32_t (float32).
    template<uint32_t N, typename U>
    __device__ __forceinline__ U apply(const U x)
    {
        constexpr uint32_t k_max = limit<N, U>();
        if (x >= 1u && x <= k_max)
        {
            return table<N, U>(x);
        }
        float value = 0.0f;
        if constexpr (sizeof(U) == 2)
        {
            value = __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
        }
        else
        {
            value = __uint_as_float(x);
        }
        // NaN fails both comparisons.
        if (value > 0.0f && value <= 1.0f)
        {
            const uint32_t k = __float2uint_rn(value * static_cast<float>(N));
            if (k >= 1u && k <= k_max && table<N, U>(k) == x)
            {
                return static_cast<U>(k);
            }
        }
        return x;
    }
} // namespace plugin::quant
