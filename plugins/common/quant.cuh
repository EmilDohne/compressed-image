/*
The map of the `q255` and `q65535` filters for floating point values that hold integer levels.

Integer images that are read as floating point values hold the levels k * float(1 / N), with N = 255 or 65535. Their
bits are not evenly spaced, so predicting them leaves large differences. With level(k) = the bits of float(k) * float(1
/ N), rounded to 16 bits for a half, k = 1 to K K        = N, or 255 for a half the map exchanges the patterns level(k)
and k and keeps all others. The integers 1 to K are the bits of denormals smaller than level(1) and the levels increase
strictly, so the map is its own inverse for all patterns.
*/

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>


namespace plugin::quant
{
    /// \brief The largest integer K a level is mapped to.
    template<uint32_t N, typename U>
    __device__ __forceinline__ constexpr uint32_t limit()
    {
        return (sizeof(U) == 2 && N > 255u) ? 255u : N;
    }

    /// \brief The bits of the level `k`.
    template<uint32_t N, typename U>
    __device__ __forceinline__ U level(const uint32_t k)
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

    /// \brief The map, which is its own inverse. The bits are a uint16_t for a half and a uint32_t for a float.
    template<uint32_t N>
    struct exchange
    {
        template<typename U>
        __device__ __forceinline__ U operator()(const U x) const
        {
            constexpr uint32_t k_max = limit<N, U>();
            if (x >= 1u && x <= k_max)
            {
                return level<N, U>(x);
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

            // A NaN fails both comparisons.
            if (value > 0.0f && value <= 1.0f)
            {
                const uint32_t k = __float2uint_rn(value * static_cast<float>(N));
                if (k >= 1u && k <= k_max && level<N, U>(k) == x)
                {
                    return static_cast<U>(k);
                }
            }
            return x;
        }
    };
} // namespace plugin::quant
