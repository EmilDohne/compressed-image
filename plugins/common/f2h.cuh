/*
The map of the `f2h` filter for 32-bit floats that hold 16-bit floats.

With
    H = the 32-bit patterns that are a widened 16-bit float (including zeros, infinities, denormals and NaN payloads)
    L = 0x10000 to 0x1FFFF (32-bit denormals, which are never in H)
the map exchanges H and L and keeps all other patterns:
    x in H  ->  0x10000 | the 16-bit float, mapped like in fmap.cuh
    x in L  ->  the widened 16-bit float
It is its own inverse for all 2^32 patterns.
*/

#pragma once

#include <cstdint>
#include <cuda_runtime.h>


namespace plugin::f2h
{
    /// \brief The bits of a 16-bit float to those of the same 32-bit float, including the payload of a NaN.
    __device__ __forceinline__ uint32_t widen(const uint32_t h)
    {
        const uint32_t sign = (h & 0x8000u) << 16;
        const uint32_t exponent = (h >> 10) & 0x1Fu;
        const uint32_t mantissa = h & 0x3FFu;
        if (exponent == 0x1Fu)
        {
            return sign | 0x7F800000u | (mantissa << 13);
        }
        if (exponent != 0)
        {
            return sign | ((exponent + 112u) << 23) | (mantissa << 13);
        }
        if (mantissa == 0)
        {
            return sign;
        }
        // A denormal is mantissa * 2^-24, so its highest set bit p gives an exponent of p + 103.
        const uint32_t p = 31u - static_cast<uint32_t>(__clz(mantissa));
        return sign | ((p + 103u) << 23) | ((mantissa << (23u - p)) & 0x7FFFFFu);
    }

    /// \brief The 16-bit float that widens to `x`. `found` is false if there is none.
    __device__ __forceinline__ uint32_t narrow(const uint32_t x, bool& found)
    {
        const uint32_t sign = (x >> 16) & 0x8000u;
        const uint32_t exponent = (x >> 23) & 0xFFu;
        const uint32_t mantissa = x & 0x7FFFFFu;
        uint32_t h = 0;
        if (exponent == 0xFFu)
        {
            h = sign | 0x7C00u | (mantissa >> 13);
        }
        else if (exponent >= 113u && exponent <= 142u)
        {
            h = sign | ((exponent - 112u) << 10) | (mantissa >> 13);
        }
        else if (exponent >= 103u && exponent < 113u)
        {
            h = sign | ((mantissa | 0x800000u) >> (126u - exponent));
        }
        else
        {
            // Only a zero can still match.
            h = sign;
        }
        found = widen(h) == x;
        return h;
    }

    __device__ __forceinline__ uint32_t order16(const uint32_t h)
    {
        return (h & 0x8000u) ? (~h & 0xFFFFu) : (h | 0x8000u);
    }

    __device__ __forceinline__ uint32_t unorder16(const uint32_t c)
    {
        return (c & 0x8000u) ? (c & 0x7FFFu) : (~c & 0xFFFFu);
    }

    /// \brief The map, which is its own inverse.
    struct exchange
    {
        __device__ __forceinline__ uint32_t operator()(const uint32_t x) const
        {
            bool found = false;
            const uint32_t h = narrow(x, found);
            if (found)
            {
                return 0x10000u | order16(h);
            }
            if ((x >> 16) == 1u)
            {
                return widen(unorder16(x & 0xFFFFu));
            }
            return x;
        }
    };
} // namespace plugin::f2h
