#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// ##########################################################################
// f2h: the involution over float32 bit patterns shared by the f2h filter and the cross plugin's f2h key.
//
//   H = the float32 patterns that are exactly a half widened (incl. +/-0, +/-Inf, denormal halves, NaN payloads)
//   L = 0x10000 .. 0x1FFFF (float32 denormals, never in H)
//
//   x in H -> 0x10000 | order(half(x))      (order = fmap on 16 bits: unsigned order == numeric order)
//   x in L -> widen(unorder(x & 0xFFFF))
//   else   -> x
//
// H and L are disjoint and both maps are bijections H <-> L, so f2h(f2h(x)) == x for all 2^32 patterns.
// ##########################################################################

namespace plugin::f2h
{
    /// Half bits -> float32 bits, bit-exact (NaN payloads shift into the top of the float mantissa).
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
        // denormal half: mantissa * 2^-24, highest set bit p -> float exponent p + 103
        const uint32_t p = 31u - static_cast<uint32_t>(__clz(mantissa));
        return sign | ((p + 103u) << 23) | ((mantissa << (23u - p)) & 0x7FFFFFu);
    }

    /// The half whose widening is `x`, if there is one (`found`); truncating candidate checked by widening back.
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
            h = sign; // only +/-0 can match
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

    /// The involution itself: forward == backward.
    __device__ __forceinline__ uint32_t apply(const uint32_t x)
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
} // namespace plugin::f2h
