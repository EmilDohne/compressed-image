/*
The order-preserving map of floating point values to unsigned integers.

Positive values get their sign bit set and negative ones have all bits flipped, after which the integers are ordered
like the values. This is a bijection over all bit patterns, so NaN payloads, infinities, negative zeros and denormals
are restored exactly.
*/

#pragma once

#include <cuda_runtime.h>

#include "common/sign_fold.cuh"


namespace plugin::fmap
{
    /// \brief The bits of a floating point value to its integer.
    struct to_ordered
    {
        template<typename T>
        __device__ __forceinline__ T operator()(const T v) const
        {
            constexpr T sign = sign_bit<T>();
            return (v & sign) ? static_cast<T>(~v) : static_cast<T>(v | sign);
        }
    };

    /// \brief The inverse of `to_ordered`.
    struct from_ordered
    {
        template<typename T>
        __device__ __forceinline__ T operator()(const T v) const
        {
            constexpr T sign = sign_bit<T>();
            return (v & sign) ? static_cast<T>(v & static_cast<T>(~sign)) : static_cast<T>(~v);
        }
    };
} // namespace plugin::fmap
