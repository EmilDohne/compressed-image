/*
Maps of signed differences to unsigned integers whose size follows the magnitude of the difference.
*/

#pragma once

#include <cstdint>
#include <cuda_runtime.h>


namespace plugin
{
    /// \brief The highest bit of an unsigned integer.
    template<typename T>
    __device__ __forceinline__ constexpr T sign_bit()
    {
        return static_cast<T>(static_cast<T>(1) << (sizeof(T) * 8 - 1));
    }

    /// \brief The position of the highest set bit plus one, 0 for a value of 0.
    template<typename T>
    __device__ __forceinline__ int bit_length(const T v)
    {
        if constexpr (sizeof(T) == 8)
        {
            return 64 - __clzll(static_cast<long long>(v));
        }
        else
        {
            return 32 - __clz(static_cast<int>(static_cast<uint32_t>(v)));
        }
    }

    namespace zigzag
    {
        /// \brief 0, -1, 1, -2, 2, ... to 0, 1, 2, 3, 4, ...
        struct fold
        {
            template<typename T>
            __device__ __forceinline__ T operator()(const T v) const
            {
                // All bits are set for a negative value.
                const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(v >> (sizeof(T) * 8 - 1)));
                return static_cast<T>(static_cast<T>(v << 1) ^ sign);
            }
        };

        /// \brief The inverse of `fold`.
        struct unfold
        {
            template<typename T>
            __device__ __forceinline__ T operator()(const T u) const
            {
                const T sign = static_cast<T>(static_cast<T>(0) - static_cast<T>(u & 1));
                return static_cast<T>(static_cast<T>(u >> 1) ^ sign);
            }
        };
    } // namespace zigzag

    namespace signmag
    {
        /// \brief The magnitude in the upper bits and the sign in the lowest one.
        ///
        /// Unlike with zigzag the trailing zero bits of a negative value stay zero. The smallest negative value has no
        /// magnitude of its own and takes the code of a negative zero.
        struct fold
        {
            template<typename T>
            __device__ __forceinline__ T operator()(const T v) const
            {
                const bool negative = (v & sign_bit<T>()) != 0;
                T magnitude = v;
                if (negative)
                {
                    magnitude = static_cast<T>(static_cast<T>(0) - v);
                }
                return static_cast<T>(static_cast<T>(magnitude << 1) | static_cast<T>(negative));
            }
        };

        /// \brief The inverse of `fold`.
        struct unfold
        {
            template<typename T>
            __device__ __forceinline__ T operator()(const T u) const
            {
                const T magnitude = static_cast<T>(u >> 1);
                if ((u & 1) == 0)
                {
                    return magnitude;
                }
                if (magnitude == 0)
                {
                    return sign_bit<T>();
                }
                return static_cast<T>(static_cast<T>(0) - magnitude);
            }
        };
    } // namespace signmag
} // namespace plugin
