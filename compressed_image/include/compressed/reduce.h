/*
Downsampling an image by a factor of 2 on the cpu. The result is the same with every compiler and on the gpu.
*/

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "enums.h"
#include "macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// The mean of four values. The compiler must not combine the operations of this as that changes how it is
        /// rounded.
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((optimize("fp-contract=off")))
#endif
        inline float quarter_sum(const float a, const float b, const float c, const float d) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            constexpr float quarter = 0.25f;
            return (a * quarter + b * quarter) + (c * quarter + d * quarter);
        }

        /// The mean of four values.
        ///
        /// Integers are rounded to the nearest one and half of one up. If the result is NaN, this returns the same one
        /// independent of the inputs.
        template<typename T>
        T box4(const T a, const T b, const T c, const T d) noexcept
        {
            if constexpr (std::is_integral_v<T>)
            {
                using wide = std::conditional_t<
                    std::is_signed_v<T>,
                    int64_t,
                    std::conditional_t<(sizeof(T) < 4), uint32_t, uint64_t>>;
                return static_cast<T>((wide{a} + wide{b} + wide{c} + wide{d} + 2) >> 2);
            }
            else
            {
                const float mean = quarter_sum(
                    static_cast<float>(a),
                    static_cast<float>(b),
                    static_cast<float>(c),
                    static_cast<float>(d));
                if (std::isnan(mean))
                {
                    T canonical;
                    if constexpr (sizeof(T) == 4)
                    {
                        const uint32_t bits = 0x7FC00000u;
                        std::memcpy(static_cast<void*>(&canonical), &bits, sizeof(T));
                    }
                    else if constexpr (sizeof(T) == 8)
                    {
                        const uint64_t bits = 0x7FF8000000000000u;
                        std::memcpy(static_cast<void*>(&canonical), &bits, sizeof(T));
                    }
                    else
                    {
                        static_assert(sizeof(T) == 2);
                        const uint16_t bits = 0x7E00u;
                        std::memcpy(static_cast<void*>(&canonical), &bits, sizeof(T));
                    }
                    return canonical;
                }
                return static_cast<T>(mean);
            }
        }

        /// Downsample an image by a factor of 2. If the size is odd, the last row or column is repeated.
        ///
        /// \param source      The pixels of the image.
        /// \param width       The width of the image.
        /// \param height      The height of the image.
        /// \param destination The pixels of the result, whose size is half of the image rounded up.
        /// \param method      How to combine the pixels.
        template<typename T>
        void reduce2x(
            const std::span<const T> source,
            const size_t width,
            const size_t height,
            const std::span<T> destination,
            const enums::reduction method) noexcept
        {
            const size_t out_width = (width + 1) / 2;
            const size_t out_height = (height + 1) / 2;
            for (size_t out_y = 0; out_y < out_height; ++out_y)
            {
                const T* row0 = source.data() + 2 * out_y * width;
                const T* row1 = source.data() + std::min(2 * out_y + 1, height - 1) * width;
                T* out = destination.data() + out_y * out_width;
                if (method == enums::reduction::nearest)
                {
                    for (size_t out_x = 0; out_x < out_width; ++out_x)
                    {
                        out[out_x] = row0[2 * out_x];
                    }
                    continue;
                }
                for (size_t out_x = 0; out_x < out_width; ++out_x)
                {
                    const size_t x0 = 2 * out_x;
                    const size_t x1 = std::min(x0 + 1, width - 1);
                    out[out_x] = box4(row0[x0], row0[x1], row1[x0], row1[x1]);
                }
            }
        }
    } // namespace detail
} // namespace NAMESPACE_COMPRESSED_IMAGE
