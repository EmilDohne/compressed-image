/*
Converting between a float and the bits of a half, which works without OpenImageIO and Imath.

This header file includes the following:

half_to_float
    The value of a half.

float_to_half
    The bits of the half that is closest to a float.
*/

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// \brief The value of a half, which a float can always hold exactly.
        ///
        /// \param bits The bits of the half.
        [[nodiscard]] constexpr float half_to_float(const uint16_t bits) noexcept
        {
            const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000) << 16;
            // The exponent and mantissa at their position in a float.
            const uint32_t magnitude = (static_cast<uint32_t>(bits) & 0x7FFF) << 13;
            if (magnitude >= 0x0F800000)
            {
                // Infinity and NaN.
                return std::bit_cast<float>(sign | 0x7F800000 | magnitude);
            }
            if (magnitude >= 0x00800000)
            {
                // The exponent of a float is larger by 127 - 15.
                return std::bit_cast<float>(sign | (magnitude + 0x38000000));
            }
            // Zero and the denormals are multiples of 2^-24.
            const float value = static_cast<float>(bits & 0x03FF) * 0x1p-24f;
            return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(value));
        }

        /// \brief The bits of the half that is closest to a float.
        ///
        /// A value in the middle of two halves is rounded to the one with an even mantissa and a value that is too
        /// large becomes infinity. A NaN stays a NaN and keeps the upper 10 bits of its payload.
        ///
        /// \param value The value to convert.
        [[nodiscard]] constexpr uint16_t float_to_half(const float value) noexcept
        {
            const auto bits = std::bit_cast<uint32_t>(value);
            const uint32_t sign = (bits >> 16) & 0x8000;
            const uint32_t magnitude = bits & 0x7FFFFFFF;
            if (magnitude > 0x7F800000)
            {
                // A payload of 0 would be infinity.
                const uint32_t payload = std::max<uint32_t>((magnitude >> 13) & 0x03FF, 1);
                return static_cast<uint16_t>(sign | 0x7C00 | payload);
            }
            // 65520 is in the middle of the largest half and the next power of two.
            if (magnitude >= std::bit_cast<uint32_t>(65520.0f))
            {
                return static_cast<uint16_t>(sign | 0x7C00);
            }
            if (magnitude >= std::bit_cast<uint32_t>(0x1p-14f))
            {
                // Rounds up if the removed 13 bits are more than half, or exactly half and the mantissa is odd.
                const uint32_t odd = (magnitude >> 13) & 1;
                return static_cast<uint16_t>(sign | ((magnitude - 0x38000000 + 0x0FFF + odd) >> 13));
            }
            // Denormals are multiples of 2^-24. This is also the precision of a float at 0.5, so the addition rounds.
            const float rounded = std::bit_cast<float>(magnitude) + 0.5f;
            return static_cast<uint16_t>(sign | (std::bit_cast<uint32_t>(rounded) - std::bit_cast<uint32_t>(0.5f)));
        }
    } // namespace detail
} // namespace NAMESPACE_COMPRESSED_IMAGE
