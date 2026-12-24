#include <array>
#include <bit>
#include <cmath>
#include <compressed/detail/half.h>
#include <cstdint>
#include <limits>
#include <utility>

#include "doctest.h"


using compressed::detail::float_to_half;
using compressed::detail::half_to_float;


TEST_CASE("Known values convert between half and float")
{
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const std::array<std::pair<uint16_t, float>, 11> values = {{
        {uint16_t{0x0000}, 0.0f},
        {uint16_t{0x8000}, -0.0f},
        {uint16_t{0x0001}, 0x1p-24f},
        {uint16_t{0x03FF}, 0x1.FF8p-15f},
        {uint16_t{0x0400}, 0x1p-14f},
        {uint16_t{0x3555}, 0.333251953125f},
        {uint16_t{0x3C00}, 1.0f},
        {uint16_t{0xC000}, -2.0f},
        {uint16_t{0x7BFF}, 65504.0f},
        {uint16_t{0x7C00}, infinity},
        {uint16_t{0xFC00}, -infinity},
    }};
    for (const auto& [bits, value] : values)
    {
        INFO(value);
        CHECK(std::bit_cast<uint32_t>(half_to_float(bits)) == std::bit_cast<uint32_t>(value));
        CHECK(float_to_half(value) == bits);
    }
}


TEST_CASE("Every half converts to a float and back without a change")
{
    for (uint32_t bits = 0; bits <= 0xFFFF; ++bits)
    {
        const auto converted = float_to_half(half_to_float(static_cast<uint16_t>(bits)));
        if (converted != bits)
        {
            FAIL_CHECK("half ", bits, " converted to ", converted);
        }
    }
}


TEST_CASE("Floats are rounded to the closest half, and to the even one from the middle of two")
{
    for (const uint32_t sign : {0x0000u, 0x8000u})
    {
        const float factor = sign == 0 ? 1.0f : -1.0f;
        // The last half is followed by infinity, which is rounded to as if it was 65536.
        for (uint32_t low = 0; low < 0x7C00; ++low)
        {
            const uint32_t high = low + 1;
            const float low_value = half_to_float(static_cast<uint16_t>(low));
            const float high_value = high == 0x7C00 ? 65536.0f : half_to_float(static_cast<uint16_t>(high));
            const float middle = low_value + (high_value - low_value) * 0.5f;
            const uint32_t even = low % 2 == 0 ? low : high;

            const bool below = float_to_half(factor * std::nextafter(middle, low_value)) == (sign | low);
            const bool exact = float_to_half(factor * middle) == (sign | even);
            const bool above = float_to_half(factor * std::nextafter(middle, high_value)) == (sign | high);
            if (!below || !exact || !above)
            {
                FAIL_CHECK("wrong rounding between the halves ", sign | low, " and ", sign | high);
            }
        }
    }
    CHECK(float_to_half(std::numeric_limits<float>::max()) == 0x7C00);
    CHECK(float_to_half(std::numeric_limits<float>::denorm_min()) == 0x0000);
    CHECK(float_to_half(-std::numeric_limits<float>::denorm_min()) == 0x8000);
}


TEST_CASE("A NaN stays a NaN and keeps the upper bits of its payload")
{
    CHECK(float_to_half(std::bit_cast<float>(0x7FC00000u)) == 0x7E00);
    CHECK(float_to_half(std::bit_cast<float>(0xFFC02000u)) == 0xFE01);
    // Without the lowest bit this would be infinity.
    CHECK(float_to_half(std::bit_cast<float>(0x7F800001u)) == 0x7C01);
}
