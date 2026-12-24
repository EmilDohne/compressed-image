/*
The type Imath::half for the tests.

Without OpenImageIO there is no Imath, so this has its own class with the functions the tests use. It also checks that
the library works with a half type it does not know.
*/

#pragma once

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE

#include <OpenImageIO/half.h>

#else

#include <compressed/detail/half.h>
#include <cstdint>

namespace Imath
{
    class half
    {
    public:
        half() = default;

        half(const float value) noexcept
            : m_bits(compressed::detail::float_to_half(value))
        {
        }

        operator float() const noexcept
        {
            return compressed::detail::half_to_float(m_bits);
        }

        [[nodiscard]] uint16_t bits() const noexcept
        {
            return m_bits;
        }

        void setBits(const uint16_t bits) noexcept
        {
            m_bits = bits;
        }

    private:
        uint16_t m_bits = 0;
    };
} // namespace Imath

using Imath::half;

#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE
