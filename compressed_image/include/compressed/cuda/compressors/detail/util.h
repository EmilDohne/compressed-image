#pragma once

#include <cstdint>
#include <nvcomp.h>
#include <type_traits>

#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace detail
        {
            /// \brief The nvcomp element type for a buffer of T.
            ///
            /// The codecs that take an element type only handle integers, floating point types map to the integer of
            /// the same size.
            template<typename T>
            [[nodiscard]] constexpr nvcompType_t to_nvcomp_type() noexcept
            {
                if constexpr (std::is_same_v<T, char> || std::is_same_v<T, int8_t>)
                {
                    return NVCOMP_TYPE_CHAR;
                }
                else if constexpr (std::is_same_v<T, uint8_t>)
                {
                    return NVCOMP_TYPE_UCHAR;
                }
                else if constexpr (std::is_same_v<T, int16_t>)
                {
                    return NVCOMP_TYPE_SHORT;
                }
                else if constexpr (std::is_same_v<T, uint16_t>)
                {
                    return NVCOMP_TYPE_USHORT;
                }
                else if constexpr (std::is_same_v<T, int32_t>)
                {
                    return NVCOMP_TYPE_INT;
                }
                else if constexpr (std::is_same_v<T, uint32_t> || std::is_same_v<T, float>)
                {
                    return NVCOMP_TYPE_UINT;
                }
                else if constexpr (std::is_same_v<T, int64_t>)
                {
                    return NVCOMP_TYPE_LONGLONG;
                }
                else if constexpr (std::is_same_v<T, uint64_t> || std::is_same_v<T, double>)
                {
                    return NVCOMP_TYPE_ULONGLONG;
                }
#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
                else if constexpr (std::is_same_v<T, Imath::half>)
                {
                    return NVCOMP_TYPE_SHORT;
                }
#endif
                else
                {
                    return NVCOMP_TYPE_BITS;
                }
            }
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
