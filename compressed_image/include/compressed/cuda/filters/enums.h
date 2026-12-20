#pragma once

#include <string_view>

#include "compressed/macros.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace enums
        {
            enum class filter
            {
                bytedelta,
                delta,
                xordelta,
                shuffle,
                fmap,
                zigzag,
                signmag,
                bitshuffle,
                med,
                hilbert,
                planepack,
                f2h,
                med2,
                q255,
                q65535,
            };

            constexpr std::string_view to_string(const filter _filter)
            {
                switch (_filter)
                {
                case filter::bytedelta: return "bytedelta";
                case filter::delta: return "delta";
                case filter::xordelta: return "xordelta";
                case filter::shuffle: return "shuffle";
                case filter::fmap: return "fmap";
                case filter::zigzag: return "zigzag";
                case filter::signmag: return "signmag";
                case filter::bitshuffle: return "bitshuffle";
                case filter::med: return "med";
                case filter::hilbert: return "hilbert";
                case filter::planepack: return "planepack";
                case filter::f2h: return "f2h";
                case filter::med2: return "med2";
                case filter::q255: return "q255";
                case filter::q65535: return "q65535";
                default: return "unknown";
                }
            }
        } // namespace enums
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
