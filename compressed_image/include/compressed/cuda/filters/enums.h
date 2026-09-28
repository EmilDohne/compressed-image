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
                default: return "unknown";
                }
            }
        } // namespace enums
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
