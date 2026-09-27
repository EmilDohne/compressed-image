#pragma once

#include <cstddef>
#include <cstdint>

#include "macros.h"
#include "enums.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    /// Fallback chunk size (4MB) for internal placeholders and codecs without a tuned entry. The public API defaults
    /// come from `get_codec_defaults`.
    constexpr static inline size_t s_default_chunksize = 4'194'304;
    /// Fallback block size (32KB) for internal placeholders and codecs without a tuned entry. The public API defaults
    /// come from `get_codec_defaults`.
    constexpr static inline size_t s_default_blocksize = 32'768;

    /// Block size, chunk size and compression level used when the caller does not pass one.
    struct codec_defaults
    {
        size_t block_size;
        size_t chunk_size;
        uint8_t compression_level;
    };

    /// Per-codec defaults measured in the E3 sweep (RTX 5080 / 32 threads); explicit arguments always win.
    ///
    /// The level only matters for the cpu codecs. cpu zstd uses 4 instead of 9: blosc2 maps level 9 to zstd level 22
    /// (~12 MB/s) while 4 maps to zstd level 7, ~200x faster for ~0.1% ratio.
    constexpr codec_defaults get_codec_defaults(const enums::codec codec) noexcept
    {
        constexpr size_t KB = 1024;
        constexpr size_t MB = 1024 * KB;
        switch (codec)
        {
        case enums::codec::zstd_gpu: return {64 * KB, 1 * MB, 9};
        case enums::codec::lz4_gpu:
        case enums::codec::snappy_gpu:
        case enums::codec::deflate_gpu:
        case enums::codec::gdeflate_gpu: return {32 * KB, 1 * MB, 9};
        case enums::codec::cascaded_gpu: return {128 * KB, 4 * MB, 9};
        case enums::codec::zstd: return {32 * KB, 16 * MB, 4};
        case enums::codec::lz4: return {64 * KB, 16 * MB, 9};
        case enums::codec::lz4hc:
        case enums::codec::blosclz: return {32 * KB, 16 * MB, 9};
        }
        return {s_default_blocksize, s_default_chunksize, 9};
    }
} // NAMESPACE_COMPRESSED_IMAGE
