#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "macros.h"
#include "enums.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    /// Fallback chunk size (4MB) for internal placeholders and codecs without a tuned entry. The public API defaults
    /// come from `get_codec_defaults`.
    constexpr static inline size_t s_default_chunk_bytes = 4'194'304;
    /// Fallback block size (32KB) for internal placeholders and codecs without a tuned entry. The public API defaults
    /// come from `get_codec_defaults`.
    constexpr static inline size_t s_default_block_bytes = 32'768;

    /// Block size, chunk size and compression level used when the caller does not pass one.
    struct codec_defaults
    {
        size_t block_bytes;
        size_t chunk_bytes;
        uint8_t level;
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
        return {s_default_block_bytes, s_default_chunk_bytes, 9};
    }

    /// How to compress a channel or image; every unset field takes the codec's `get_codec_defaults`.
    ///
    /// Example:
    /// \code{.cpp}
    /// auto image = compressed::image<float>(channels, width, height, {"R", "G", "B"}, {.codec = compressed::enums::codec::zstd});
    /// \endcode
    struct params
    {
        /// Unset: `lz4` for host data, `lz4_gpu` for device data; `image::add_channel` uses the image's codec. A gpu
        /// codec without a usable gpu falls back to its cpu equivalent (with a warning).
        std::optional<enums::codec> codec{};
        /// 0-9, only used by the cpu codecs; anything above 9 throws std::invalid_argument. Note that an integer above
        /// 255 wraps when converted to uint8_t.
        std::optional<uint8_t> level{};
        /// The size of the blocks inside a chunk, in bytes.
        std::optional<size_t> block_bytes{};
        /// The size of a chunk in bytes, aligned down to whole scanlines; a multiple of sizeof(T).
        std::optional<size_t> chunk_bytes{};
        /// The gpu to compress on, only used by the gpu codecs; unset: the calling thread's current device.
        std::optional<int> gpu_device{};
    };
} // NAMESPACE_COMPRESSED_IMAGE
