/*
How to compress a channel or an image.

This header file includes the following:

codec_defaults, get_codec_defaults
    The block size, chunk size and level of each codec.

params
    The parameters that can be set for compressing a channel or image.

region
    A rectangle of an image or channel.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "enums.h"
#include "macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    /// The chunk size (4MB) where no codec is known, see `get_codec_defaults` for the ones of each codec.
    constexpr static inline size_t s_default_chunk_bytes = 4'194'304;
    /// The block size (32KB) where no codec is known, see `get_codec_defaults` for the ones of each codec.
    constexpr static inline size_t s_default_block_bytes = 32'768;

    /// The block size, chunk size and compression level that are used if the caller does not pass them.
    struct codec_defaults
    {
        size_t block_bytes;
        size_t chunk_bytes;
        uint8_t level;
    };

    /// The defaults of each codec. The level is ignored by the gpu codecs.
    ///
    /// \note The levels are those of blosc2, which maps the level 9 of zstd to its level 22. This is a lot slower than
    ///       the default for almost the same size.
    constexpr codec_defaults get_codec_defaults(const enums::codec codec) noexcept
    {
        constexpr size_t kb = 1024;
        constexpr size_t mb = 1024 * kb;
        switch (codec)
        {
        case enums::codec::zstd_gpu:
            return {32 * kb, 1 * mb, 9};
        case enums::codec::lz4_gpu:
            return {16 * kb, 1 * mb, 9};
        case enums::codec::snappy_gpu:
        case enums::codec::deflate_gpu:
        case enums::codec::gdeflate_gpu:
            return {32 * kb, 1 * mb, 9};
        case enums::codec::cascaded_gpu:
            return {128 * kb, 4 * mb, 9};
        case enums::codec::zstd:
            return {32 * kb, 16 * mb, 4};
        case enums::codec::lz4:
            return {64 * kb, 16 * mb, 9};
        case enums::codec::lz4hc:
        case enums::codec::blosclz:
            return {32 * kb, 16 * mb, 9};
        }
        return {s_default_block_bytes, s_default_chunk_bytes, 9};
    }

    /// How to compress a channel or image. Fields that are not set use the defaults of the codec.
    ///
    /// Example:
    /// \code{.cpp}
    /// auto image = compressed::image<float>(channels, width, height, {"R", "G", "B"}, {.codec =
    /// compressed::enums::codec::zstd});
    /// \endcode
    struct params
    {
        /// The codec, by default `lz4` for data in host memory and `lz4_gpu` for data in device memory.
        /// `image::add_channel` uses the one of the image instead. If there is no usable gpu, a gpu codec falls back to
        /// its cpu equivalent with a warning.
        std::optional<enums::codec> codec{};
        /// The compression level between 0 and 9, which is only used by the cpu codecs. Anything above 9 throws a
        /// std::invalid_argument.
        std::optional<uint8_t> level{};
        /// The size of the blocks inside a chunk, in bytes.
        std::optional<size_t> block_bytes{};
        /// The size of a chunk in bytes, which is rounded down to whole scanlines. This is ignored for tiles.
        std::optional<size_t> chunk_bytes{};
        /// The gpu to compress on, by default the current device of the calling thread. This is only used by the gpu
        /// codecs.
        std::optional<int> gpu_device{};
        /// The width of the tiles to store the channel as, instead of whole scanlines. Each tile is a chunk, so reading
        /// a region only decompresses the tiles that overlap it.
        ///
        /// Either both the width and height have to be set or none of them. If they are not set, the gpu codecs use
        /// tiles for wide images unless `chunk_bytes` is set (see `detail::auto_tile_shape`) and the cpu codecs never
        /// do. Setting both to 0 disables tiles.
        std::optional<size_t> tile_width{};
        /// The height of the tiles, see `tile_width`.
        std::optional<size_t> tile_height{};
        /// The downsampled levels to store for fast reads at a power-of-two scale, see `image::build_levels`. These are
        /// only built by the constructors of an image and `image::read`.
        ///
        /// \note Only the sparse levels of a gpu codec are built during the compression. All others need to decompress
        ///       the whole image afterwards.
        enums::levels levels = enums::levels::none;
        /// Whether to predict the channels R, G, B or X, Y, Z of a layer from each other, by default for all codecs but
        /// `cascaded_gpu`. This is decided for each chunk by what is estimated to be smaller.
        ///
        /// \note Decompressing such a channel on its own also decompresses those it is predicted from. The cpu codecs
        ///       do not support this for tiles.
        std::optional<bool> cross_channel{};
        /// Whether to predict the R, G and B channels of each layer from those of the beauty (the ones without a layer
        /// name), except for cryptomattes. This needs a gpu codec and `cross_channel`.
        ///
        /// \note Decompressing such a channel on its own also decompresses the beauty and any channels these are
        ///       predicted from, which are up to 4 chunks for each chunk. Chunks that are modified later are no longer
        ///       predicted from the beauty.
        bool predict_layers = false;
    };

    /// A rectangle of an image or channel in pixels: the columns [x, x + width) of the rows [y, y + height).
    ///
    /// Example:
    /// \code{.cpp}
    /// // The 256 x 128 pixels whose top-left corner is (512, 64).
    /// std::vector<float> pixels = channel.get_decompressed(compressed::region{.x = 512, .y = 64, .width = 256, .height
    /// = 128});
    /// \endcode
    struct region
    {
        size_t x = 0;
        size_t y = 0;
        size_t width = 0;
        size_t height = 0;

        /// The number of pixels in the region.
        [[nodiscard]] size_t size() const noexcept
        {
            return width * height;
        }
    };
} // namespace NAMESPACE_COMPRESSED_IMAGE
