#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "enums.h"
#include "macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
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
        // zstd_gpu 32 KB since planepack (Dec 2026): -24% compress / -27% decode on 1024 mosaics, neutral on full
        // frames, -0.4% ratio, -17% compress VRAM.
        case enums::codec::zstd_gpu:
            return {32 * KB, 1 * MB, 9};
        // lz4_gpu 16 KB since planepack (Dec 2026): nvcomp's lz4 runs one warp per block, ~3x slower per byte on the
        // literal-heavy packed planes of noisy data, so small images were latency bound. 1024 mosaics -27% compress /
        // -23% decode, full frames -15% / -16%, bytes +0.1%.
        case enums::codec::lz4_gpu:
            return {16 * KB, 1 * MB, 9};
        case enums::codec::snappy_gpu:
        case enums::codec::deflate_gpu:
        case enums::codec::gdeflate_gpu:
            return {32 * KB, 1 * MB, 9};
        case enums::codec::cascaded_gpu:
            return {128 * KB, 4 * MB, 9};
        case enums::codec::zstd:
            return {32 * KB, 16 * MB, 4};
        case enums::codec::lz4:
            return {64 * KB, 16 * MB, 9};
        case enums::codec::lz4hc:
        case enums::codec::blosclz:
            return {32 * KB, 16 * MB, 9};
        }
        return {s_default_block_bytes, s_default_chunk_bytes, 9};
    }

    /// How to compress a channel or image; every unset field takes the codec's `get_codec_defaults`.
    ///
    /// Example:
    /// \code{.cpp}
    /// auto image = compressed::image<float>(channels, width, height, {"R", "G", "B"}, {.codec =
    /// compressed::enums::codec::zstd});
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
        /// The size of a chunk in bytes, aligned down to whole scanlines; a multiple of sizeof(T). Ignored with tiles.
        std::optional<size_t> chunk_bytes{};
        /// The gpu to compress on, only used by the gpu codecs; unset: the calling thread's current device.
        std::optional<int> gpu_device{};
        /// Store the channel as tiles of `tile_width` x `tile_height` pixels instead of runs of whole scanlines: each
        /// tile is one chunk (row by row inside it), so a region read only decompresses the tiles it overlaps rather
        /// than every full-width row of it. Set both or neither; 0 x 0 forces runs of scanlines. Unset (and with
        /// `chunk_bytes` unset too), the gpu codecs tile wide images by themselves (`detail::auto_tile_shape`: when a
        /// chunk of whole scanlines would hold fewer than 64 rows), which gains ratio as well; the cpu codecs keep
        /// scanlines. Tiles at the right and bottom edges are padded to the full size (repeating the last column and
        /// row); the padding is never returned.
        std::optional<size_t> tile_width{};
        /// See `tile_width`.
        std::optional<size_t> tile_height{};
        /// Downsampled levels an image builds while it is compressed (`image::build_levels`), for fast reads at a
        /// power-of-two scale. Only the image constructors and `image::read` use it. With a gpu codec, sparse levels
        /// are reduced on the gpu inside the compression batches (the chunk rows of bands are then rounded down to a
        /// multiple of 64, so that every level pixel comes from one chunk); otherwise (cpu codecs, `full`, chunks
        /// not 64-aligned) they are built on the host afterwards, which costs a decode of the whole image.
        enums::levels levels = enums::levels::none;
        /// Predict the channels of a colour group (R, G, B or X, Y, Z of one layer, found by channel name) from each
        /// other where that is estimated to compress better, chosen per chunk (cpu codecs: R and B / X and Z from G /
        /// Y, untiled images built from host memory or read from files). Decoding a predicted channel on its own then
        /// also decodes the channels it is predicted from. Unset: on, except for `cascaded_gpu`.
        std::optional<bool> cross_channel{};
        /// gpu codecs with `cross_channel` only, opt-in: also predict the R, G, B channels of every other layer (render
        /// pass, e.g. `VRayDiffuseFilter.R`; cryptomatte layers excluded) from the beauty's (unprefixed R, G, B) where
        /// that is estimated to compress better, chosen per chunk and channel; the colour prediction then works on the
        /// differences. Costs: decoding such a channel on its own also decodes its beauty channel and their colour
        /// parents (at most 4 chunks per chunk with the default star modes), and a pass keeps referencing the beauty
        /// it was compressed against (chunks edited later are compressed without it).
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
