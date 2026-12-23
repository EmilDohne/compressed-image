#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <execution>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "blosc2.h"
#include "blosc2/lazyschunk.h"
#include "blosc2/schunk.h"
#include "blosc2/typedefs.h"
#include "blosc2/wrapper.h"
#include "nlohmann/json.hpp"

#include "compressed/cuda/plugins/reduce.h"
#include "constants.h"
#include "context.h"
#include "detail/scoped_timer.h"
#include "detail/scratch_buffer_pool.h"
#include "enums.h"
#include "fwd.h"
#include "iterators/channel.h"
#include "logger.h"
#include "macros.h"
#include "reduce.h"
#include "util.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// Bytes of chunks a region read decompresses per step (see `channel::get_decompressed(region, ...)`): bounds
        /// its scratch memory while keeping enough chunks per batched gpu call.
        inline constexpr size_t s_region_window_bytes = size_t{64} << 20;

        /// The block of the coarsest level the gpu reduces per chunk (shift 6): chunk origins that are multiples of it
        /// let every level pixel up to that shift come from a single chunk.
        inline constexpr size_t s_level_rows = 64;

        /// Rows of full resolution `channel::build_levels` decodes and reduces per step (rounded to whole 2^top rows).
        inline constexpr size_t s_level_band_bytes = size_t{32} << 20;

        /// Uncompressed level bytes `image::build_levels` gathers across channels per batched gpu compression.
        inline constexpr size_t s_level_group_bytes = size_t{128} << 20;

        /// The codec that actually runs: a gpu codec without a usable gpu falls back to its cpu equivalent (with a
        /// warning), so that the gpu codecs are safe to select on any machine.
        inline enums::codec effective_codec(const enums::codec codec)
        {
            if (!enums::is_gpu_codec(codec) || cuda::is_available())
            {
                return codec;
            }
            const auto fallback = enums::s_gpu_codec_fallback.at(codec);
            NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                "Unable to use the provided gpu codec '{}': {}. Falling back to cpu codec '{}'.",
                enums::to_string(codec),
                cuda::unavailable_reason().value_or("the gpu path is unavailable"),
                enums::to_string(fallback));
            return fallback;
        }

        /// Throw std::invalid_argument for block / chunk sizes that cannot be compressed: an empty block (the gpu path
        /// divides by it), or a cpu (blosc2) block or chunk that does not fit blosc2's 32-bit size fields.
        inline void validate_sizes(const enums::codec codec, const size_t block_size, const size_t chunk_size)
        {
            if (block_size == 0)
            {
                throw std::invalid_argument("The block size must be greater than zero.");
            }
            constexpr auto max_cpu_bytes =
                static_cast<size_t>(std::numeric_limits<int32_t>::max()) - BLOSC2_MAX_OVERHEAD;
            if (!enums::is_gpu_codec(codec) && (block_size > max_cpu_bytes || chunk_size > max_cpu_bytes))
            {
                throw std::invalid_argument(
                    std::format(
                        "A block size of {:L} and chunk size of {:L} exceed the 2 GB limit of the cpu codecs (blosc2).",
                        block_size,
                        chunk_size));
            }
        }

        /// \brief Create a cpu or gpu compression context for `codec`.
        ///
        /// \param codec The compression codec, the type of context to initialize is inferred from this.
        /// \param num_threads The compression/decompression threads. Only used when the codec is cpu-based
        /// \param compression_level The compression level. Only used when the codec is cpu-based
        /// \param block_size The block size for the compressed data.
        /// \param gpu_device The GPU device to use for compression/decompression. Only used when the codec is gpu-based
        /// \param row_stride The pixels per row of the chunks, for the gpu filter pipeline and the cpu 2D predictors. 0
        /// leaves it unset.
        template<typename T>
        compression_context_var create_compression_context(
            const enums::codec codec,
            const size_t num_threads,
            const size_t compression_level,
            const size_t block_size,
            const int gpu_device,
            const size_t row_stride = 0)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (enums::is_gpu_codec(codec))
            {
                return gpu_compression_context{
                    .ctx = cuda::make_compression_context<T>(codec, gpu_device, block_size, row_stride)};
            }
            return cpu_compression_context{
                .compression_ctx = blosc2::create_compression_context<T>(
                    num_threads,
                    codec,
                    static_cast<uint8_t>(compression_level),
                    block_size,
                    row_stride),
                .decompression_ctx = blosc2::create_decompression_context(num_threads),
                .nthreads = num_threads};
        }

        /// `params` with every field filled in, for the codec that actually runs.
        struct resolved_params
        {
            enums::codec codec;
            uint8_t level;
            size_t block_bytes;
            size_t chunk_bytes;
            /// The device of a gpu codec, 0 for a cpu codec.
            int gpu_device;
            /// The tile size, 0 x 0 for runs of whole scanlines.
            size_t tile_width = 0;
            size_t tile_height = 0;
            /// The levels an image builds while it compresses (not passed on by as_params: channels ignore it).
            enums::levels levels = enums::levels::none;
            /// See `params::cross_channel`.
            bool cross_channel = true;
            /// See `params::predict_layers`.
            bool predict_layers = false;

            /// Back to `params`, to hand on to a constructor that resolves again (resolving is idempotent).
            params as_params() const
            {
                return {
                    .codec = codec,
                    .level = level,
                    .block_bytes = block_bytes,
                    .chunk_bytes = chunk_bytes,
                    .gpu_device = gpu_device,
                    .tile_width = tile_width,
                    .tile_height = tile_height,
                    .cross_channel = cross_channel,
                    .predict_layers = predict_layers};
            }
        };

        /// The tile shape the library picks for a gpu-compressed `width` x `height` image of `nchannels` channels of
        /// `typesize` bytes and chunks of `chunk_bytes`, or {0, 0} to keep runs of whole scanlines.
        ///
        /// Tiles only when a chunk of whole scanlines would hold fewer than 64 rows (wide images): below that the 2D
        /// filters (MED, hilbert) lose ratio and a region read decodes far more than it returns. A tile is about one
        /// chunk: as square as possible (64 to 512 rows, a power of two), but no taller than lets one row of tiles of
        /// every channel fit 128 MB (what `read` holds per band), and 128-column aligned (the MED strip width).
        inline std::pair<size_t, size_t> auto_tile_shape(
            const size_t width,
            const size_t height,
            const size_t nchannels,
            const size_t typesize,
            const size_t chunk_bytes = size_t{1} << 20)
        {
            constexpr size_t min_rows = 64;
            constexpr size_t max_rows = 512;
            constexpr size_t column_align = 128;
            constexpr size_t band_budget = size_t{128} << 20;
            const size_t elems = chunk_bytes / typesize;
            if (width == 0 || height == 0 || elems / width >= min_rows)
            {
                return {0, 0};
            }
            const auto floor2 = [](const size_t x) { return std::bit_floor(std::max<size_t>(1, x)); };
            const size_t square =
                std::clamp(floor2(static_cast<size_t>(std::sqrt(static_cast<double>(elems)))), min_rows, max_rows);
            const size_t row_bytes = width * std::max<size_t>(1, nchannels) * typesize;
            const size_t memory = band_budget >= row_bytes ? floor2(band_budget / row_bytes) : 1;
            const size_t tile_height = std::min(height, std::max(min_rows, std::min(square, memory)));
            const size_t columns = (width + elems / tile_height - 1) / (elems / tile_height);
            if (columns <= 1)
            {
                return {width, tile_height};
            }
            const size_t tile_width =
                ((width + columns - 1) / columns + column_align - 1) / column_align * column_align;
            return {std::min(tile_width, width), tile_height};
        }

        /// What `resolve_params` needs to pick tiles: the shape of the image (or channel) being compressed.
        struct layout_hint
        {
            size_t width = 0;
            size_t height = 0;
            size_t nchannels = 1;
            size_t typesize = 1;
        };

        /// Resolve `p`: the codec that actually runs (`effective_codec`, `default_codec` when unset) and its
        /// `get_codec_defaults` for every unset field.
        ///
        /// With a `hint`, a gpu codec whose tiles and chunk size are both unset gets `auto_tile_shape`'s tiles.
        ///
        /// \throws std::invalid_argument for a level above 9, invalid block / chunk sizes or an invalid gpu device.
        inline resolved_params resolve_params(
            const params& p,
            const enums::codec default_codec,
            const std::optional<layout_hint>& hint = std::nullopt)
        {
            const auto codec = effective_codec(p.codec.value_or(default_codec));
            const auto defaults = get_codec_defaults(codec);
            resolved_params resolved{
                .codec = codec,
                .level = p.level.value_or(defaults.level),
                .block_bytes = p.block_bytes.value_or(defaults.block_bytes),
                .chunk_bytes = p.chunk_bytes.value_or(defaults.chunk_bytes),
                .gpu_device = 0,
                // cascaded's RLE / bit-packing stage loses on natural images with it (-1.4% f16, -6.5% f32).
                .cross_channel = p.cross_channel.value_or(codec != enums::codec::cascaded_gpu),
                .predict_layers = p.predict_layers};
            if (resolved.level > 9)
            {
                throw std::invalid_argument(
                    std::format("The compression level must be in [0, 9], got {}.", resolved.level));
            }
            validate_sizes(resolved.codec, resolved.block_bytes, resolved.chunk_bytes);
            if (p.tile_width.has_value() != p.tile_height.has_value() ||
                (p.tile_width.value_or(0) == 0) != (p.tile_height.value_or(0) == 0))
            {
                throw std::invalid_argument(
                    std::format(
                        "Tiles need both a tile_width and a tile_height, both above zero (or both 0 for runs of"
                        " scanlines), got {} x {}.",
                        p.tile_width ? std::to_string(*p.tile_width) : std::string("unset"),
                        p.tile_height ? std::to_string(*p.tile_height) : std::string("unset")));
            }
            resolved.tile_width = p.tile_width.value_or(0);
            resolved.tile_height = p.tile_height.value_or(0);
            if (hint && !p.tile_width && !p.chunk_bytes && enums::is_gpu_codec(resolved.codec))
            {
                std::tie(resolved.tile_width, resolved.tile_height) =
                    auto_tile_shape(hint->width, hint->height, hint->nchannels, hint->typesize, resolved.chunk_bytes);
            }
            resolved.levels = p.levels;
            if (hint && hint->width != 0 && p.levels == enums::levels::sparse && resolved.tile_width == 0 &&
                enums::is_gpu_codec(resolved.codec))
            {
                // Gpu levels reduce every chunk on its own (see detail::gpu_levels), which needs chunk rows that are
                // a multiple of 64 (the 64x level's block): round down, but never below 64 rows.
                const size_t row_bytes = hint->width * hint->typesize;
                const size_t rows =
                    std::max(s_level_rows, resolved.chunk_bytes / row_bytes / s_level_rows * s_level_rows);
                resolved.chunk_bytes = rows * row_bytes;
            }
            if (resolved.tile_width != 0)
            {
                // A tile is one chunk, so it has to fit the cpu codecs' 2 GB too (measured in the largest element,
                // 4 bytes; saturating so a huge tile cannot wrap around to a small size).
                constexpr size_t max_element = 4;
                const bool huge = resolved.tile_height > SIZE_MAX / max_element / resolved.tile_width;
                validate_sizes(
                    resolved.codec,
                    resolved.block_bytes,
                    huge ? SIZE_MAX : resolved.tile_width * resolved.tile_height * max_element);
            }
            if (enums::is_gpu_codec(resolved.codec))
            {
                // An invalid device is the caller's mistake, so it fails instead of silently picking another one.
                if (p.gpu_device && (*p.gpu_device < 0 || *p.gpu_device >= cuda::device_count()))
                {
                    throw std::invalid_argument(
                        std::format(
                            "Invalid GPU device index {}, expected a value in [0, {}).",
                            *p.gpu_device,
                            cuda::device_count()));
                }
                resolved.gpu_device = p.gpu_device.value_or(cuda::current_device());
            }
            return resolved;
        }

        /// The tiles of a `width` x `height` channel stored as `tile_width` x `tile_height` tiles: chunk `idx` is the
        /// tile in column `idx % tiles_x()` and row `idx / tiles_x()`, its pixels row by row (`tile_width` apart).
        struct tile_grid
        {
            size_t width = 0;
            size_t height = 0;
            size_t tile_width = 0;
            size_t tile_height = 0;

            [[nodiscard]] size_t tiles_x() const noexcept
            {
                return (width + tile_width - 1) / tile_width;
            }

            [[nodiscard]] size_t tiles_y() const noexcept
            {
                return (height + tile_height - 1) / tile_height;
            }

            [[nodiscard]] size_t count() const noexcept
            {
                return tiles_x() * tiles_y();
            }

            [[nodiscard]] size_t tile_elems() const noexcept
            {
                return tile_width * tile_height;
            }

            /// The pixels of tile `idx` inside the channel; the rest of the tile (at the right and bottom edges) is
            /// padding.
            [[nodiscard]] region rect(const size_t idx) const noexcept
            {
                const size_t x = idx % tiles_x() * tile_width;
                const size_t y = idx / tiles_x() * tile_height;
                return {
                    .x = x,
                    .y = y,
                    .width = std::min(tile_width, width - x),
                    .height = std::min(tile_height, height - y)};
            }
        };

        /// Cut the whole rows `rows_data` (of a `width`-wide channel, the first row on a tile boundary) into tiles,
        /// in chunk order, into `tiles` (exactly the tiles' size). Edge tiles repeat their last column and row
        /// outwards, which costs the codecs next to nothing.
        template<typename T>
        void gather_tiles(
            const std::span<const T> rows_data,
            const size_t width,
            const size_t tile_width,
            const size_t tile_height,
            const std::span<T> tiles)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const tile_grid grid{
                .width = width,
                .height = rows_data.size() / width,
                .tile_width = tile_width,
                .tile_height = tile_height};
            assert(tiles.size() == grid.count() * grid.tile_elems());
            std::vector<size_t> indices(grid.count());
            std::iota(indices.begin(), indices.end(), size_t{0});
            std::for_each(
                std::execution::par,
                indices.begin(),
                indices.end(),
                [&](const size_t idx)
                {
                    const auto rect = grid.rect(idx);
                    T* tile = tiles.data() + idx * grid.tile_elems();
                    for (size_t row = 0; row < tile_height; ++row)
                    {
                        const T* source = rows_data.data() + (rect.y + std::min(row, rect.height - 1)) * width + rect.x;
                        T* destination = tile + row * tile_width;
                        std::copy(source, source + rect.width, destination);
                        std::fill(destination + rect.width, destination + tile_width, source[rect.width - 1]);
                    }
                });
        }

        /// Deinterleave `rows` interleaved scanlines (`nchannels` per pixel, `width` wide) that start at row `row0` of
        /// a band (the band's first row on a tile boundary) straight into each channel's tile-major band buffer, so a
        /// read needs no second, tiled copy of the band. The padding is filled by `pad_tiles` once the band is
        /// complete.
        template<typename T>
        void deinterleave_tiles(
            const std::span<const T> interleaved,
            const size_t nchannels,
            const size_t width,
            const size_t row0,
            const size_t tile_width,
            const size_t tile_height,
            const std::span<T* const> planes)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const size_t tiles_x = (width + tile_width - 1) / tile_width;
            const size_t rows = interleaved.size() / (width * nchannels);
            std::vector<size_t> indices(rows);
            std::iota(indices.begin(), indices.end(), size_t{0});
            std::for_each(
                std::execution::par,
                indices.begin(),
                indices.end(),
                [&](const size_t row)
                {
                    const size_t band_row = row0 + row;
                    const size_t tile_row_base = band_row / tile_height * tiles_x * tile_width * tile_height +
                                                 band_row % tile_height * tile_width;
                    const T* source = interleaved.data() + row * width * nchannels;
                    for (size_t tx = 0; tx < tiles_x; ++tx)
                    {
                        const size_t x0 = tx * tile_width;
                        const size_t run = std::min(tile_width, width - x0);
                        const size_t destination = tile_row_base + tx * tile_width * tile_height;
                        for (size_t channel = 0; channel < nchannels; ++channel)
                        {
                            T* plane = planes[channel] + destination;
                            const T* pixel = source + x0 * nchannels + channel;
                            for (size_t x = 0; x < run; ++x)
                            {
                                plane[x] = pixel[x * nchannels];
                            }
                        }
                    }
                });
        }

        /// Fill the padding of the tile-major band `tiles` (`rows` real rows of a `width`-wide channel) the way
        /// `gather_tiles` does: edge tiles repeat their last column and row outwards.
        template<typename T>
        void pad_tiles(
            const std::span<T> tiles,
            const size_t width,
            const size_t rows,
            const size_t tile_width,
            const size_t tile_height)
        {
            const tile_grid grid{.width = width, .height = rows, .tile_width = tile_width, .tile_height = tile_height};
            for (size_t idx = 0; idx < grid.count(); ++idx)
            {
                const auto rect = grid.rect(idx);
                if (rect.width == tile_width && rect.height == tile_height)
                {
                    continue;
                }
                T* tile = tiles.data() + idx * grid.tile_elems();
                for (size_t row = 0; row < rect.height; ++row)
                {
                    T* line = tile + row * tile_width;
                    std::fill(line + rect.width, line + tile_width, line[rect.width - 1]);
                }
                for (size_t row = rect.height; row < tile_height; ++row)
                {
                    std::copy(
                        tile + (rect.height - 1) * tile_width,
                        tile + rect.height * tile_width,
                        tile + row * tile_width);
                }
            }
        }

        /// Append the chunks of a `width`-wide channel of `size` elements at `data` to `views` (cuda::pitched_span or
        /// cuda::device_pitched_span): the rectangles of its `tile_width` x `tile_height` tiles in chunk order, or with
        /// `tile_width == 0` its runs of `chunk_elems`. The engine cuts and untiles tiles in the copies it makes
        /// anyway.
        template<typename View, typename U>
        void append_chunk_views(
            std::vector<View>& views,
            U* const data,
            const size_t size,
            const size_t width,
            const size_t tile_width,
            const size_t tile_height,
            const size_t chunk_elems)
        {
            if (tile_width == 0)
            {
                for (size_t offset = 0; offset < size; offset += chunk_elems)
                {
                    views.push_back(
                        View{cuda::pitched_span<U>::contiguous(data + offset, std::min(chunk_elems, size - offset))});
                }
                return;
            }
            if (size == 0)
            {
                return;
            }
            const tile_grid grid{
                .width = width,
                .height = size / width,
                .tile_width = tile_width,
                .tile_height = tile_height};
            for (size_t idx = 0; idx < grid.count(); ++idx)
            {
                const auto rect = grid.rect(idx);
                views.push_back(
                    View{cuda::pitched_span<
                        U>{data + rect.y * width + rect.x, rect.width, rect.height, width, tile_width, tile_height}});
            }
        }

        template<typename T>
        class gpu_levels;

        /// The shifts of the levels `mode` stores for a `width` x `height` image: every second power of two (sparse:
        /// 4x, 16x, 64x ...) or every one (full), until the coarsest level fits 256 pixels each way.
        inline std::vector<size_t> level_shifts_for(const size_t width, const size_t height, const enums::levels mode)
        {
            std::vector<size_t> shifts;
            if (mode == enums::levels::none)
            {
                return shifts;
            }
            const auto size = [](const size_t n, const size_t shift) { return n == 0 ? 0 : ((n - 1) >> shift) + 1; };
            size_t top = 0;
            while (std::max(size(width, top), size(height, top)) > 256)
            {
                ++top;
            }
            const size_t step = mode == enums::levels::sparse ? 2 : 1;
            for (size_t shift = step; shift <= top; shift += step)
            {
                shifts.push_back(shift);
            }
            return shifts;
        }

        /// The colour groups among `names`: the R, G, B or X, Y, Z channels (either case) of one layer, i.e. with the
        /// same prefix before the last '.'. Only complete triples, as indices into `names`.
        inline std::vector<std::array<size_t, 3>> colour_groups(std::span<const std::string> names)
        {
            constexpr size_t missing = static_cast<size_t>(-1);
            std::map<std::pair<std::string, size_t>, std::array<size_t, 3>> found;
            for (size_t i = 0; i < names.size(); ++i)
            {
                const auto dot = names[i].rfind('.');
                const std::string prefix = dot == std::string::npos ? std::string{} : names[i].substr(0, dot);
                const std::string suffix = dot == std::string::npos ? names[i] : names[i].substr(dot + 1);
                if (suffix.size() != 1)
                {
                    continue;
                }
                const char letter = static_cast<char>(std::toupper(static_cast<unsigned char>(suffix[0])));
                for (const auto& [set, letters] : {std::pair<size_t, std::string_view>{0, "RGB"}, {1, "XYZ"}})
                {
                    if (const auto member = letters.find(letter); member != std::string_view::npos)
                    {
                        auto [it, inserted] =
                            found.try_emplace({prefix, set}, std::array<size_t, 3>{missing, missing, missing});
                        it->second[member] = i;
                    }
                }
            }
            std::vector<std::array<size_t, 3>> groups;
            for (const auto& [key, members] : found)
            {
                if (std::ranges::find(members, missing) == members.end())
                {
                    groups.push_back(members);
                }
            }
            return groups;
        }

        /// For cross-layer prediction (`params::predict_layers`): per colour group of `names` (see `colour_groups`),
        /// the index of the group it may be predicted from, or -1. Every R, G, B layer but the beauty (the unprefixed
        /// R, G, B) and cryptomatte layers references the beauty; nothing does without a beauty.
        inline std::vector<size_t> layer_references(
            std::span<const std::string> names,
            std::span<const std::array<size_t, 3>> channel_groups)
        {
            constexpr size_t none = static_cast<size_t>(-1);
            const auto is_rgb = [&](const std::array<size_t, 3>& members)
            { return std::toupper(static_cast<unsigned char>(names[members[0]].back())) == 'R'; };
            size_t beauty = none;
            for (size_t g = 0; g < channel_groups.size(); ++g)
            {
                if (is_rgb(channel_groups[g]) && names[channel_groups[g][0]].find('.') == std::string::npos)
                {
                    beauty = g;
                }
            }
            std::vector<size_t> references(channel_groups.size(), none);
            for (size_t g = 0; g < channel_groups.size() && beauty != none; ++g)
            {
                if (g != beauty && is_rgb(channel_groups[g]) &&
                    names[channel_groups[g][0]].find("Cryptomatte") == std::string::npos)
                {
                    references[g] = beauty;
                }
            }
            return references;
        }

        /// The chunk groups of `channel_groups` when channel c's chunk k is input `first_chunk[c] + k` (every channel
        /// of a group has `chunks` chunks). `references` (see `layer_references`, or empty) links each group's chunk k
        /// to its reference group's chunk k.
        inline std::vector<cuda::chunk_group> chunk_groups(
            std::span<const std::array<size_t, 3>> channel_groups,
            std::span<const size_t> first_chunk,
            const size_t chunks,
            std::span<const size_t> references = {})
        {
            std::vector<cuda::chunk_group> groups;
            for (size_t g = 0; g < channel_groups.size(); ++g)
            {
                const auto& channels = channel_groups[g];
                for (size_t k = 0; k < chunks; ++k)
                {
                    groups.push_back(
                        {.chunks = {
                             first_chunk[channels[0]] + k,
                             first_chunk[channels[1]] + k,
                             first_chunk[channels[2]] + k}});
                    if (!references.empty() && references[g] != static_cast<size_t>(-1))
                    {
                        groups.back().reference = references[g] * chunks + k;
                    }
                }
            }
            return groups;
        }

        /// Compress whole channels on the gpu (`resolved.codec` must be a gpu codec): every chunk of every channel goes
        /// through batched nvcomp calls, which small images need to give the gpu enough blocks. The chunks are cut
        /// along whole scanlines (or are the tiles, see `params::tile_width`) and are identical to compressing each
        /// channel on its own.
        ///
        /// \param channels Host (`std::span<const T>`) or device (`cuda::device_span<const T>`) buffers.
        /// \param stream   Device inputs only: read them after the work already enqueued on this stream.
        /// \param levels   If given, every chunk is also reduced into its levels while it is on the device.
        /// \param names    The channel names (or none), for cross-channel prediction (see `params::cross_channel`).
        template<typename T, typename Span>
        std::vector<schunk<T>> compress_gpu(
            const std::span<const Span> channels,
            const size_t width,
            const resolved_params& resolved,
            const std::optional<cudaStream_t> stream = std::nullopt,
            gpu_levels<T>* levels = nullptr,
            const std::span<const std::string> names = {})
        {
            constexpr bool device = !std::is_same_v<Span, std::span<const T>>;
            using view = std::conditional_t<device, cuda::device_pitched_span<const T>, cuda::pitched_span<const T>>;
            const bool tiled = resolved.tile_width != 0;
            const size_t chunk_elems =
                tiled ? resolved.tile_width * resolved.tile_height
                      : util::align_chunk_to_scanlines_bytes<T>(width, resolved.chunk_bytes) / sizeof(T);
            const size_t chunk_aligned = chunk_elems * sizeof(T);

            std::vector<view> pieces;
            std::vector<size_t> first_piece;
            for (const auto& channel : channels)
            {
                first_piece.push_back(pieces.size());
                append_chunk_views(
                    pieces,
                    channel.data(),
                    channel.size(),
                    width,
                    resolved.tile_width,
                    resolved.tile_height,
                    chunk_elems);
            }
            first_piece.push_back(pieces.size());
            std::vector<cuda::chunk_group> groups;
            if (resolved.cross_channel && names.size() == channels.size() && !channels.empty())
            {
                const auto channel_groups = colour_groups(names);
                groups = chunk_groups(
                    channel_groups,
                    first_piece,
                    first_piece[1] - first_piece[0],
                    resolved.predict_layers ? layer_references(names, channel_groups) : std::vector<size_t>{});
            }

            const auto context = cuda::make_compression_context<T>(
                resolved.codec,
                resolved.gpu_device,
                resolved.block_bytes,
                tiled ? resolved.tile_width : width);
            cuda::batch_tap tap;
            if (levels)
            {
                tap = [&](const std::span<const size_t> indices, const std::span<const std::byte* const> device_chunks)
                {
                    std::vector<typename gpu_levels<T>::chunk_ref> refs;
                    for (size_t k = 0; k < indices.size(); ++k)
                    {
                        const size_t idx = indices[k];
                        const size_t channel =
                            static_cast<size_t>(
                                std::upper_bound(first_piece.begin(), first_piece.end(), idx) - first_piece.begin()) -
                            1;
                        T constant{};
                        if constexpr (!device)
                        {
                            if (device_chunks[k] == nullptr)
                            {
                                constant = pieces[idx].data[0];
                            }
                        }
                        refs.push_back({channel, idx - first_piece[channel], device_chunks[k], constant});
                    }
                    levels->reduce(refs);
                };
            }
            std::vector<cuda::compressed_chunk<T>> chunks;
            auto compressor = cuda::make_compressor<T>(resolved.codec);
            std::visit(
                [&](auto& _compressor)
                {
                    if constexpr (device)
                    {
                        chunks = _compressor.compress_batch(
                            std::span<const view>(pieces),
                            context,
                            stream,
                            0,
                            std::nullopt,
                            groups,
                            tap);
                    }
                    else
                    {
                        chunks =
                            _compressor
                                .compress_batch(std::span<const view>(pieces), context, 0, std::nullopt, groups, tap);
                    }
                },
                compressor);

            std::vector<schunk<T>> schunks;
            schunks.reserve(channels.size());
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                schunk<T> result(resolved.block_bytes, chunk_aligned);
                result.resize(first_piece[idx + 1] - first_piece[idx]);
                for (size_t piece = first_piece[idx]; piece < first_piece[idx + 1]; ++piece)
                {
                    result.set_chunk(std::move(chunks[piece]), piece - first_piece[idx]);
                }
                result.validate_chunk_sizes();
                schunks.push_back(std::move(result));
            }
            return schunks;
        }

        /// \brief Sparse levels reduced on the gpu while their image is compressed (see `params::levels`).
        ///
        /// Every chunk is reduced into the 4x, 16x and 64x levels between its upload and the filters (a
        /// cuda::batch_tap, so the pixels never make an extra trip). Chunk origins are multiples of 64, so every pixel
        /// of those levels comes from exactly one chunk: the chunks of a batch, and two lanes at once, write disjoint
        /// pixels and need no ordering. Levels past 64x are reduced from the 64x planes at the end. The result is bit
        /// for bit `channel::build_levels` (the cuda::reduce plugin follows detail::reduce2x).
        ///
        /// ponytail: whole level planes stay on the device until `finish` (6.7% of the image, ~950 MB for Opel
        /// float); flush a sliding window of finished rows if that VRAM ever matters.
        template<typename T>
        class gpu_levels
        {
        public:
            /// A chunk of a batch: its channel, its index in the channel, and its padded pixels on the device (or
            /// nullptr if it is constant, holding `constant` everywhere).
            struct chunk_ref
            {
                size_t channel;
                size_t chunk;
                const std::byte* device;
                T constant;
            };

            /// Whether the gpu can build the levels of this layout: sparse levels of a gpu codec, the reduce plugin,
            /// and chunk origins on multiples of 64 pixels (or a single chunk) each way.
            static bool supported(
                const resolved_params& resolved,
                const size_t width,
                const size_t height,
                const size_t chunk_rows)
            {
                // The plugin's integer mean is unsigned only: signed integer images reduce on the host.
                if (resolved.levels != enums::levels::sparse || !enums::is_gpu_codec(resolved.codec) ||
                    (std::is_integral_v<T> && std::is_signed_v<T>) || !cuda::reduce::instance().available())
                {
                    return false;
                }
                const auto aligned = [](const size_t step, const size_t extent)
                { return step % s_level_rows == 0 || step >= extent; };
                if (resolved.tile_width != 0)
                {
                    return aligned(resolved.tile_width, width) && aligned(resolved.tile_height, height);
                }
                return aligned(chunk_rows, height);
            }

            /// \param chunk_rows Rows per chunk of a band layout (ignored with tiles).
            /// \param methods    The reduction of every channel.
            gpu_levels(
                const size_t width,
                const size_t height,
                const size_t chunk_rows,
                const resolved_params& resolved,
                std::vector<enums::reduction> methods)
                : m_width(width)
                , m_height(height)
                , m_chunk_rows(chunk_rows)
                , m_tile_width(resolved.tile_width)
                , m_tile_height(resolved.tile_height)
                , m_device(resolved.gpu_device)
                , m_methods(std::move(methods))
                , m_shifts(level_shifts_for(width, height, enums::levels::sparse))
            {
                cuda::device_guard guard(m_device);
                m_planes.resize(m_methods.size());
                for (auto& planes : m_planes)
                {
                    for (const size_t shift : m_shifts)
                    {
                        planes.push_back(cuda::make_device_buffer<T>(size(m_width, shift) * size(m_height, shift)));
                    }
                }
            }

            /// The shifts of the levels, ascending.
            [[nodiscard]] const std::vector<size_t>& shifts() const noexcept
            {
                return m_shifts;
            }

            [[nodiscard]] const std::vector<enums::reduction>& methods() const noexcept
            {
                return m_methods;
            }

            /// Reduce chunks of a batch into the levels up to 64x, on the calling thread's stream (a batch_tap's).
            void reduce(const std::span<const chunk_ref> chunks)
            {
                const size_t eager = this->eager_levels();
                // One launch per level (and reduction kind): a level reads the one before it.
                std::vector<std::vector<std::pair<size_t, cuda::abi::reduce_segment>>> levels(eager);
                for (const auto& ref : chunks)
                {
                    const region rect = this->chunk_rect(ref.chunk);
                    T value = ref.constant;
                    for (size_t level = 0; level < eager; ++level)
                    {
                        cuda::abi::reduce_segment segment = this->segment(ref.channel, level, rect);
                        if (ref.device == nullptr)
                        {
                            // A constant chunk never reaches the device: its level pixels are its value reduced on the
                            // host (two box steps per level), written by the same launch.
                            for (size_t step = 0; step < 2 && m_methods[ref.channel] == enums::reduction::box; ++step)
                            {
                                value = box4(value, value, value, value);
                            }
                            segment.src = nullptr;
                            segment.src_pitch = 0;
                            std::memcpy(&segment.src_pitch, &value, sizeof(T));
                        }
                        else if (level == 0)
                        {
                            segment.src = ref.device;
                            segment.src_pitch = m_tile_width != 0 ? m_tile_width : m_width;
                            segment.src_x0 = static_cast<uint32_t>(rect.x);
                            segment.src_y0 = static_cast<uint32_t>(rect.y);
                        }
                        levels[level].emplace_back(ref.channel, segment);
                    }
                }
                for (const auto& level : levels)
                {
                    this->launch(level);
                }
            }

            /// Reduce the levels past 64x and compress every level with `level_params` (runs of scanlines), one
            /// batched call per level across the channels. Returns the schunks [level][channel]; frees the planes.
            std::vector<std::vector<schunk<T>>> finish(const resolved_params& level_params)
            {
                cuda::device_guard guard(m_device);
                const region whole{.x = 0, .y = 0, .width = m_width, .height = m_height};
                for (size_t level = this->eager_levels(); level < m_shifts.size(); ++level)
                {
                    std::vector<std::pair<size_t, cuda::abi::reduce_segment>> segments;
                    for (size_t channel = 0; channel < m_planes.size(); ++channel)
                    {
                        segments.emplace_back(channel, this->segment(channel, level, whole));
                    }
                    this->launch(segments);
                }
                cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                std::vector<std::vector<schunk<T>>> result;
                for (size_t level = 0; level < m_shifts.size(); ++level)
                {
                    std::vector<cuda::device_span<const T>> planes;
                    for (const auto& channel_planes : m_planes)
                    {
                        planes.emplace_back(channel_planes[level].get(), channel_planes[level].size);
                    }
                    result.push_back(
                        compress_gpu<T>(
                            std::span<const cuda::device_span<const T>>(planes),
                            size(m_width, m_shifts[level]),
                            level_params));
                }
                m_planes.clear();
                return result;
            }

        private:
            static constexpr size_t size(const size_t n, const size_t shift) noexcept
            {
                return n == 0 ? 0 : ((n - 1) >> shift) + 1;
            }

            /// The levels the chunks reduce into themselves (up to the 64x level, see s_level_rows).
            [[nodiscard]] size_t eager_levels() const noexcept
            {
                return static_cast<size_t>(std::count_if(
                    m_shifts.begin(),
                    m_shifts.end(),
                    [](const size_t shift) { return (size_t{1} << shift) <= s_level_rows; }));
            }

            /// The pixels of chunk `chunk` in the channel (without the padding of edge tiles).
            [[nodiscard]] region chunk_rect(const size_t chunk) const noexcept
            {
                if (m_tile_width != 0)
                {
                    return tile_grid{
                        .width = m_width,
                        .height = m_height,
                        .tile_width = m_tile_width,
                        .tile_height = m_tile_height}
                        .rect(chunk);
                }
                const size_t y = chunk * m_chunk_rows;
                return {.x = 0, .y = y, .width = m_width, .height = std::min(m_chunk_rows, m_height - y)};
            }

            /// The segment writing the pixels of level `level` of `channel` that `rect` (full resolution) covers,
            /// reading the level before it (the caller swaps in the chunk itself as the source of level 0).
            [[nodiscard]] cuda::abi::reduce_segment segment(
                const size_t channel,
                const size_t level,
                const region& rect) const
            {
                const size_t shift = m_shifts[level];
                const size_t source_shift = shift - 2;
                cuda::abi::reduce_segment segment;
                if (level > 0)
                {
                    segment.src = m_planes[channel][level - 1].get();
                    segment.src_pitch = size(m_width, source_shift);
                }
                segment.src_width = static_cast<uint32_t>(size(m_width, source_shift));
                segment.src_height = static_cast<uint32_t>(size(m_height, source_shift));
                segment.dst = const_cast<T*>(m_planes[channel][level].get());
                segment.dst_pitch = size(m_width, shift);
                segment.x0 = static_cast<uint32_t>(rect.x >> shift);
                segment.y0 = static_cast<uint32_t>(rect.y >> shift);
                segment.width = static_cast<uint32_t>(size(rect.x + rect.width, shift) - (rect.x >> shift));
                segment.height = static_cast<uint32_t>(size(rect.y + rect.height, shift) - (rect.y >> shift));
                return segment;
            }

            /// One reduce launch per reduction kind over (channel, segment) pairs.
            void launch(const std::span<const std::pair<size_t, cuda::abi::reduce_segment>> segments) const
            {
                std::array<std::vector<cuda::abi::reduce_segment>, 2> by_kind;
                for (const auto& [channel, segment] : segments)
                {
                    by_kind[m_methods[channel] == enums::reduction::nearest ? 1 : 0].push_back(segment);
                }
                constexpr auto box =
                    std::is_integral_v<T> ? cuda::abi::reduce_kind::box_uint : cuda::abi::reduce_kind::box_float;
                cuda::reduce::instance().reduce4(by_kind[0], box, sizeof(T));
                cuda::reduce::instance().reduce4(by_kind[1], cuda::abi::reduce_kind::nearest, sizeof(T));
            }

            size_t m_width;
            size_t m_height;
            size_t m_chunk_rows;
            size_t m_tile_width;
            size_t m_tile_height;
            int m_device;
            std::vector<enums::reduction> m_methods;
            std::vector<size_t> m_shifts;
            /// [channel][level] planes, `size(m_width, shift)` elements per row.
            std::vector<std::vector<cuda::cuda_device_buffer<T>>> m_planes;
        };
    } // namespace detail

    template<typename T>
    struct channel
    {
        /// \name Types
        ///@{

        using value_type = T;
        using iterator = channel_iterator<T>;
        using const_iterator = channel_iterator<const T>;
        ///@}

        /// \name Construction
        ///@{

        channel(channel&& other) noexcept
        {
            m_schunk = std::move(other.m_schunk);
            m_siblings = std::move(other.m_siblings);
            m_scratch_pool = std::move(other.m_scratch_pool);
            m_codec = other.m_codec;
            m_compression_level = other.m_compression_level;
            m_num_threads = other.m_num_threads;
            m_width = other.m_width;
            m_height = other.m_height;
            m_tile_width = other.m_tile_width;
            m_tile_height = other.m_tile_height;
            m_levels = std::move(other.m_levels);
            m_level_shifts = std::move(other.m_level_shifts);
            m_reduction = other.m_reduction;
        };

        channel& operator=(channel&& other) noexcept
        {
            if (this != &other)
            {
                m_schunk = std::move(other.m_schunk);
                m_siblings = std::move(other.m_siblings);
                m_scratch_pool = std::move(other.m_scratch_pool);
                m_codec = other.m_codec;
                m_compression_level = other.m_compression_level;
                m_num_threads = other.m_num_threads;
                m_width = other.m_width;
                m_height = other.m_height;
                m_tile_width = other.m_tile_width;
                m_tile_height = other.m_tile_height;
                m_levels = std::move(other.m_levels);
                m_level_shifts = std::move(other.m_level_shifts);
                m_reduction = other.m_reduction;
            }
            return *this;
        };
        channel(const channel&) = delete;
        channel& operator=(const channel&) = delete;

        /// \brief Create an independent, cheap deep copy of this channel.
        ///
        /// The channel's compressed chunk data is copied directly (the underlying schunk stores the
        /// already-compressed bytes), so this is no more expensive than copying those bytes - it does
        /// NOT decompress and recompress. For chunks compressed with a GPU codec the compressed bytes
        /// live in device memory, so the copy is a device-to-device memcpy rather than a host one.
        /// The returned channel shares no mutable state with this one.
        ///
        /// Copy construction is deliberately deleted to avoid accidental copies that *look* free; use
        /// this named method when a copy is actually intended.
        ///
        /// \return A new channel holding an independent copy of this channel's data.
        [[nodiscard]] channel clone() const
        {
            channel copy;
            if (m_schunk)
            {
                copy.m_schunk = std::make_shared<schunk_var<T>>(
                    std::visit([](const auto& schunk_) -> schunk_var<T> { return schunk_.clone(); }, *m_schunk));
            }
            copy.m_scratch_pool = m_scratch_pool;
            copy.m_codec = m_codec;
            copy.m_compression_level = m_compression_level;
            copy.m_num_threads = m_num_threads;
            copy.m_width = m_width;
            copy.m_height = m_height;
            copy.m_tile_width = m_tile_width;
            copy.m_tile_height = m_tile_height;
            for (const auto& level : m_levels)
            {
                copy.m_levels.push_back(level.clone());
            }
            copy.m_level_shifts = m_level_shifts;
            copy.m_reduction = m_reduction;
            return copy;
        }


        /// Default ctor, ensures the schunk and compression/decompression contexts are always initialized
        /// into valid states. This will not generate a valid channel however, and the ctor taking data or the static
        /// functions `zeros` and `full` are preferred.
        channel()
        {
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_schunk = std::make_shared<schunk_var<T>>(
                detail::lazy_schunk<T>(0, 1, s_default_block_bytes, s_default_chunk_bytes));
        };

        /// Initialize the channel with the given data.
        ///
        /// \param data The span of input data to be compressed.
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression How to compress; the codec defaults to `lz4`.
        ///
        /// \throws std::invalid_argument on a size mismatch or invalid `compression` parameters.
        channel(const std::span<const T> data, const size_t width, const size_t height, const params& compression = {})
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (data.size() != width * height)
            {
                throw std::invalid_argument(
                    std::format(
                        "Invalid channel data passed. Expected its size to match up to width * height ({} * {}) which "
                        "would be {:L}."
                        " Instead received {:L}",
                        width,
                        height,
                        width * height,
                        data.size()));
            }
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4,
                detail::layout_hint{width, height, 1, sizeof(T)});
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_width = width;
            m_height = height;
            m_tile_width = resolved.tile_width;
            m_tile_height = resolved.tile_height;
            m_codec = resolved.codec;
            m_compression_level = resolved.level;
            m_num_threads = std::thread::hardware_concurrency() / 2;
            this->compress_host(data, resolved);
        }


        /// \brief Compress a channel straight from device (gpu) memory, e.g. a render or kernel output.
        ///
        /// With a gpu codec the data never leaves the device (see compressor::compress_batch for the device
        /// inputs); with a cpu codec it is downloaded and compressed on the host.
        ///
        /// \param data        Device buffer of width * height elements; only read.
        /// \param width       The width of the image channel.
        /// \param height      The height of the image channel.
        /// \param compression How to compress; the codec defaults to `lz4_gpu`.
        /// \param stream      If given, `data` is read only after the work already enqueued on this stream.
        ///
        /// \throws std::invalid_argument if `data` has the wrong size or is not device memory, or on invalid
        ///         `compression` parameters.
        channel(
            const cuda::device_span<const T> data,
            const size_t width,
            const size_t height,
            const params& compression = {},
            std::optional<cudaStream_t> stream = std::nullopt)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda::validate_device_span(data, width * height, "compressed::channel");
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4_gpu,
                detail::layout_hint{width, height, 1, sizeof(T)});
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_width = width;
            m_height = height;
            m_tile_width = resolved.tile_width;
            m_tile_height = resolved.tile_height;
            m_codec = resolved.codec;
            m_compression_level = resolved.level;
            m_num_threads = std::thread::hardware_concurrency() / 2;

            if (enums::is_gpu_codec(m_codec))
            {
                auto schunks = detail::compress_gpu<T>(
                    std::span<const cuda::device_span<const T>>(&data, 1),
                    m_width,
                    resolved,
                    stream);
                m_schunk = std::make_shared<schunk_var<T>>(std::move(schunks.front()));
                return;
            }

            // A cpu codec: download, then compress on the host exactly like the host constructor.
            util::default_init_vector<T> host(data.size());
            const cudaStream_t copy_stream = stream.value_or(cudaStreamPerThread);
            cuda::cuda_api::instance()
                .memcpy_async(host.data(), data.data(), data.size_bytes(), cudaMemcpyDeviceToHost, copy_stream);
            cuda::cuda_api::instance().stream_synchronize(copy_stream);
            this->compress_host(std::span<const T>(host.data(), host.size()), resolved);
        }

        /// Initialize the channel with an already compressed super-chunk.
        ///
        /// \param schunk The initialized super-chunk.
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression The codec and level the super-chunk was compressed with, and its tile size if its chunks
        ///                    are tiles; its block and chunk sizes are the super-chunk's own.
        ///
        /// \throws std::invalid_argument if the super-chunk does not hold width * height elements (with tiles: every
        ///         tile, padding included).
        channel(schunk_var<T> schunk, const size_t width, const size_t height, const params& compression = {})
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto resolved = detail::resolve_params(compression, enums::codec::lz4);
            m_scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();
            m_codec = resolved.codec;
            m_compression_level = resolved.level;
            m_tile_width = resolved.tile_width;
            m_tile_height = resolved.tile_height;

            const auto [stored, chunk_size] = std::visit(
                [](const auto& schunk_) { return std::pair{schunk_.size(), schunk_.chunk_bytes()}; },
                schunk);
            const size_t expected =
                m_tile_width ? this->tiles(width, height).count() * m_tile_width * m_tile_height : width * height;
            if (stored != expected || (m_tile_width && chunk_size != m_tile_width * m_tile_height * sizeof(T)))
            {
                throw std::invalid_argument(
                    std::format(
                        "Invalid schunk passed to compressed::channel constructor. Expected a size of {:L}{} but "
                        "instead"
                        " got {:L} in chunks of {:L} bytes",
                        expected,
                        m_tile_width ? std::format(" in chunks of {} x {} tiles", m_tile_width, m_tile_height) : "",
                        stored,
                        chunk_size));
            }

            m_schunk = std::make_shared<schunk_var<T>>(std::move(schunk));
            m_num_threads = std::thread::hardware_concurrency() / 2;
            m_width = width;
            m_height = height;
        }
        /// Create a channel filled with zeros.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed
        /// buffer if set with something like `set_chunk`. This is especially memory efficient and should be the
        /// preferred way when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte
        /// loading).
        ///
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param compression How chunks set later are compressed; the codec defaults to `lz4`.
        /// \return A channel instance with all values initialized to zero.
        static channel zeros(const size_t width, const size_t height, const params& compression = {})
        {
            return channel<T>::full(width, height, static_cast<T>(0), compression);
        }

        /// Create a zero-initialized channel with the same shape and compression parameters as another channel.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed
        /// buffer if set with something like `set_chunk`. This is especially memory efficient and should be the
        /// preferred way when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte
        /// loading).
        ///
        /// \param other The reference channel from which to copy shape and compression settings.
        /// \return A new channel instance with the same dimensions and compression settings as \p other, filled with
        /// zeros.
        static channel zeros_like(const channel& other)
        {
            return channel<T>::full_like(other, static_cast<T>(0));
        }

        /// Create a channel filled with a specific value.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed
        /// buffer if set with something like `set_chunk`. This is especially memory efficient and should be the
        /// preferred way when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte
        /// loading).
        ///
        /// \param width The width of the image channel.
        /// \param height The height of the image channel.
        /// \param fill_value The value to fill the channel with.
        /// \param compression How chunks set later are compressed; the codec defaults to `lz4`.
        /// \return A channel instance with all values initialized to \p fill_value.
        static channel full(const size_t width, const size_t height, const T fill_value, const params& compression = {})
        {
            // Lazy chunks hold no compressed data yet, so they can take the fallback codec without a gpu.
            const auto resolved = detail::resolve_params(
                compression,
                enums::codec::lz4,
                detail::layout_hint{width, height, 1, sizeof(T)});
            if (resolved.tile_width != 0)
            {
                const detail::tile_grid grid{
                    .width = width,
                    .height = height,
                    .tile_width = resolved.tile_width,
                    .tile_height = resolved.tile_height};
                auto schunk = detail::lazy_schunk<T>(
                    fill_value,
                    grid.count() * grid.tile_elems(),
                    resolved.block_bytes,
                    grid.tile_elems() * sizeof(T));
                return channel(std::move(schunk), width, height, resolved.as_params());
            }
            const size_t chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(width, resolved.chunk_bytes);
            auto schunk = detail::lazy_schunk<T>(fill_value, width * height, resolved.block_bytes, chunk_size_aligned);
            return channel(std::move(schunk), width, height, resolved.as_params());
        }


        /// Create a channel filled with a specific value and the same shape and compression settings as another
        /// channel.
        ///
        /// Generates a lazy-channel which only stores a single value T per-chunk, only setting this to a compressed
        /// buffer if set with something like `set_chunk`. This is especially memory efficient and should be the
        /// preferred way when wanting to generate an empty channel only filling out some parts (i.e. sparse cryptomatte
        /// loading).
        ///
        /// \param other The reference channel from which to copy shape and compression settings.
        /// \param fill_value The value to fill the channel with.
        /// \return A new channel instance filled with \p fill_value and the same dimensions and compression settings as
        /// \p other.
        static channel full_like(const channel& other, T fill_value)
        {
            return channel<T>::full(
                other.width(),
                other.height(),
                fill_value,
                {.codec = other.codec(),
                 .level = other.level(),
                 .block_bytes = other.block_bytes(),
                 .chunk_bytes = other.chunk_bytes(),
                 .tile_width = other.tile_width(),
                 .tile_height = other.tile_height()});
        }
        ///@}

        /// \name Iteration
        ///@{

        /// Returns an iterator to the first decompressed chunk.
        ///
        /// Dereferencing it marks that chunk as modified, so it is compressed back once the iteration moves past it.
        /// To only read, iterate a const channel (`std::as_const(channel)`, `cbegin()`), which compresses nothing back.
        ///
        /// The iterator does not allocate on construction. Its internal buffers and compression/decompression
        /// context are initialized lazily when the first chunk is dereferenced.
        iterator begin()
        {
            return this->make_iterator<iterator>(false);
        }

        /// Returns an iterator past the last decompressed chunk.
        iterator end()
        {
            return this->make_iterator<iterator>(true);
        }

        /// Returns a read-only iterator to the first decompressed chunk; reading through it compresses nothing back.
        const_iterator begin() const
        {
            return this->make_iterator<const_iterator>(false);
        }

        /// Returns a read-only iterator past the last decompressed chunk.
        const_iterator end() const
        {
            return this->make_iterator<const_iterator>(true);
        }

        /// Returns a read-only iterator to the first decompressed chunk, see `begin() const`.
        const_iterator cbegin() const
        {
            return this->begin();
        }

        /// Returns a read-only iterator past the last decompressed chunk.
        const_iterator cend() const
        {
            return this->end();
        }
        ///@}

        /// \name Performance tuning
        ///@{

        /// Update the number of threads used internally by c-blosc2 for compression and decompression. Only valid for
        /// CPU compression/decompression
        ///
        /// \param nthreads The number of threads to use for compression and decompression.
        void update_nthreads(size_t nthreads)
        {
            m_num_threads = nthreads;
        }
        ///@}

        /// \name Channel properties
        ///@{

        /// The channel width.
        ///
        /// \return The width of the channel.
        size_t width() const noexcept
        {
            return m_width;
        }

        /// The channel height.
        ///
        /// \return The height of the channel.
        size_t height() const noexcept
        {
            return m_height;
        }

        /// Retrieve the compression codec used.
        ///
        /// \return The compression codec.
        enums::codec codec() const noexcept
        {
            return m_codec;
        }

        /// Retrieve the compression level used.
        ///
        /// \return The compression level (typically from 1-9).
        uint8_t level() const noexcept
        {
            return m_compression_level;
        }
        ///@}

        /// \name Size and layout
        ///@{

        /// Retrieve the compressed data size.
        ///
        /// \return The size of the compressed data in bytes.
        size_t compressed_bytes() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Channel instance is not properly initialized, unable to get decompressed data");
            }

            if (std::holds_alternative<detail::schunk<T>>(*m_schunk))
            {
                return std::get<detail::schunk<T>>(*m_schunk).csize();
            }
            else if (std::holds_alternative<detail::lazy_schunk<T>>(*m_schunk))
            {
                return std::get<detail::lazy_schunk<T>>(*m_schunk).csize();
            }
            return {};
        }

        /// Retrieve the uncompressed data size.
        ///
        /// \return The size of the uncompressed data in bytes.
        size_t uncompressed_bytes() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Channel instance is not properly initialized, unable to get decompressed data");
            }

            // Not the stored size: tiles at the edges hold padding.
            return m_width * m_height * sizeof(T);
        }

        /// Retrieve the total number of chunks the channel stores.
        ///
        /// \return The number of chunks.
        size_t num_chunks() const
        {
            assert(m_schunk != nullptr);

            return std::visit([](const auto& schunk_) { return schunk_.num_chunks(); }, *m_schunk);
        }

        /// \brief Retrieve the block size (in bytes) of the channel
        ///
        /// The internal blosc2 implementation reserves changing this value on compression so it may be possible
        /// that this is not the value you initially set.
        ///
        /// \return The block size (in bytes).
        size_t block_bytes() const
        {
            assert(m_schunk != nullptr);
            return std::visit([&](auto& schunk) { return schunk.max_block_size(); }, *m_schunk);
        }

        /// \brief Retrieve the chunk size (in bytes) of the channel
        ///
        /// This will be all of the chunk sizes except for the last chunk. The last chunk may be smaller so to
        /// accurately capture it you should use the override with a size_t
        ///
        /// \return The chunk size (in bytes).
        size_t chunk_bytes() const noexcept
        {
            assert(m_schunk != nullptr);
            return std::visit([&](auto& schunk) { return schunk.chunk_bytes(); }, *m_schunk);
        }

        /// \brief Retrieve the number of elements stored in each chunk of the channel.
        ///
        /// \return The chunk size expressed in elements of `T` rather than in bytes.
        size_t chunk_elems() const
        {
            auto chunk_size = this->chunk_bytes();
            assert(chunk_size % sizeof(T) == 0);
            return chunk_size / sizeof(T);
        }

        /// \brief Retrieve the chunk size (in bytes) of the channel at the given chunk index.
        ///
        /// \return The chunk size (in bytes) at index `chunk_index`.
        ///
        /// \throws std::out_of_range if the chunk index is invalid
        size_t chunk_bytes(size_t chunk_index) const
        {
            assert(m_schunk != nullptr);
            return std::visit([&](auto& schunk) { return schunk.chunk_bytes(chunk_index); }, *m_schunk);
        }

        /// \brief Retrieve the number of elements stored in the chunk at the given chunk index.
        ///
        /// \return The number of elements of `T` held by the chunk at `chunk_index`.
        ///
        /// \throws std::out_of_range if the chunk index is invalid
        size_t chunk_elems(size_t chunk_index) const
        {
            auto chunk_size = this->chunk_bytes(chunk_index);
            assert(chunk_size % sizeof(T) == 0);
            return chunk_size / sizeof(T);
        }

        /// \brief Whether the chunks are tiles (see `params::tile_width`) rather than runs of whole scanlines.
        ///
        /// With tiles, chunk `i` is the `tile_width()` x `tile_height()` tile in tile column
        /// `i % ceil(width / tile_width)` and tile row `i / ceil(width / tile_width)`, its pixels row by row. Tiles at
        /// the right and bottom edges are padded to the full size; whatever the padding holds is never returned.
        bool tiled() const noexcept
        {
            return m_tile_width != 0;
        }

        /// The width of a tile in pixels, 0 if the chunks are runs of whole scanlines.
        size_t tile_width() const noexcept
        {
            return m_tile_width;
        }

        /// The height of a tile in pixels, 0 if the chunks are runs of whole scanlines.
        size_t tile_height() const noexcept
        {
            return m_tile_height;
        }
        ///@}


        /// \name Data access
        ///@{

        /// Retrieves and decompresses a chunk of data into the provided buffer.
        ///
        /// This function retrieves the chunk at the given index from the internal `schunk`,
        /// decompresses it using the current decompression context, and stores the result in `buffer`.
        ///
        /// \param chunk_idx The index of the chunk to retrieve.
        /// \param buffer A span representing the destination buffer to store the decompressed data.
        ///               Must be large enough to hold one chunk of decompressed data.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        void get_chunk(size_t chunk_idx, std::span<T> buffer) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data");
            }

            this->decode_chunk(chunk_idx, buffer, this->decompression_threads());
        }

        /// Compresses and sets a chunk of data from the provided buffer at the specified index.
        ///
        /// This function compresses the data in the provided buffer using the current compression
        /// context and writes it into the internal `schunk` at the given index.
        ///
        /// \param chunk_idx The index of the chunk to overwrite or set with the compressed data.
        /// \param buffer A span representing the source data to be compressed and stored.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        void set_chunk(size_t chunk_idx, std::span<const T> buffer)
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to set data");
            }

            std::visit(
                [&](auto& schunk)
                {
                    if (buffer.size() != schunk.chunk_elements(chunk_idx))
                    {
                        throw std::invalid_argument(
                            std::format(
                                "Invalid chunk passed to `set_chunk`. Expected this to contain exactly {} elements."
                                " Instead it holds {}. This is likely due to having not correctly checked the number"
                                " of elements.",
                                schunk.chunk_elements(chunk_idx),
                                buffer.size()));
                    }

                    if (enums::is_gpu_codec(m_codec))
                    {
                        auto compression_context = detail::create_compression_context<T>(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_bytes(),
                            cuda::current_device(),
                            this->row_width());
                        if (!m_siblings.empty())
                        {
                            detail::store_gpu_chunks<T>(
                                *m_schunk,
                                m_siblings,
                                std::span<const size_t>(&chunk_idx, 1),
                                std::span<const std::span<const T>>(&buffer, 1),
                                std::get<gpu_compression_context>(compression_context).ctx,
                                m_codec);
                            return;
                        }

                        schunk.set_chunk(std::get<gpu_compression_context>(compression_context).ctx, buffer, chunk_idx);
                    }
                    else
                    {
                        auto compression_context = detail::create_compression_context<T>(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_bytes(),
                            0,
                            this->row_width());

                        schunk.set_chunk(
                            std::get<cpu_compression_context>(compression_context).compression_ctx,
                            buffer,
                            chunk_idx);
                    }
                },
                *m_schunk);
        }

        /// \brief Decompress the whole channel straight into device (gpu) memory.
        ///
        /// Gpu-compressed chunks are decompressed on the device and never touch the host; cpu-compressed (and lazy)
        /// channels are decompressed on the host and uploaded.
        ///
        /// \param output Device buffer of exactly width * height elements.
        /// \param stream If given, the call is asynchronous: ordered after the work already enqueued on this stream,
        ///               and work enqueued on it afterwards sees the result. Without it the call returns once the
        ///               output is ready. Per-block status checks only happen in the synchronous form.
        ///
        /// \throws std::invalid_argument if `output` has the wrong size or is not device memory.
        void get_decompressed(cuda::device_span<T> output, std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            cuda::validate_device_span(output, m_width * m_height, "compressed::channel::get_decompressed");
            if (std::vector<const cuda::compressed_chunk<T>*> chunks; this->gpu_chunks(chunks))
            {
                std::vector<cuda::device_pitched_span<T>> outputs;
                this->append_chunk_views(outputs, output.data());
                auto compressor = cuda::make_compressor<T>(m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const cuda::device_pitched_span<T>>(outputs),
                            stream);
                    },
                    compressor);
                return;
            }
            if (this->tiled())
            {
                // Cpu or lazy tiles: decoded on the host by the region path, then uploaded.
                const channel* self = this;
                channel::read_region(
                    std::span<const channel* const>(&self, 1),
                    region{.width = m_width, .height = m_height},
                    std::span<const cuda::device_span<T>>(&output, 1),
                    stream);
                return;
            }

            const auto host = this->get_decompressed();
            const cudaStream_t copy_stream = stream.value_or(cudaStreamPerThread);
            // A pageable upload returns once the data is staged, so `host` may go out of scope right after.
            cuda::cuda_api::instance()
                .memcpy_async(output.data(), host.data(), output.size_bytes(), cudaMemcpyHostToDevice, copy_stream);
            if (!stream)
            {
                cuda::cuda_api::instance().stream_synchronize(copy_stream);
            }
        }

        /// \brief Decompress the whole channel into host memory owned by the caller.
        ///
        /// Gpu-compressed chunks are decompressed in batched calls; cpu-compressed chunks in parallel, one task per
        /// chunk. Nothing is written to `output` before its chunk is decoded, so an uninitialized (e.g. numpy.empty)
        /// buffer is first touched by the decoder, and a reused buffer costs no page faults at all.
        ///
        /// \param output Host buffer of exactly width * height elements.
        ///
        /// \throws std::invalid_argument if `output` has the wrong size.
        void get_decompressed(std::span<T> output) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->decompress_into(output, false);
        }

        /// \brief Decompress the whole channel into a new vector.
        ///
        /// \note The vector is value-initialized (zero-filled) before decoding; to skip that, pass your own buffer to
        ///       the span overload.
        ///
        /// \throws std::runtime_error if the internal `schunk` pointer is not initialized.
        ///
        /// \return A vector containing the decompressed data.
        std::vector<T> get_decompressed() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data");
            }

            if (this->tiled() || std::holds_alternative<detail::schunk<T>>(*m_schunk))
            {
                std::vector<T> result(m_width * m_height);
                this->decompress_into(std::span<T>(result), true);
                return result;
            }

            return std::visit(
                [&](const auto& schunk)
                {
                    // Both contexts: the lazy chunks of a gpu channel are cpu chunks.
                    auto& cpu_context = thread_decompression_context(this->decompression_threads());
                    if (enums::is_gpu_codec(m_codec))
                    {
                        auto compression_context = detail::create_compression_context<T>(
                            m_codec,
                            m_num_threads,
                            m_compression_level,
                            this->block_bytes(),
                            cuda::current_device(),
                            this->row_width());
                        return schunk.to_uncompressed(
                            cpu_context,
                            std::get<gpu_compression_context>(compression_context));
                    }
                    return schunk.to_uncompressed(cpu_context);
                },
                *m_schunk);
        }

        /// \brief Decompress a region of the channel into host memory owned by the caller.
        ///
        /// Only the chunks the region overlaps are decompressed (gpu chunks in batched calls and cropped on the
        /// device, cpu chunks in parallel, partially when the region touches little of a chunk), and only the
        /// region's pixels are written, row by row: `output` holds the region's rows one after another, `area.width`
        /// pixels each. Peak extra memory is bounded (a window of chunks at a time) however large the region is.
        ///
        /// \param area   The region to decompress; it must lie inside the channel. An empty region writes nothing.
        /// \param output Host buffer of exactly area.width * area.height elements.
        ///
        /// \throws std::out_of_range if the region exceeds the channel.
        /// \throws std::invalid_argument if `output` has the wrong size.
        void get_decompressed(const region& area, std::span<T> output) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_region(area, output.size(), "compressed::channel::get_decompressed");
            if (area.width == m_width && area.height == m_height)
            {
                this->get_decompressed(output);
                return;
            }
            const channel* self = this;
            channel::read_region(
                std::span<const channel* const>(&self, 1),
                area,
                std::span<const std::span<T>>(&output, 1),
                std::nullopt);
        }

        /// \brief Decompress a region of the channel straight into device (gpu) memory.
        ///
        /// Gpu-compressed chunks are decompressed on the device and never touch the host; cpu-compressed (and lazy)
        /// channels are decompressed on the host and uploaded. See the host overload for the layout of `output`.
        ///
        /// \param area   The region to decompress; it must lie inside the channel.
        /// \param output Device buffer of exactly area.width * area.height elements.
        /// \param stream If given, the call is asynchronous: ordered after the work already enqueued on this stream,
        ///               and work enqueued on it afterwards sees the result. Without it the call returns once the
        ///               output is ready.
        ///
        /// \throws std::out_of_range if the region exceeds the channel.
        /// \throws std::invalid_argument if `output` has the wrong size or is not device memory.
        void get_decompressed(
            const region& area,
            cuda::device_span<T> output,
            std::optional<cudaStream_t> stream = std::nullopt) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_region(area, output.size(), "compressed::channel::get_decompressed");
            cuda::validate_device_span(output, area.size(), "compressed::channel::get_decompressed");
            if (area.width == m_width && area.height == m_height)
            {
                this->get_decompressed(output, stream);
                return;
            }
            const channel* self = this;
            channel::read_region(
                std::span<const channel* const>(&self, 1),
                area,
                std::span<const cuda::device_span<T>>(&output, 1),
                stream);
        }

        /// \brief Decompress a region of the channel into a new vector, see the span overload.
        ///
        /// \throws std::out_of_range if the region exceeds the channel.
        std::vector<T> get_decompressed(const region& area) const
        {
            this->validate_region(area, area.size(), "compressed::channel::get_decompressed");
            std::vector<T> result(area.size());
            this->get_decompressed(area, std::span<T>(result));
            return result;
        }
        ///@}

        /// \name Levels (derived, downsampled copies for fast reads at power-of-two scales)
        ///@{

        /// ceil(n / 2^shift): the size of a dimension of n pixels at level `shift` (OpenEXR ROUND_UP).
        static constexpr size_t level_size(const size_t n, const size_t shift) noexcept
        {
            return n == 0 ? 0 : ((n - 1) >> shift) + 1;
        }

        /// The pixels of level `shift` that a region of the full-resolution channel covers (rounded outwards).
        region scaled_region(const region& area, const size_t shift) const noexcept
        {
            const size_t x0 = area.x >> shift;
            const size_t y0 = area.y >> shift;
            const size_t x1 = area.width == 0 ? x0 : level_size(area.x + area.width, shift);
            const size_t y1 = area.height == 0 ? y0 : level_size(area.y + area.height, shift);
            return region{.x = x0, .y = y0, .width = x1 - x0, .height = y1 - y0};
        }

        /// \brief Store downsampled levels of this channel at the given shifts (level k is 2^k times smaller).
        ///
        /// Derived data: the channel's own chunks are not touched. Each level is k successive 2x2 steps of
        /// `method` (see detail::reduce2x), so a read at any scale returns the same bits whether its level is stored
        /// or reduced on the fly from a finer one. The levels are compressed like the channel.
        ///
        /// \param shifts Ascending, each > 0; empty drops the levels (reads at a scale then reduce on the fly).
        /// \param method How a 2x2 block becomes one pixel.
        void build_levels(const std::span<const size_t> shifts, const enums::reduction method)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto gathered = this->reduce_levels(shifts, method);
            m_levels.clear();
            m_level_shifts.assign(shifts.begin(), shifts.end());
            m_reduction = method;
            for (size_t idx = 0; idx < shifts.size(); ++idx)
            {
                m_levels.emplace_back(
                    std::span<const T>(gathered[idx]),
                    level_size(m_width, shifts[idx]),
                    level_size(m_height, shifts[idx]),
                    this->compression_params());
                util::default_init_vector<T>().swap(gathered[idx]);
            }
        }

        /// \brief The uncompressed levels build_levels stores, one buffer per shift (for batching their compression).
        ///
        /// Decodes the channel in bands of whole 2^top rows (about detail::s_level_band_bytes each), so every band
        /// reduces exactly like the full image would.
        ///
        /// ponytail: each level is gathered whole (1/16 of the channel at shift 2); feed it chunk by chunk (set_chunk
        /// on a lazy channel) if that peak ever matters.
        std::vector<util::default_init_vector<T>> reduce_levels(
            const std::span<const size_t> shifts,
            const enums::reduction method) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            std::vector<util::default_init_vector<T>> gathered(shifts.size());
            if (shifts.empty())
            {
                return gathered;
            }
            const size_t align = size_t{1} << shifts.back();
            const size_t band_rows =
                std::max(align, detail::s_level_band_bytes / (m_width * sizeof(T)) / align * align);
            for (size_t idx = 0; idx < shifts.size(); ++idx)
            {
                gathered[idx].reserve(level_size(m_width, shifts[idx]) * level_size(m_height, shifts[idx]));
            }
            // The band buffer is never swapped with the cascade's two buffers, so all three keep their capacity
            // across bands (fresh pages per band cost more than the reduce itself).
            util::default_init_vector<T> band(band_rows * m_width);
            util::default_init_vector<T> current(level_size(band_rows, 1) * level_size(m_width, 1));
            util::default_init_vector<T> next(current.size());
            for (size_t y = 0; y < m_height; y += band_rows)
            {
                const size_t rows = std::min(band_rows, m_height - y);
                const std::span<T> band_pixels(band.data(), rows * m_width);
                this->get_decompressed(region{.x = 0, .y = y, .width = m_width, .height = rows}, band_pixels);
                std::span<const T> source = band_pixels;
                size_t width = m_width;
                size_t height = rows;
                size_t level_idx = 0;
                for (size_t shift = 1; shift <= shifts.back(); ++shift)
                {
                    const std::span<T> destination(current.data(), level_size(width, 1) * level_size(height, 1));
                    reduce2x_parallel(source, width, height, destination, method);
                    width = level_size(width, 1);
                    height = level_size(height, 1);
                    source = destination;
                    std::swap(current, next);
                    if (shift == shifts[level_idx])
                    {
                        gathered[level_idx].insert(gathered[level_idx].end(), source.begin(), source.end());
                        ++level_idx;
                    }
                }
            }
            return gathered;
        }

        /// This channel's compression settings for its levels: its codec, level, block and chunk size, always as runs
        /// of whole scanlines (levels are small and read through the region planner either way).
        params compression_params() const
        {
            return {
                .codec = m_codec,
                .level = m_compression_level,
                .block_bytes = this->block_bytes(),
                .chunk_bytes = this->chunk_bytes(),
                .tile_width = 0,
                .tile_height = 0};
        }

        /// The shifts of the stored levels, ascending.
        std::span<const size_t> level_shifts() const noexcept
        {
            return m_level_shifts;
        }

        /// The stored levels, in the order of level_shifts().
        std::span<const channel> levels() const noexcept
        {
            return m_levels;
        }

        /// How levels are (or would be) reduced.
        enums::reduction reduction() const noexcept
        {
            return m_reduction;
        }

        /// \brief Decompress a region at 1/2^shift of the full resolution into host memory owned by the caller.
        ///
        /// `area` is in full-resolution pixels; the output holds scaled_region(area, shift), row by row. It is read
        /// from the finest stored level at or below `shift` and reduced the rest of the way on the fly.
        ///
        /// \throws std::out_of_range if the region exceeds the channel.
        /// \throws std::invalid_argument if `output` is not scaled_region(area, shift).size() elements.
        void get_decompressed(const region& area, const size_t shift, std::span<T> output) const
        {
            _COMPRESSED_PROFILE_FUNCTION();
            this->validate_region(area, area.size(), "compressed::channel::get_decompressed");
            const region scaled = this->scaled_region(area, shift);
            if (output.size() != scaled.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "compressed::channel::get_decompressed: expected {} elements for the scaled region, got {}.",
                        scaled.size(),
                        output.size()));
            }
            if (scaled.size() == 0)
            {
                return;
            }
            const channel* source = this;
            size_t source_shift = 0;
            for (size_t idx = 0; idx < m_levels.size() && m_level_shifts[idx] <= shift; ++idx)
            {
                source = &m_levels[idx];
                source_shift = m_level_shifts[idx];
            }
            const size_t steps = shift - source_shift;
            if (steps == 0)
            {
                source->get_decompressed(scaled, output);
                return;
            }
            // ponytail: the whole source region is decoded at once (the full channel for a full read at an unstored
            // scale with no levels); band it like build_levels if on-the-fly reads of huge regions matter.
            const size_t x0 = scaled.x << steps;
            const size_t y0 = scaled.y << steps;
            const region source_area{
                .x = x0,
                .y = y0,
                .width = std::min((scaled.x + scaled.width) << steps, source->width()) - x0,
                .height = std::min((scaled.y + scaled.height) << steps, source->height()) - y0};
            util::default_init_vector<T> current(source_area.size());
            util::default_init_vector<T> next;
            source->get_decompressed(source_area, std::span<T>(current));
            size_t width = source_area.width;
            size_t height = source_area.height;
            for (size_t step = 0; step < steps; ++step)
            {
                std::span<T> destination = output;
                if (step + 1 < steps)
                {
                    next.resize(level_size(width, 1) * level_size(height, 1));
                    destination = next;
                }
                reduce2x_parallel(current, width, height, destination, m_reduction);
                width = level_size(width, 1);
                height = level_size(height, 1);
                std::swap(current, next);
            }
        }
        ///@}


        /// \name Advanced
        ///@{

        /// \brief The compressed storage of this channel: the regular or lazy super-chunk holding its chunks.
        ///
        /// Read-only, for diagnostics and tests (e.g. checking that a move hands over the compressed buffers instead
        /// of copying them).
        ///
        /// \throws std::runtime_error if the channel holds no storage (a moved-from channel).
        const schunk_var<T>& storage() const
        {
            if (!m_schunk)
            {
                throw std::runtime_error("Internal Error: Channel instance is not properly initialized.");
            }
            return *m_schunk;
        }
        ///@}

    private:
        friend struct image<T>;

        /// An iterator (mutable or read-only) at the first chunk, or past the last one if `at_end`.
        template<typename Iterator>
        Iterator make_iterator(const bool at_end) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Unable to create a channel iterator as m_schunk is uninitialized.");
            }
            return Iterator(
                m_schunk,
                at_end ? this->num_chunks() : 0,
                this->num_chunks(),
                m_width,
                m_height,
                m_codec,
                m_compression_level,
                m_num_threads,
                this->block_bytes(),
                this->chunk_bytes(),
                m_tile_width,
                m_tile_height,
                m_siblings);
        }

        /// \brief The span overload of get_decompressed. `outputs_zeroed`: `output` already holds zero bytes (the
        /// vector API's value-initialized vector), so constant chunks of zero bits are not written again.
        /// image routes its own vector API through it.
        void decompress_into(std::span<T> output, const bool outputs_zeroed) const
        {
            if (!m_schunk)
            {
                throw std::runtime_error(
                    "Internal Error: Channel instance is not properly initialized, unable to get decompressed data");
            }
            if (output.size() != m_width * m_height)
            {
                throw std::invalid_argument(
                    std::format(
                        "compressed::channel::get_decompressed: expected {} elements, got {}",
                        m_width * m_height,
                        output.size()));
            }
            if (std::vector<const cuda::compressed_chunk<T>*> chunks; this->gpu_chunks(chunks))
            {
                // Tiles are put back into the scanlines in the engine's download copy.
                std::vector<cuda::pitched_span<T>> outputs;
                this->append_chunk_views(outputs, output.data());
                auto compressor = cuda::make_compressor<T>(m_codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        _compressor.decompress_batch(
                            std::span<const cuda::compressed_chunk<T>* const>(chunks),
                            std::span<const cuda::pitched_span<T>>(outputs),
                            outputs_zeroed);
                    },
                    compressor);
                return;
            }
            if (this->tiled())
            {
                // Cpu or lazy tiles: the region path decodes every tile and copies its rectangle out.
                const channel* self = this;
                channel::read_region(
                    std::span<const channel* const>(&self, 1),
                    region{.width = m_width, .height = m_height},
                    std::span<const std::span<T>>(&output, 1),
                    std::nullopt);
                return;
            }

            if (this->is_regular_cpu())
            {
                const auto tasks = this->cpu_chunk_tasks(output);
                // Few chunks: each keeps its multi-threaded blosc2 decompression; many: one thread per chunk.
                const size_t nthreads =
                    tasks.size() >= std::thread::hardware_concurrency() ? size_t{1} : this->decompression_threads();
                std::for_each(
                    std::execution::par,
                    tasks.begin(),
                    tasks.end(),
                    [&](const auto& task) { this->decompress_cpu_chunk(task.second, task.first, nthreads); });
                return;
            }

            // Lazy channels fill their constant chunks themselves; rare, not worth a separate path.
            const auto decompressed = this->get_decompressed();
            std::copy(std::execution::par_unseq, decompressed.begin(), decompressed.end(), output.begin());
        }

        /// Rows that make whole chunks: the tile height, the rows of a scanline chunk, or 1 if a chunk is not whole
        /// rows. Bands of a multiple of it region-read without splitting chunks.
        size_t band_unit_rows() const
        {
            if (this->tiled())
            {
                return m_tile_height;
            }
            const size_t elems = this->chunk_elems();
            return m_width > 0 && elems % m_width == 0 ? std::max<size_t>(1, elems / m_width) : size_t{1};
        }

        /// The row stride of a chunk, what the gpu filters see as one row: the tile width, or the channel's width.
        size_t row_width() const noexcept
        {
            return this->tiled() ? m_tile_width : m_width;
        }

        /// Append this channel's chunks as views (cuda::pitched_span or cuda::device_pitched_span) into the
        /// width * height buffer at `data`, see detail::append_chunk_views.
        template<typename View, typename U>
        void append_chunk_views(std::vector<View>& views, U* const data) const
        {
            detail::append_chunk_views(
                views,
                data,
                m_width * m_height,
                m_width,
                m_tile_width,
                m_tile_height,
                this->chunk_elems());
        }

        /// The tile grid of a `width` x `height` channel with this channel's tile size.
        detail::tile_grid tiles(const size_t width, const size_t height) const noexcept
        {
            return {.width = width, .height = height, .tile_width = m_tile_width, .tile_height = m_tile_height};
        }

        /// This channel's tile grid.
        detail::tile_grid tiles() const noexcept
        {
            return this->tiles(m_width, m_height);
        }

        /// Compress the width * height elements of host `data` into a new regular schunk: cut into runs of whole
        /// scanlines, or into tiles. m_width, m_height, the tile size, codec and level must be set.
        void compress_host(const std::span<const T> data, const detail::resolved_params& resolved)
        {
            auto compression_ctx = detail::create_compression_context<T>(
                m_codec,
                m_num_threads,
                m_compression_level,
                resolved.block_bytes,
                resolved.gpu_device,
                this->row_width());
            if (this->tiled() && enums::is_gpu_codec(m_codec))
            {
                // The tiles are cut from the scanlines in the engine's upload copy.
                auto schunks =
                    detail::compress_gpu<T>(std::span<const std::span<const T>>(&data, 1), m_width, resolved);
                m_schunk = std::make_shared<schunk_var<T>>(std::move(schunks.front()));
                return;
            }
            if (!this->tiled())
            {
                // Align the chunks to the scanlines, makes our life a lot easier on read / write.
                const auto chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(m_width, resolved.chunk_bytes);
                m_schunk = std::make_shared<schunk_var<T>>(
                    detail::schunk<T>(data, resolved.block_bytes, chunk_size_aligned, std::move(compression_ctx)));
                return;
            }
            // ponytail: cpu tiles (only ever set explicitly) take one tiled copy of the whole channel; a tile row at a
            // time would bound the extra memory.
            const auto grid = this->tiles();
            util::default_init_vector<T> tiled(grid.count() * grid.tile_elems());
            if (m_width > 0)
            {
                detail::gather_tiles<T>(data, m_width, m_tile_width, m_tile_height, std::span<T>(tiled));
            }
            m_schunk = std::make_shared<schunk_var<T>>(detail::schunk<T>(
                std::span<const T>(tiled.data(), tiled.size()),
                resolved.block_bytes,
                grid.tile_elems() * sizeof(T),
                std::move(compression_ctx)));
        }

        /// \brief Decompress chunk `idx` into `buffer` (exactly its size), with `nthreads` blosc2 threads for a cpu
        /// chunk. Thread-safe: any number of chunks can be decoded concurrently.
        void decode_chunk(const size_t idx, std::span<T> buffer, const size_t nthreads) const
        {
            std::visit(
                [&](const auto& schunk)
                {
                    // By chunk, not codec: the lazy chunks of a gpu channel are cpu chunks.
                    if (schunk.is_gpu_chunk(idx))
                    {
                        schunk.chunk(buffer, idx);
                    }
                    else
                    {
                        schunk.chunk(thread_decompression_context(nthreads).decompression_ctx.get(), buffer, idx);
                    }
                },
                *m_schunk);
        }

        /// \throws std::out_of_range if `area` exceeds the channel, std::invalid_argument if `output_size` is not the
        ///         region's size.
        void validate_region(const region& area, const size_t output_size, const std::string_view what) const
        {
            if (area.x > m_width || area.width > m_width - area.x || area.y > m_height ||
                area.height > m_height - area.y)
            {
                throw std::out_of_range(
                    std::format(
                        "{}: the {} x {} region at ({}, {}) exceeds the {} x {} channel.",
                        what,
                        area.width,
                        area.height,
                        area.x,
                        area.y,
                        m_width,
                        m_height));
            }
            if (output_size != area.size())
            {
                throw std::invalid_argument(
                    std::format(
                        "{}: expected a buffer of {} elements for the {} x {} region, got {}.",
                        what,
                        area.size(),
                        area.width,
                        area.height,
                        output_size));
            }
        }

        /// One block of a decoded chunk that lands in a region's output: `rows` rows of `row_elems` elements, read
        /// `src_pitch` elements apart from `src_offset` in the chunk and written to the output's rows from
        /// `dst_offset`.
        struct region_copy
        {
            size_t src_offset = 0;
            size_t dst_offset = 0;
            size_t row_elems = 0;
            size_t rows = 0;
            size_t src_pitch = 0;
        };

        /// The chunks that `area` (not empty) overlaps, in chunk order.
        ///
        /// ponytail: scanline chunks are taken as one range, which with chunks smaller than a scanline may hold chunks
        /// that miss the region's columns; they are decoded for nothing.
        std::vector<size_t> region_chunks(const region& area) const
        {
            std::vector<size_t> chunks;
            if (this->tiled())
            {
                const auto grid = this->tiles();
                for (size_t ty = area.y / m_tile_height; ty <= (area.y + area.height - 1) / m_tile_height; ++ty)
                {
                    for (size_t tx = area.x / m_tile_width; tx <= (area.x + area.width - 1) / m_tile_width; ++tx)
                    {
                        chunks.push_back(ty * grid.tiles_x() + tx);
                    }
                }
                return chunks;
            }
            const size_t elems = this->chunk_elems();
            const size_t first = (area.y * m_width + area.x) / elems;
            const size_t last = std::min(
                (((area.y + area.height - 1) * m_width + area.x + area.width - 1) / elems) + 1,
                this->num_chunks());
            chunks.resize(last - first);
            std::iota(chunks.begin(), chunks.end(), first);
            return chunks;
        }

        /// Where chunk `idx` lands in the output of `area` if its decoded elements are exactly a contiguous piece of
        /// it, so it can be decoded straight into the output.
        std::optional<size_t> region_direct_offset(const size_t idx, const region& area) const
        {
            if (this->tiled())
            {
                // A whole tile that is exactly the region's width: its rows are consecutive in the output.
                const auto rect = this->tiles().rect(idx);
                if (rect.width != m_tile_width || rect.height != m_tile_height || rect.x != area.x ||
                    area.width != m_tile_width || rect.y < area.y || rect.y + rect.height > area.y + area.height)
                {
                    return std::nullopt;
                }
                return (rect.y - area.y) * area.width;
            }
            const size_t begin = idx * this->chunk_elems();
            const size_t end = begin + this->chunk_elems(idx);
            if (area.x != 0 || area.width != m_width || begin < area.y * m_width ||
                end > (area.y + area.height) * m_width)
            {
                return std::nullopt;
            }
            return begin - area.y * m_width;
        }

        /// The blocks of decoded chunk `idx` that land in the output of `area`, consecutive whole rows merged into one.
        std::vector<region_copy> region_copies(const size_t idx, const region& area) const
        {
            if (this->tiled())
            {
                const auto rect = this->tiles().rect(idx);
                const size_t x0 = std::max(area.x, rect.x);
                const size_t y0 = std::max(area.y, rect.y);
                const size_t x1 = std::min(area.x + area.width, rect.x + rect.width);
                const size_t y1 = std::min(area.y + area.height, rect.y + rect.height);
                if (x0 >= x1 || y0 >= y1)
                {
                    return {};
                }
                return {region_copy{
                    .src_offset = (y0 - rect.y) * m_tile_width + (x0 - rect.x),
                    .dst_offset = (y0 - area.y) * area.width + (x0 - area.x),
                    .row_elems = x1 - x0,
                    .rows = y1 - y0,
                    .src_pitch = m_tile_width}};
            }
            const size_t begin = idx * this->chunk_elems();
            const size_t end = begin + this->chunk_elems(idx);
            const size_t row_begin = std::max(area.y, begin / m_width);
            const size_t row_end = std::min(area.y + area.height, (end - 1) / m_width + 1);

            std::vector<region_copy> copies;
            for (size_t row = row_begin; row < row_end; ++row)
            {
                const size_t wanted_begin = row * m_width + area.x;
                const size_t start = std::max(wanted_begin, begin);
                const size_t stop = std::min(wanted_begin + area.width, end);
                if (start >= stop)
                {
                    continue;
                }
                const region_copy copy{
                    .src_offset = start - begin,
                    .dst_offset = (row - area.y) * area.width + (start - wanted_begin),
                    .row_elems = stop - start,
                    .rows = 1,
                    .src_pitch = m_width};
                if (!copies.empty())
                {
                    auto& last = copies.back();
                    if (last.row_elems == copy.row_elems &&
                        last.src_offset + last.rows * last.src_pitch == copy.src_offset &&
                        last.dst_offset + last.rows * area.width == copy.dst_offset)
                    {
                        ++last.rows;
                        continue;
                    }
                }
                copies.push_back(copy);
            }
            return copies;
        }

        /// The touched share of a cpu chunk (percent) below which a region read decodes it partially.
        static constexpr size_t s_region_partial_percent = 25;

        /// \brief Decompress the element range [first, last) of cpu chunk `idx` into `dest` (last - first elements)
        /// with blosc2's getitem, which decodes only the blocks holding it.
        ///
        /// \return false if the chunk is not a cpu chunk of a regular schunk (then nothing is written).
        bool decode_chunk_range(const size_t idx, T* dest, const size_t first, const size_t last) const
        {
            const auto* schunk = std::get_if<detail::schunk<T>>(m_schunk.get());
            const auto* data = schunk ? schunk->cpu_chunk_at(idx) : nullptr;
            if (!data || data->parent)
            {
                return false;
            }
            const int result = blosc2_getitem_ctx(
                thread_decompression_context(1).decompression_ctx.get(),
                static_cast<const void*>(data->data()),
                static_cast<int32_t>(data->size()),
                static_cast<int>(first),
                static_cast<int>(last - first),
                dest,
                static_cast<int32_t>((last - first) * sizeof(T)));
            if (result < 0)
            {
                throw std::runtime_error(
                    std::format("Error code {} while decompressing part of a blosc2 chunk", result));
            }
            return true;
        }

        /// \brief Read `area` of every channel in `channels` into `outputs` (one per channel, area.size() elements).
        ///
        /// The channels share one geometry (width, height, chunk size; an image's channels do), so they share one
        /// plan: the chunks the region overlaps are decoded a window at a time (at most `s_region_window_bytes` of
        /// chunks over all channels, at least one chunk each). All-gpu channels of one codec: one batched call per
        /// window for every channel, into device scratch, cropped on the device (host outputs then download only the
        /// region's bytes). Otherwise one parallel loop over every (channel, chunk); a cpu chunk the region touches
        /// little (< 1/4 of it) is decoded partially with blosc2 getitem. Chunks that are exactly a piece of an
        /// output are decoded straight into it; the copies of a channel are merged across chunks, so a band layout
        /// needs one 2D copy per channel per window.
        ///
        /// \tparam Out std::span<T> (host outputs) or cuda::device_span<T> (device outputs).
        template<typename Out>
        static void read_region(
            const std::span<const channel* const> channels,
            const region& area,
            const std::span<const Out> outputs,
            const std::optional<cudaStream_t> stream)
        {
            constexpr bool device_out = std::is_same_v<Out, cuda::device_span<T>>;
            if (area.size() == 0 || channels.empty())
            {
                return;
            }

            const channel& ref = *channels.front();
            const size_t nch = channels.size();
            std::vector<std::vector<const cuda::compressed_chunk<T>*>> gpu(nch);
            bool all_gpu = true;
            for (size_t c = 0; c < nch && all_gpu; ++c)
            {
                all_gpu = channels[c]->m_codec == ref.m_codec && channels[c]->gpu_chunks(gpu[c]);
            }
            const cudaStream_t copy_stream = stream.value_or(cudaStreamPerThread);
            if constexpr (device_out)
            {
                if (!all_gpu)
                {
                    // Cpu or lazy chunks: decode on the host, then upload.
                    std::vector<util::default_init_vector<T>> host(nch);
                    std::vector<std::span<T>> spans;
                    for (auto& buffer : host)
                    {
                        buffer = util::default_init_vector<T>(area.size());
                        spans.emplace_back(buffer.data(), buffer.size());
                    }
                    channel::read_region(channels, area, std::span<const std::span<T>>(spans), std::nullopt);
                    for (size_t c = 0; c < nch; ++c)
                    {
                        // A pageable upload returns once the data is staged, so `host` may go out of scope after.
                        cuda::cuda_api::instance().memcpy_async(
                            outputs[c].data(),
                            host[c].data(),
                            outputs[c].size_bytes(),
                            cudaMemcpyHostToDevice,
                            copy_stream);
                    }
                    if (!stream)
                    {
                        cuda::cuda_api::instance().stream_synchronize(copy_stream);
                    }
                    return;
                }
            }
            // Host outputs crop on the device only when there is something to crop: full-width rows are decoded
            // straight into the output through the engine's pinned staging (measured faster for bands).
            const bool device_crop = all_gpu && (device_out || area.width < ref.m_width);
            std::optional<cuda::device_guard> guard;
            std::optional<decltype(cuda::make_compressor<T>(ref.m_codec))> compressor;
            if (all_gpu)
            {
                guard.emplace(gpu.front().front()->context.gpu_device);
                compressor.emplace(cuda::make_compressor<T>(ref.m_codec));
            }

            // A cpu chunk is decoded partially (only its touched element range, into scratch of that size) when every
            // channel holds it as a regular cpu chunk and the region touches less than a quarter of it.
            const auto partial_chunk = [&](const size_t idx, const std::pair<size_t, size_t>& range)
            {
                if (all_gpu || range.first >= range.second ||
                    (range.second - range.first) * 100 >= ref.chunk_elems(idx) * s_region_partial_percent)
                {
                    return false;
                }
                return std::all_of(
                    channels.begin(),
                    channels.end(),
                    [&](const channel* ch)
                    {
                        // A 2D-predicted chunk decodes as a whole (its residuals refer across blocks).
                        const auto* schunk = std::get_if<detail::schunk<T>>(ch->m_schunk.get());
                        const auto* data = schunk ? schunk->cpu_chunk_at(idx) : nullptr;
                        return data && !data->parent &&
                               blosc2::detail::chunk_predictor(std::span<const std::byte>(*data)).predictor ==
                                   blosc2::s_predict_none;
                    });
            };
            const size_t window_elems = detail::s_region_window_bytes / sizeof(T);
            const auto all_chunks = ref.region_chunks(area);
            util::default_init_vector<T> host_scratch;
            for (size_t window_begin = 0; window_begin < all_chunks.size();)
            {
                // One channel's plan for the window; every channel's is the same. A direct chunk's offset is into the
                // output, the others' into the channel's piece of the scratch (which for a partial chunk only holds
                // its touched range). The window first grows along one channel's chunks (long runs: fewer, larger
                // copies) until its scratch fills `window_elems`, then takes as many channels as fit.
                std::vector<std::optional<size_t>> direct;
                std::vector<size_t> scratch_offsets;
                std::vector<std::pair<size_t, size_t>> touched;
                std::vector<bool> partial_decode;
                std::vector<region_copy> copies;
                size_t scratch_elems = 0;
                std::vector<size_t> window_chunks;
                size_t next = window_begin;
                for (; next < all_chunks.size(); ++next)
                {
                    const size_t idx = all_chunks[next];
                    const size_t elems = ref.chunk_elems(idx);
                    // Gpu chunks for a host output are decoded on the device, never straight into the output.
                    const auto direct_offset =
                        device_crop && !device_out ? std::nullopt : ref.region_direct_offset(idx, area);
                    std::pair<size_t, size_t> range{elems, 0};
                    std::vector<region_copy> blocks;
                    if (!direct_offset)
                    {
                        blocks = ref.region_copies(idx, area);
                        for (const auto& block : blocks)
                        {
                            range.first = std::min(range.first, block.src_offset);
                            range.second = std::max(
                                range.second,
                                block.src_offset + (block.rows - 1) * block.src_pitch + block.row_elems);
                        }
                    }
                    const bool is_partial = partial_chunk(idx, range);
                    const size_t cost = direct_offset ? 0 : (is_partial ? range.second - range.first : elems);
                    if (!direct.empty() && scratch_elems + cost > window_elems)
                    {
                        break;
                    }
                    direct.push_back(direct_offset);
                    window_chunks.push_back(idx);
                    scratch_offsets.push_back(scratch_elems);
                    touched.push_back(range);
                    partial_decode.push_back(is_partial);
                    for (auto block : blocks)
                    {
                        block.src_offset += scratch_elems - (is_partial ? range.first : 0);
                        auto* last = copies.empty() ? nullptr : &copies.back();
                        if (last && last->row_elems == block.row_elems && last->src_pitch == block.src_pitch &&
                            last->src_offset + last->rows * last->src_pitch == block.src_offset &&
                            last->dst_offset + last->rows * area.width == block.dst_offset)
                        {
                            last->rows += block.rows;
                            continue;
                        }
                        copies.push_back(block);
                    }
                    scratch_elems += cost;
                }
                window_begin = next;
                // Channels per pass: all of them unless one chunk row of every channel exceeds the window (large cpu
                // chunks of many channels), so the scratch stays within max(window, one channel's chunk row).
                const size_t group = std::clamp<size_t>(window_elems / std::max<size_t>(1, scratch_elems), 1, nch);

                for (size_t g0 = 0; g0 < nch; g0 += group)
                {
                    const size_t g1 = std::min(nch, g0 + group);
                    const size_t gn = g1 - g0;
                    if (device_crop)
                    {
                        // Allocated (and freed) in stream order, so the scratch lives exactly as long as its work.
                        std::optional<cuda::cuda_device_buffer_async<T>> scratch;
                        if (scratch_elems > 0)
                        {
                            scratch = cuda::make_device_buffer_async<T>(scratch_elems * gn, copy_stream);
                        }
                        std::vector<const cuda::compressed_chunk<T>*> batch;
                        std::vector<cuda::device_span<T>> destinations;
                        for (size_t c = g0; c < g1; ++c)
                        {
                            for (size_t i = 0; i < direct.size(); ++i)
                            {
                                const size_t chunk_idx = window_chunks[i];
                                batch.push_back(gpu[c][chunk_idx]);
                                if (direct[i])
                                {
                                    destinations.emplace_back(
                                        outputs[c].data() + *direct[i],
                                        ref.chunk_elems(chunk_idx));
                                }
                                else
                                {
                                    destinations.emplace_back(
                                        scratch->get() + (c - g0) * scratch_elems + scratch_offsets[i],
                                        ref.chunk_elems(chunk_idx));
                                }
                            }
                        }
                        std::visit(
                            [&](auto& _compressor)
                            {
                                _compressor.decompress_batch(
                                    std::span<const cuda::compressed_chunk<T>* const>(batch),
                                    std::span<const cuda::device_span<T>>(destinations),
                                    stream);
                            },
                            *compressor);
                        if (copies.empty())
                        {
                            continue;
                        }
                        // Region rows [row_begin, row_end) this window writes.
                        size_t row_begin = std::numeric_limits<size_t>::max();
                        size_t row_end = 0;
                        for (const auto& copy : copies)
                        {
                            row_begin = std::min(row_begin, copy.dst_offset / area.width);
                            row_end = std::max(
                                row_end,
                                (copy.dst_offset + (copy.rows - 1) * area.width + copy.row_elems - 1) / area.width + 1);
                        }
                        const size_t crop_elems = (row_end - row_begin) * area.width;
                        std::optional<cuda::cuda_device_buffer_async<T>> crop;
                        if constexpr (!device_out)
                        {
                            crop = cuda::make_device_buffer_async<T>(crop_elems * gn, copy_stream);
                        }
                        for (size_t c = g0; c < g1; ++c)
                        {
                            T* target = device_out ? outputs[c].data()
                                                   : crop->get() + (c - g0) * crop_elems - row_begin * area.width;
                            for (const auto& copy : copies)
                            {
                                cuda::cuda_api::instance().memcpy_2d_async(
                                    target + copy.dst_offset,
                                    area.width * sizeof(T),
                                    scratch->get() + (c - g0) * scratch_elems + copy.src_offset,
                                    copy.src_pitch * sizeof(T),
                                    copy.row_elems * sizeof(T),
                                    copy.rows,
                                    cudaMemcpyDeviceToDevice,
                                    copy_stream);
                            }
                        }
                        if constexpr (!device_out)
                        {
                            for (size_t c = g0; c < g1; ++c)
                            {
                                cuda::cuda_api::instance().memcpy_async(
                                    outputs[c].data() + row_begin * area.width,
                                    crop->get() + (c - g0) * crop_elems,
                                    crop_elems * sizeof(T),
                                    cudaMemcpyDeviceToHost,
                                    copy_stream);
                            }
                            cuda::cuda_api::instance().stream_synchronize(copy_stream);
                        }
                        continue;
                    }

                    if constexpr (!device_out)
                    {
                        if (host_scratch.size() < scratch_elems * gn)
                        {
                            host_scratch = util::default_init_vector<T>(scratch_elems * gn);
                        }
                        // Where chunk i of channel c is decoded: its piece of the output (direct) or of the scratch.
                        const auto destination = [&](const size_t c, const size_t i)
                        {
                            const size_t elems = partial_decode[i] ? touched[i].second - touched[i].first
                                                                   : ref.chunk_elems(window_chunks[i]);
                            return direct[i] ? outputs[c].subspan(*direct[i], elems)
                                             : std::span<T>(
                                                   host_scratch.data() + (c - g0) * scratch_elems + scratch_offsets[i],
                                                   elems);
                        };
                        if (all_gpu)
                        {
                            // Full-width rows: gpu chunks decode through the pinned staging, direct ones into the
                            // output.
                            std::vector<const cuda::compressed_chunk<T>*> batch;
                            std::vector<std::span<T>> destinations;
                            for (size_t c = g0; c < g1; ++c)
                            {
                                for (size_t i = 0; i < direct.size(); ++i)
                                {
                                    batch.push_back(gpu[c][window_chunks[i]]);
                                    destinations.push_back(destination(c, i));
                                }
                            }
                            std::visit(
                                [&](auto& _compressor)
                                {
                                    _compressor.decompress_batch(
                                        std::span<const cuda::compressed_chunk<T>* const>(batch),
                                        std::span<const std::span<T>>(destinations));
                                },
                                *compressor);
                        }
                        else
                        {
                            std::vector<std::pair<size_t, size_t>> tasks;
                            for (size_t c = g0; c < g1; ++c)
                            {
                                for (size_t i = 0; i < direct.size(); ++i)
                                {
                                    tasks.emplace_back(c, i);
                                }
                            }
                            // Few chunks: each keeps its multi-threaded blosc2 decompression; many: one thread per
                            // chunk.
                            const size_t nthreads = tasks.size() >= std::thread::hardware_concurrency()
                                                        ? size_t{1}
                                                        : ref.decompression_threads();
                            std::for_each(
                                std::execution::par,
                                tasks.begin(),
                                tasks.end(),
                                [&](const std::pair<size_t, size_t>& task)
                                {
                                    const auto [c, i] = task;
                                    if (partial_decode[i])
                                    {
                                        channels[c]->decode_chunk_range(
                                            window_chunks[i],
                                            destination(c, i).data(),
                                            touched[i].first,
                                            touched[i].second);
                                        return;
                                    }
                                    channels[c]->decode_chunk(window_chunks[i], destination(c, i), nthreads);
                                });
                        }
                        std::vector<std::pair<size_t, size_t>> jobs;
                        for (size_t c = g0; c < g1; ++c)
                        {
                            for (size_t k = 0; k < copies.size(); ++k)
                            {
                                jobs.emplace_back(c, k);
                            }
                        }
                        std::for_each(
                            std::execution::par,
                            jobs.begin(),
                            jobs.end(),
                            [&](const std::pair<size_t, size_t>& job)
                            {
                                const auto& copy = copies[job.second];
                                const T* source =
                                    host_scratch.data() + (job.first - g0) * scratch_elems + copy.src_offset;
                                T* target = outputs[job.first].data() + copy.dst_offset;
                                for (size_t row = 0; row < copy.rows; ++row)
                                {
                                    std::copy_n(
                                        source + row * copy.src_pitch,
                                        copy.row_elems,
                                        target + row * area.width);
                                }
                            });
                    }
                }
            }
            if (device_out && !stream)
            {
                cuda::cuda_api::instance().stream_synchronize(copy_stream);
            }
        }

        /// \brief Collect this channel's chunks if every one of them is a gpu chunk in a regular schunk.
        ///
        /// \return false (leaving `chunks` unspecified) for cpu or lazy channels.
        bool gpu_chunks(std::vector<const cuda::compressed_chunk<T>*>& chunks) const
        {
            if (!enums::is_gpu_codec(m_codec) || !cuda::is_available())
            {
                return false;
            }
            const auto* schunk = std::get_if<detail::schunk<T>>(m_schunk.get());
            if (!schunk)
            {
                return false;
            }
            chunks.clear();
            for (size_t idx = 0; idx < schunk->num_chunks(); ++idx)
            {
                const auto* chunk = schunk->gpu_chunk_at(idx);
                if (!chunk)
                {
                    return false;
                }
                chunks.push_back(chunk);
            }
            return true;
        }

        /// \brief Whether this channel is cpu-compressed in a regular (non-lazy) schunk.
        bool is_regular_cpu() const
        {
            return !enums::is_gpu_codec(m_codec) && !this->tiled() &&
                   std::holds_alternative<detail::schunk<T>>(*m_schunk);
        }

        /// \brief (chunk index, destination subspan) for every chunk of this channel, in order.
        std::vector<std::pair<size_t, std::span<T>>> cpu_chunk_tasks(std::span<T> output) const
        {
            const auto& schunk = std::get<detail::schunk<T>>(*m_schunk);
            std::vector<std::pair<size_t, std::span<T>>> tasks;
            tasks.reserve(schunk.num_chunks());
            size_t offset = 0;
            for (size_t idx = 0; idx < schunk.num_chunks(); ++idx)
            {
                const size_t elements = schunk.chunk_elements(idx);
                tasks.emplace_back(idx, output.subspan(offset, elements));
                offset += elements;
            }
            return tasks;
        }

        /// \brief Decompress cpu chunk `idx` into `output` with `nthreads` blosc2 threads (on the calling thread's
        /// own context, so any number of chunks can decode concurrently).
        /// `differences_only`: a colour-predicted chunk is left as the differences to its parent (the caller adds the
        /// parent, see `blosc2::detail::colour_backward`).
        void decompress_cpu_chunk(
            std::span<T> output,
            const size_t idx,
            const size_t nthreads,
            const bool differences_only = false) const
        {
            const auto& schunk = std::get<detail::schunk<T>>(*m_schunk);
            if (differences_only)
            {
                const auto* chunk = schunk.cpu_chunk_at(idx);
                blosc2::decompress(
                    thread_decompression_context(nthreads).decompression_ctx.get(),
                    output,
                    std::span<const std::byte>(chunk->data(), chunk->size()));
                return;
            }
            schunk.chunk(thread_decompression_context(nthreads).decompression_ctx.get(), output, idx);
        }

        /// \brief The calling thread's blosc2 decompression context, created once and reused.
        ///
        /// A context with nthreads > 1 owns a thread pool; creating one per call cost more than the decompression
        /// itself (up to 7x slower on small chunks). Reused per thread, decompression can use several cores, and
        /// no locking is needed because a context is only ever used by its own thread.
        static cpu_compression_context& thread_decompression_context(const size_t nthreads)
        {
            // Separate single- and multi-threaded slots, so alternating between small and large channels does not
            // rebuild a context (and its thread pool) every call.
            thread_local std::array<std::optional<cpu_compression_context>, 2> contexts;
            auto& context = contexts[nthreads > 1 ? 1 : 0];
            if (!context || context->nthreads != nthreads)
            {
                context = cpu_compression_context{
                    .compression_ctx = nullptr,
                    .decompression_ctx = blosc2::create_decompression_context(nthreads),
                    .nthreads = nthreads};
            }
            return *context;
        }

        /// \brief Threads for decompressing this channel's chunks.
        ///
        /// Threads only pay off on large chunks: waking a pool for a small one costs more than decompressing it
        /// (16 threads on a 0.5 MB lz4 chunk measured +67%, while 2 MB zstd chunks got 37% faster).
        size_t decompression_threads() const
        {
            return this->chunk_bytes() >= (size_t{1} << 20) ? std::max<size_t>(1, m_num_threads) : size_t{1};
        }

        /// detail::reduce2x over blocks of output rows in parallel; bit-identical to the serial step.
        static void reduce2x_parallel(
            const std::span<const T> source,
            const size_t width,
            const size_t height,
            const std::span<T> destination,
            const enums::reduction method)
        {
            constexpr size_t rows_per_task = 16;
            const size_t out_width = level_size(width, 1);
            const size_t out_height = level_size(height, 1);
            std::vector<size_t> starts;
            for (size_t out_y = 0; out_y < out_height; out_y += rows_per_task)
            {
                starts.push_back(out_y);
            }
            std::for_each(
                std::execution::par,
                starts.begin(),
                starts.end(),
                [&](const size_t out_y0)
                {
                    const size_t out_y1 = std::min(out_y0 + rows_per_task, out_height);
                    const size_t y0 = 2 * out_y0;
                    const size_t y1 = std::min(2 * out_y1, height);
                    detail::reduce2x<T>(
                        source.subspan(y0 * width, (y1 - y0) * width),
                        width,
                        y1 - y0,
                        destination.subspan(out_y0 * out_width, (out_y1 - out_y0) * out_width),
                        method);
                });
        }


        /// The storage for the internal data, stored contiguously in a compressed data format
        schunk_var_ptr<T> m_schunk = nullptr;
        /// The other channels of this one's colour group, set by `image` where it predicted across channels: chunks
        /// compressed back (iterator, `set_chunk`) are predicted from their current chunks where that pays. Weak, so a
        /// removed sibling simply stops being one; not carried over by `clone`.
        std::vector<std::weak_ptr<schunk_var<T>>> m_siblings{};
        /// Keeps the globally discoverable scratch pool alive for as long as this channel exists.
        std::shared_ptr<detail::scratch_buffer_pool> m_scratch_pool = nullptr;
        /// The compression codec in use.
        enums::codec m_codec = enums::codec::lz4;
        /// Compression level.
        uint8_t m_compression_level = 9;
        /// The number of threads used for cpu compression/decompression (blosc2 only).
        size_t m_num_threads = std::thread::hardware_concurrency() / 2;

        /// The width and height of the channel.
        size_t m_width = 1;
        size_t m_height = 1;
        /// The tile size, 0 x 0 when the chunks are runs of whole scanlines.
        size_t m_tile_width = 0;
        size_t m_tile_height = 0;

        /// Stored downsampled levels (derived data, see build_levels) and their shifts, ascending.
        std::vector<channel> m_levels{};
        std::vector<size_t> m_level_shifts{};
        /// How levels are reduced.
        enums::reduction m_reduction = enums::reduction::box;
    };
} // namespace NAMESPACE_COMPRESSED_IMAGE
