#include <OpenImageIO/half.h>
#include <array>
#include <compressed/cuda/compression.h>
#include <compressed/image.h>
#include <cstring>
#include <filesystem>
#include <vector>

#include "doctest.h"
#include "util.h"

// Tiled channels (params::tile_width / tile_height) must hold exactly the pixels they were given, through every way of
// building one (host, device, image batches, file reads, lazy channels) and every way of reading it back (whole,
// region, device, iterator, get_chunk, write).

namespace
{
    using compressed::region;
    using compressed::cuda::device_span;

    constexpr size_t s_width = 517;
    constexpr size_t s_height = 263;

    constexpr std::array s_codecs = {
        compressed::enums::codec::lz4,
        compressed::enums::codec::zstd,
        compressed::enums::codec::blosclz,
        compressed::enums::codec::lz4_gpu,
        compressed::enums::codec::zstd_gpu,
        compressed::enums::codec::snappy_gpu,
        compressed::enums::codec::deflate_gpu,
        compressed::enums::codec::gdeflate_gpu,
        compressed::enums::codec::cascaded_gpu};

    /// (tile_width, tile_height): square, rectangular, odd, smaller than a hilbert tile, and larger than the image.
    constexpr std::array<std::pair<size_t, size_t>, 5> s_tiles = {
        {{64, 64}, {256, 128}, {100, 37}, {16, 200}, {1024, 1024}}};

    const std::array s_regions = {
        region{.x = 0, .y = 0, .width = s_width, .height = s_height},
        region{.x = 64, .y = 64, .width = 64, .height = 64}, // exactly one 64 x 64 tile
        region{.x = 13, .y = 29, .width = 200, .height = 77},
        region{.x = 0, .y = 5, .width = 1, .height = s_height - 5},
        region{.x = 516, .y = 262, .width = 1, .height = 1},
        region{.x = 400, .y = 200, .width = 117, .height = 63},
    };

    bool gpu_skipped(const compressed::enums::codec codec)
    {
        return compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available();
    }

    compressed::params tiled(const compressed::enums::codec codec, const std::pair<size_t, size_t> tile)
    {
        return {.codec = codec, .block_bytes = 16384, .tile_width = tile.first, .tile_height = tile.second};
    }

    template<typename T>
    std::vector<T> make_pattern(const size_t count, const uint32_t seed)
    {
        std::vector<T> data(count);
        uint32_t state = seed;
        for (size_t i = 0; i < count; ++i)
        {
            state = state * 1664525u + 1013904223u;
            if constexpr (sizeof(T) == 4)
            {
                const uint32_t bits = (i % 97 == 0)   ? 0x7FC00000u + (state & 0xFF)
                                      : (i % 89 == 0) ? 0x80000000u
                                                      : static_cast<uint32_t>(0x3F800000u + (i * 13) + (state & 0x3F));
                std::memcpy(&data[i], &bits, sizeof(T));
            }
            else if constexpr (sizeof(T) == 2)
            {
                const uint16_t bits = (i % 97 == 0) ? static_cast<uint16_t>(0x7E00 + (state & 0x1F))
                                                    : static_cast<uint16_t>(0x3C00 + (i % 2048) + (state & 0x7));
                std::memcpy(static_cast<void*>(&data[i]), &bits, sizeof(T));
            }
            else
            {
                data[i] = static_cast<T>((i / 7 + (state >> 29)) & 0xFF);
            }
        }
        return data;
    }

    template<typename T>
    std::vector<T> crop(const std::vector<T>& full, const size_t width, const region& area)
    {
        std::vector<T> out;
        for (size_t row = area.y; row < area.y + area.height; ++row)
        {
            const auto begin = full.begin() + static_cast<std::ptrdiff_t>(row * width + area.x);
            out.insert(out.end(), begin, begin + static_cast<std::ptrdiff_t>(area.width));
        }
        return out;
    }

    using test_util::bit_equal;

    template<typename T>
    std::vector<T> download(const T* device, const size_t count)
    {
        std::vector<T> host(count);
        compressed::cuda::cuda_api::instance().memcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost);
        return host;
    }

    template<typename T>
    compressed::cuda::cuda_device_buffer<T> upload(const std::vector<T>& host)
    {
        auto device = compressed::cuda::make_device_buffer<T>(host.size());
        compressed::cuda::cuda_api::instance()
            .memcpy(device.get(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
        return device;
    }

    /// Whole, region and (with a gpu) device reads of a tiled `channel` against `expected`.
    template<typename T>
    void check_tiled(
        const compressed::channel<T>& channel,
        const std::vector<T>& expected,
        const std::pair<size_t, size_t> tile)
    {
        REQUIRE(channel.tiled());
        CHECK(channel.tile_width() == tile.first);
        CHECK(channel.tile_height() == tile.second);
        const size_t tiles_x = (channel.width() + tile.first - 1) / tile.first;
        const size_t tiles_y = (channel.height() + tile.second - 1) / tile.second;
        CHECK(channel.num_chunks() == tiles_x * tiles_y);
        CHECK(channel.chunk_elems() == tile.first * tile.second);
        CHECK(channel.uncompressed_bytes() == channel.width() * channel.height() * sizeof(T));

        CHECK(bit_equal(channel.get_decompressed(), expected));
        for (const auto& area : s_regions)
        {
            INFO("region ", area.x, ",", area.y, " ", area.width, "x", area.height);
            CHECK(bit_equal(channel.get_decompressed(area), crop(expected, channel.width(), area)));
        }
        if (!compressed::cuda::is_available())
        {
            return;
        }
        auto device = compressed::cuda::make_device_buffer<T>(expected.size());
        channel.get_decompressed(device_span<T>(device.get(), expected.size()));
        CHECK(bit_equal(download(device.get(), expected.size()), expected));

        const region area{.x = 70, .y = 30, .width = 300, .height = 150};
        auto device_region = compressed::cuda::make_device_buffer<T>(area.size());
        channel.get_decompressed(area, device_span<T>(device_region.get(), area.size()), cudaStreamPerThread);
        compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
        CHECK(bit_equal(download(device_region.get(), area.size()), crop(expected, channel.width(), area)));
    }

    template<typename T>
    void tiled_channels()
    {
        const auto source = make_pattern<T>(s_width * s_height, 11u);
        for (const auto codec : s_codecs)
        {
            if (gpu_skipped(codec))
            {
                continue;
            }
            for (const auto& tile : s_tiles)
            {
                INFO(
                    "codec ",
                    compressed::enums::to_string(codec),
                    " type ",
                    typeid(T).name(),
                    " tile ",
                    tile.first,
                    "x",
                    tile.second);
                const compressed::channel<T> channel(source, s_width, s_height, tiled(codec, tile));
                check_tiled(channel, source, tile);
            }
        }
    }
} // namespace


TEST_CASE("Tiled channels round-trip for every codec, type and tile size")
{
    tiled_channels<uint8_t>();
    tiled_channels<uint16_t>();
    tiled_channels<uint32_t>();
    tiled_channels<Imath::half>();
    tiled_channels<float>();
}


TEST_CASE("Tiled channels and images built from device memory and in image batches")
{
    const std::pair<size_t, size_t> tile{128, 64};
    const std::vector<std::vector<float>> sources = {
        make_pattern<float>(s_width * s_height, 1u),
        std::vector<float>(s_width * s_height, -0.0f),
        make_pattern<float>(s_width * s_height, 2u),
    };
    for (const auto codec :
         {compressed::enums::codec::zstd, compressed::enums::codec::lz4_gpu, compressed::enums::codec::zstd_gpu})
    {
        if (gpu_skipped(codec))
        {
            continue;
        }
        INFO("codec ", compressed::enums::to_string(codec));

        // Several host channels: one batched gpu call over every tile of every channel.
        const compressed::image<float> image(sources, s_width, s_height, {"R", "G", "B"}, tiled(codec, tile));
        CHECK(image.tile_width() == tile.first);
        CHECK(image.tile_height() == tile.second);
        const auto decompressed = image.get_decompressed();
        for (size_t idx = 0; idx < sources.size(); ++idx)
        {
            check_tiled(image.channel(idx), sources[idx], tile);
            CHECK(bit_equal(decompressed[idx], sources[idx]));
        }

        if (!compressed::cuda::is_available())
        {
            continue;
        }
        std::vector<compressed::cuda::cuda_device_buffer<float>> device;
        std::vector<device_span<const float>> inputs;
        for (const auto& source : sources)
        {
            device.push_back(upload(source));
            inputs.emplace_back(device.back().get(), source.size());
        }
        const compressed::channel<float> from_device(inputs.front(), s_width, s_height, tiled(codec, tile));
        check_tiled(from_device, sources.front(), tile);

        const compressed::image<float> image_from_device(inputs, s_width, s_height, {}, tiled(codec, tile));
        std::vector<compressed::cuda::cuda_device_buffer<float>> outputs;
        std::vector<device_span<float>> output_spans;
        for (const auto& source : sources)
        {
            outputs.push_back(compressed::cuda::make_device_buffer<float>(source.size()));
            output_spans.emplace_back(outputs.back().get(), source.size());
        }
        image_from_device.get_decompressed(std::span<const device_span<float>>(output_spans));
        for (size_t idx = 0; idx < sources.size(); ++idx)
        {
            CHECK(bit_equal(download(outputs[idx].get(), sources[idx].size()), sources[idx]));
        }
    }
}


TEST_CASE("Lazy tiled channels, set_chunk / get_chunk of tiles, clone, moves and the iterator")
{
    const std::pair<size_t, size_t> tile{100, 37};
    const auto source = make_pattern<float>(s_width * s_height, 9u);
    for (const auto codec : {compressed::enums::codec::lz4, compressed::enums::codec::zstd_gpu})
    {
        if (gpu_skipped(codec))
        {
            continue;
        }
        INFO("codec ", compressed::enums::to_string(codec));
        auto channel = compressed::channel<float>::full(s_width, s_height, 2.5f, tiled(codec, tile));
        REQUIRE(channel.tiled());
        CHECK(channel.num_chunks() == 6 * 8);
        CHECK(channel.chunk_elems(channel.num_chunks() - 1) == tile.first * tile.second);

        // Set every other tile from the source, the others stay 2.5.
        auto expected = std::vector<float>(s_width * s_height, 2.5f);
        std::vector<float> tile_buffer(channel.chunk_elems());
        for (size_t idx = 0; idx < channel.num_chunks(); idx += 2)
        {
            const size_t x0 = idx % 6 * tile.first;
            const size_t y0 = idx / 6 * tile.second;
            for (size_t row = 0; row < tile.second; ++row)
            {
                for (size_t col = 0; col < tile.first; ++col)
                {
                    const size_t x = std::min(x0 + col, s_width - 1);
                    const size_t y = std::min(y0 + row, s_height - 1);
                    tile_buffer[row * tile.first + col] = source[y * s_width + x];
                    if (x0 + col < s_width && y0 + row < s_height)
                    {
                        expected[y * s_width + x] = source[y * s_width + x];
                    }
                }
            }
            channel.set_chunk(idx, tile_buffer);
            std::vector<float> back(channel.chunk_elems());
            channel.get_chunk(idx, back);
            CHECK(bit_equal(back, tile_buffer));
        }
        check_tiled(channel, expected, tile);

        const auto copy = channel.clone();
        check_tiled(copy, expected, tile);
        auto moved = std::move(channel);
        check_tiled(moved, expected, tile);
        const auto like = compressed::channel<float>::zeros_like(moved);
        CHECK(like.tile_width() == tile.first);
        CHECK(like.tile_height() == tile.second);

        // The iterator: x() / y() of a tile's elements, padding past the edges.
        size_t padding = 0;
        for (auto chunk : moved)
        {
            for (size_t i = 0; i < chunk.size(); ++i)
            {
                if (chunk.x(i) >= s_width || chunk.y(i) >= s_height)
                {
                    ++padding;
                    chunk[i] = 1e9f; // never read back
                    continue;
                }
                chunk[i] = static_cast<float>(chunk.y(i) * s_width + chunk.x(i));
            }
        }
        CHECK(padding == 6 * 8 * tile.first * tile.second - s_width * s_height);
        std::vector<float> indices(s_width * s_height);
        for (size_t i = 0; i < indices.size(); ++i)
        {
            indices[i] = static_cast<float>(i);
        }
        CHECK(bit_equal(moved.get_decompressed(), indices));
    }
}


TEST_CASE("Tiled reads of scanline and tiled files, and writing a tiled image")
{
    const auto images = std::filesystem::current_path() / "images";
    for (const auto* name : {"multilayer_1920x1080.exr", "tiled_cryptomatte.exr"})
    {
        const auto path = images / name;
        const auto expected = test_util::read_oiio<Imath::half>(path);
        // 48 x 40 tiles do not divide the file's 64 x 64 tiles: bands are their least common multiple of rows.
        for (const auto& tile : std::array<std::pair<size_t, size_t>, 2>{{{256, 256}, {48, 40}}})
        {
            for (const auto codec : {compressed::enums::codec::lz4, compressed::enums::codec::zstd_gpu})
            {
                if (gpu_skipped(codec))
                {
                    continue;
                }
                INFO(name, " codec ", compressed::enums::to_string(codec), " tile ", tile.first, "x", tile.second);
                auto image = compressed::image<Imath::half>::read(path, {}, tiled(codec, tile));
                CHECK(image.tile_width() == tile.first);
                const auto decompressed = image.get_decompressed();
                REQUIRE(decompressed.size() == expected.size());
                for (size_t c = 0; c < expected.size(); ++c)
                {
                    CHECK(bit_equal(decompressed[c], expected[c]));
                }
                const region area{.x = 33, .y = 17, .width = 101, .height = 99};
                CHECK(bit_equal(image.channel(3).get_decompressed(area), crop(expected[3], image.width(), area)));

                // An added channel takes the image's tiles.
                image.add_channel(expected[0], image.width(), image.height(), "extra");
                CHECK(image.channel("extra").tile_height() == tile.second);
            }
        }
    }

    const auto path = images / "multilayer_1920x1080.exr";
    auto image = compressed::image<float>::read(
        path,
        {.channel_indices = {0, 1, 2}},
        tiled(compressed::enums::codec::zstd, {200, 300}));
    const auto out = std::filesystem::temp_directory_path() / "compressed_image_tiled_write.exr";
    image.write(out);
    const auto written = test_util::read_oiio<float>(out);
    const auto original = image.get_decompressed();
    REQUIRE(written.size() == original.size());
    for (size_t c = 0; c < original.size(); ++c)
    {
        CHECK(bit_equal(written[c], original[c]));
    }
    std::filesystem::remove(out);
}


TEST_CASE("Invalid tile sizes and mismatched tiles are rejected")
{
    const std::vector<float> data(s_width * s_height, 1.0f);
    CHECK_THROWS_AS(compressed::channel<float>(data, s_width, s_height, {.tile_width = 64}), std::invalid_argument);
    CHECK_THROWS_AS(compressed::channel<float>(data, s_width, s_height, {.tile_height = 64}), std::invalid_argument);
    CHECK_THROWS_AS(
        compressed::channel<float>(data, s_width, s_height, {.tile_width = 0, .tile_height = 64}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        compressed::channel<float>(
            data,
            s_width,
            s_height,
            {.codec = compressed::enums::codec::lz4, .tile_width = 1 << 20, .tile_height = 1 << 20}),
        std::invalid_argument);

    compressed::image<float> image(
        std::vector<std::span<const float>>{data},
        s_width,
        s_height,
        {"R"},
        {.tile_width = 64, .tile_height = 64});
    CHECK_THROWS_AS(image.add_channel(compressed::channel<float>(data, s_width, s_height), "G"), std::invalid_argument);
    CHECK_THROWS_AS(
        image.add_channel(
            compressed::channel<float>(data, s_width, s_height, {.tile_width = 32, .tile_height = 64}),
            "G"),
        std::invalid_argument);
    image.add_channel(compressed::channel<float>(data, s_width, s_height, {.tile_width = 64, .tile_height = 64}), "G");
    CHECK(image.num_channels() == 2);
}


TEST_CASE("auto_tile_shape tiles only images whose 1 MB bands hold fewer than 64 rows")
{
    using compressed::detail::auto_tile_shape;
    using shape = std::pair<size_t, size_t>;
    constexpr shape bands{0, 0};
    // The three full frames of the benchmark corpus (width, height, channels).
    CHECK(auto_tile_shape(11608, 6997, 44, 4) == shape{3968, 64});
    CHECK(auto_tile_shape(6400, 3000, 32, 4) == shape{1664, 128});
    CHECK(auto_tile_shape(8000, 4500, 4, 4) == shape{512, 512});
    CHECK(auto_tile_shape(11608, 6997, 44, 2) == shape{3968, 128});
    CHECK(auto_tile_shape(8000, 4500, 4, 2) == bands);   // 65-row half bands stay bands
    CHECK(auto_tile_shape(6400, 3000, 32, 2) == bands);  // 81 rows
    CHECK(auto_tile_shape(11608, 6997, 44, 1) == bands); // 90 rows
    for (const size_t typesize : {1, 2, 4})
    {
        CHECK(auto_tile_shape(2048, 1152, 4, typesize) == bands);
        CHECK(auto_tile_shape(2048, 1280, 44, typesize) == bands);
    }
    CHECK(auto_tile_shape(5000, 40, 1, 4) == shape{5000, 40}); // shorter than a tile: one full-width tile
    // Every tile is 128-column aligned (or the full width) and one row of tiles of every channel fits 128 MB.
    for (const auto& [w, h, c] :
         std::array<std::array<size_t, 3>, 4>{{{11608, 6997, 44}, {6400, 3000, 32}, {8000, 4500, 4}, {16384, 9000, 3}}})
    {
        for (const size_t typesize : {1, 2, 4})
        {
            const auto [tw, th] = auto_tile_shape(w, h, c, typesize);
            if (tw == 0)
            {
                continue;
            }
            CHECK((tw % 128 == 0 || tw == w));
            CHECK(th * w * c * typesize <= std::max<size_t>(size_t{128} << 20, 64 * w * c * typesize));
        }
    }
}


TEST_CASE("Wide gpu images are tiled automatically, unless the chunk size or the tiles are set")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    constexpr size_t width = 8200;
    constexpr size_t height = 70;
    const auto source = make_pattern<float>(width * height, 5u);
    const compressed::params gpu{.codec = compressed::enums::codec::zstd_gpu};

    const compressed::channel<float> automatic(source, width, height, gpu);
    CHECK(automatic.tile_width() == 2816);
    CHECK(automatic.tile_height() == 70);
    CHECK(bit_equal(automatic.get_decompressed(), source));

    CHECK_FALSE(compressed::channel<float>(source, width, height, {.codec = compressed::enums::codec::zstd}).tiled());
    CHECK_FALSE(
        compressed::channel<float>(source, width, height, {.codec = gpu.codec, .chunk_bytes = 1 << 20}).tiled());
    CHECK_FALSE(
        compressed::channel<float>(source, width, height, {.codec = gpu.codec, .tile_width = 0, .tile_height = 0})
            .tiled());
    CHECK_FALSE(compressed::channel<float>(source, 1000, width * height / 1000, gpu).tiled());

    // An image picks one shape for all of its channels, and added channels take it.
    compressed::image<float> image(std::vector<std::span<const float>>{source, source}, width, height, {"R", "G"}, gpu);
    CHECK(image.tile_width() == automatic.tile_width());
    image.add_channel(source, width, height, "extra");
    CHECK(image.channel("extra").tile_width() == image.tile_width());
    // ...also when the image keeps bands.
    compressed::image<float> banded(
        std::vector<std::span<const float>>{source},
        width,
        height,
        {"R"},
        {.codec = gpu.codec, .tile_width = 0, .tile_height = 0});
    banded.add_channel(source, width, height, "extra");
    CHECK_FALSE(banded.channel("extra").tiled());
    CHECK(bit_equal(banded.channel("extra").get_decompressed(), source));
}


TEST_CASE("Tiles are cut and put back in the engine's copies: host, device and page-locked buffers agree")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    // Edge tiles on both sides, constant tiles of a value with unequal bytes (decoded as fills), and a 1-wide edge.
    const std::pair<size_t, size_t> tile{128, 64};
    constexpr size_t width = s_width;   // 4 tiles + 5 columns
    constexpr size_t height = s_height; // 4 tiles + 7 rows
    constexpr size_t tiles_x = 5;
    auto source = make_pattern<float>(width * height, 3u);
    for (size_t row = 0; row < 64; ++row)
    {
        std::fill_n(source.begin() + static_cast<std::ptrdiff_t>(row * width), 128, 1.5f);
    }
    const auto params = tiled(compressed::enums::codec::zstd_gpu, tile);

    const compressed::channel<float> host(source, width, height, params);
    const auto device_source = upload(source);
    const compressed::channel<float> device(
        device_span<const float>(device_source.get(), source.size()),
        width,
        height,
        params);
    auto pinned_source = compressed::cuda::make_host_mem<float>(source.size());
    std::copy(source.begin(), source.end(), pinned_source.get());
    const compressed::channel<float> pinned(
        std::span<const float>(pinned_source.get(), source.size()),
        width,
        height,
        params);

    // The padding is the same on every path (the last column, then the last row, repeated), so are the tiles; device
    // inputs only skip the constant-tile shortcut (their data is not host-readable).
    CHECK(host.compressed_bytes() == pinned.compressed_bytes());
    std::vector<float> a(host.chunk_elems());
    std::vector<float> b(host.chunk_elems());
    for (size_t idx = 0; idx < host.num_chunks(); ++idx)
    {
        INFO("tile ", idx);
        host.get_chunk(idx, a);
        device.get_chunk(idx, b);
        CHECK(bit_equal(a, b));
        const auto rect = compressed::region{
            .x = idx % tiles_x * tile.first,
            .y = idx / tiles_x * tile.second,
            .width = std::min(tile.first, width - idx % tiles_x * tile.first),
            .height = std::min(tile.second, height - idx / tiles_x * tile.second)};
        // Padding columns repeat the row's last pixel, padding rows the last row.
        size_t wrong = 0;
        for (size_t row = 0; row < tile.second; ++row)
        {
            for (size_t col = 0; col < tile.first; ++col)
            {
                const size_t x = rect.x + std::min(col, rect.width - 1);
                const size_t y = rect.y + std::min(row, rect.height - 1);
                wrong += std::memcmp(&a[row * tile.first + col], &source[y * width + x], sizeof(float)) != 0;
            }
        }
        CHECK(wrong == 0);
    }

    for (const auto* channel : {&host, &device, &pinned})
    {
        check_tiled(*channel, source, tile);
        auto pinned_output = compressed::cuda::make_host_mem<float>(source.size());
        channel->get_decompressed(std::span<float>(pinned_output.get(), source.size()));
        CHECK(std::memcmp(pinned_output.get(), source.data(), source.size() * sizeof(float)) == 0);
    }
}
