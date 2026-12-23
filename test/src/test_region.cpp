#include <OpenImageIO/half.h>
#include <array>
#include <compressed/cuda/compression.h>
#include <compressed/image.h>
#include <cstring>
#include <vector>

#include "doctest.h"
#include "util.h"

// Region reads must return exactly the pixels a full decompression holds in that rectangle, bit for bit, for every
// codec, pixel type and chunk layout: regions inside one chunk, across chunk boundaries, full-width bands (decoded
// straight into the output), single pixels, rows, columns and the bottom-right corner.

namespace
{
    using compressed::region;
    using compressed::cuda::device_span;

    constexpr size_t s_width = 517;
    constexpr size_t s_height = 263;
    // About 31 rows of float per chunk, so most regions cross several chunks and the last chunk is partial.
    constexpr size_t s_chunk_size = 65536;
    constexpr size_t s_block_size = 16384;

    constexpr std::array s_codecs = {
        compressed::enums::codec::lz4,
        compressed::enums::codec::zstd,
        compressed::enums::codec::lz4_gpu,
        compressed::enums::codec::zstd_gpu,
        compressed::enums::codec::snappy_gpu,
        compressed::enums::codec::deflate_gpu,
        compressed::enums::codec::cascaded_gpu};

    const std::array s_regions = {
        region{.x = 0, .y = 0, .width = s_width, .height = s_height}, // everything
        region{.x = 0, .y = 40, .width = s_width, .height = 100},     // full-width band, partly direct
        region{.x = 13, .y = 29, .width = 200, .height = 77},         // interior, across chunks
        region{.x = 0, .y = 5, .width = 1, .height = s_height - 5},   // a column
        region{.x = 100, .y = 31, .width = 300, .height = 1},         // a row
        region{.x = 516, .y = 262, .width = 1, .height = 1},          // the last pixel
        region{.x = 400, .y = 200, .width = 117, .height = 63},       // bottom-right corner, partial last chunk
        region{.x = 7, .y = 7, .width = 0, .height = 10},             // empty
    };

    /// Ramp with noise and raw bit patterns (NaN payloads, -0 for floats).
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

    /// The pixels of `area` cut out of a full `width`-wide channel.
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
        if (count > 0)
        {
            compressed::cuda::cuda_api::instance()
                .memcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost);
        }
        return host;
    }

    /// Every region of `channel` (host and, with a gpu, device outputs) against a crop of `expected`.
    template<typename T>
    void check_regions(const compressed::channel<T>& channel, const std::vector<T>& expected)
    {
        for (const auto& area : s_regions)
        {
            INFO("region ", area.x, ",", area.y, " ", area.width, "x", area.height);
            const auto want = crop(expected, channel.width(), area);
            CHECK(bit_equal(channel.get_decompressed(area), want));

            if (!compressed::cuda::is_available() || area.size() == 0)
            {
                continue;
            }
            auto device = compressed::cuda::make_device_buffer<T>(area.size());
            channel.get_decompressed(area, device_span<T>(device.get(), area.size()));
            CHECK(bit_equal(download(device.get(), area.size()), want));

            auto device_async = compressed::cuda::make_device_buffer<T>(area.size());
            channel.get_decompressed(area, device_span<T>(device_async.get(), area.size()), cudaStreamPerThread);
            compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
            CHECK(bit_equal(download(device_async.get(), area.size()), want));
        }
    }

    template<typename T>
    void channel_regions()
    {
        const auto source = make_pattern<T>(s_width * s_height, 77u);
        for (const auto codec : s_codecs)
        {
            if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
            {
                continue;
            }
            INFO("codec ", compressed::enums::to_string(codec), " type ", typeid(T).name());
            const compressed::channel<T> channel(
                source,
                s_width,
                s_height,
                {.codec = codec, .block_bytes = s_block_size, .chunk_bytes = s_chunk_size});
            check_regions(channel, source);
        }
    }
} // namespace


TEST_CASE("Region reads match a crop of the full channel")
{
    channel_regions<uint8_t>();
    channel_regions<uint16_t>();
    channel_regions<uint32_t>();
    channel_regions<Imath::half>();
    channel_regions<float>();
}


TEST_CASE("Region reads of lazy channels, and of chunks that are not whole scanlines")
{
    const auto source = make_pattern<float>(s_width * s_height, 5u);
    for (const auto codec : {compressed::enums::codec::lz4, compressed::enums::codec::zstd_gpu})
    {
        if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
        {
            continue;
        }
        INFO("codec ", compressed::enums::to_string(codec));

        // Half of the chunks set, the others still lazy (a constant).
        auto lazy = compressed::channel<float>::full(
            s_width,
            s_height,
            -0.0f,
            {.codec = codec, .block_bytes = s_block_size, .chunk_bytes = s_chunk_size});
        auto expected = std::vector<float>(s_width * s_height, -0.0f);
        for (size_t idx = 0; idx < lazy.num_chunks(); idx += 2)
        {
            const size_t begin = idx * lazy.chunk_elems();
            const auto piece = std::span<const float>(source).subspan(begin, lazy.chunk_elems(idx));
            lazy.set_chunk(idx, piece);
            std::copy(piece.begin(), piece.end(), expected.begin() + static_cast<std::ptrdiff_t>(begin));
        }
        check_regions(lazy, expected);
        // The whole-channel decode of a gpu channel whose lazy chunks are cpu chunks.
        const auto whole = lazy.get_decompressed();
        CHECK(std::memcmp(whole.data(), expected.data(), whole.size() * sizeof(float)) == 0);
    }

    // 1000 elements per chunk: chunk boundaries fall in the middle of the 517-pixel rows.
    auto unaligned = compressed::channel<float>(
        compressed::schunk_var<float>(compressed::detail::lazy_schunk<float>(1.5f, s_width * s_height, 4096, 4000)),
        s_width,
        s_height);
    auto expected = std::vector<float>(s_width * s_height, 1.5f);
    for (size_t idx = 1; idx < unaligned.num_chunks(); idx += 3)
    {
        const size_t begin = idx * unaligned.chunk_elems();
        const auto piece = std::span<const float>(source).subspan(begin, unaligned.chunk_elems(idx));
        unaligned.set_chunk(idx, piece);
        std::copy(piece.begin(), piece.end(), expected.begin() + static_cast<std::ptrdiff_t>(begin));
    }
    check_regions(unaligned, expected);
}


TEST_CASE("Region reads larger than one decode window")
{
    // 72 MB of uint32: more than one s_region_window_bytes window of 1 MB chunks.
    constexpr size_t width = 4300;
    constexpr size_t height = 4400;
    const auto source = make_pattern<uint32_t>(width * height, 3u);
    for (const auto codec : {compressed::enums::codec::lz4, compressed::enums::codec::zstd_gpu})
    {
        if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
        {
            continue;
        }
        INFO("codec ", compressed::enums::to_string(codec));
        const compressed::channel<uint32_t> channel(source, width, height, {.codec = codec, .chunk_bytes = 1 << 20});
        for (const auto area :
             {region{.x = 0, .y = 0, .width = width, .height = height},
              region{.x = 1, .y = 3, .width = width - 2, .height = height - 4}})
        {
            CHECK(bit_equal(channel.get_decompressed(area), crop(source, width, area)));
            if (compressed::cuda::is_available())
            {
                auto device = compressed::cuda::make_device_buffer<uint32_t>(area.size());
                channel.get_decompressed(area, device_span<uint32_t>(device.get(), area.size()));
                CHECK(bit_equal(download(device.get(), area.size()), crop(source, width, area)));
            }
        }
    }
}


TEST_CASE("Region reads of an image, and invalid regions")
{
    const std::vector<std::vector<uint16_t>> channels = {
        make_pattern<uint16_t>(s_width * s_height, 1u),
        std::vector<uint16_t>(s_width * s_height, 0x1234),
        make_pattern<uint16_t>(s_width * s_height, 2u),
    };
    for (const auto codec : {compressed::enums::codec::zstd, compressed::enums::codec::lz4_gpu})
    {
        if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
        {
            continue;
        }
        INFO("codec ", compressed::enums::to_string(codec));
        const compressed::image<uint16_t> image(
            channels,
            s_width,
            s_height,
            {"R", "G", "B"},
            {.codec = codec, .chunk_bytes = s_chunk_size});
        const region area{.x = 30, .y = 50, .width = 111, .height = 99};

        const auto decompressed = image.get_decompressed(area);
        REQUIRE(decompressed.size() == channels.size());
        for (size_t idx = 0; idx < channels.size(); ++idx)
        {
            CHECK(bit_equal(decompressed[idx], crop(channels[idx], s_width, area)));
        }

        std::vector<std::vector<uint16_t>> buffers(channels.size(), std::vector<uint16_t>(area.size()));
        std::vector<std::span<uint16_t>> spans(buffers.begin(), buffers.end());
        image.get_decompressed(area, std::span<const std::span<uint16_t>>(spans));
        CHECK(bit_equal(buffers[2], crop(channels[2], s_width, area)));

        if (compressed::cuda::is_available())
        {
            std::vector<compressed::cuda::cuda_device_buffer<uint16_t>> device;
            std::vector<device_span<uint16_t>> device_spans;
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                device.push_back(compressed::cuda::make_device_buffer<uint16_t>(area.size()));
                device_spans.emplace_back(device.back().get(), area.size());
            }
            image.get_decompressed(area, std::span<const device_span<uint16_t>>(device_spans));
            for (size_t idx = 0; idx < channels.size(); ++idx)
            {
                CHECK(bit_equal(download(device[idx].get(), area.size()), crop(channels[idx], s_width, area)));
            }
        }

        const auto& channel = image.channel("R");
        std::vector<uint16_t> buffer(area.size());
        CHECK_THROWS_AS(
            channel.get_decompressed(region{.x = 500, .y = 0, .width = 18, .height = 1}),
            std::out_of_range);
        CHECK_THROWS_AS(channel.get_decompressed(region{.x = 0, .y = 263, .width = 1, .height = 1}), std::out_of_range);
        CHECK_THROWS_AS(
            channel.get_decompressed(region{.x = SIZE_MAX, .y = 0, .width = 2, .height = 1}),
            std::out_of_range);
        CHECK_THROWS_AS(
            channel.get_decompressed(region{.x = 0, .y = 0, .width = 10, .height = 10}, std::span<uint16_t>(buffer)),
            std::invalid_argument);
        CHECK_THROWS_AS(
            image.get_decompressed(area, std::span<const std::span<uint16_t>>(spans.data(), 2)),
            std::invalid_argument);
    }
}


TEST_CASE("Image region reads batch every channel, any channel subset, partial cpu decode")
{
    // Default chunk sizes too: cpu codecs then hold the whole channel in one chunk, so small regions take the partial
    // (blosc2 getitem) decode, the 64 KB chunks the full one.
    std::vector<region> regions(s_regions.begin(), s_regions.end());
    uint32_t state = 11u;
    const auto next = [&](const size_t bound)
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<size_t>(state >> 8) % bound;
    };
    for (size_t i = 0; i < 24; ++i)
    {
        const size_t x = next(s_width);
        const size_t y = next(s_height);
        regions.push_back(region{.x = x, .y = y, .width = 1 + next(s_width - x), .height = 1 + next(s_height - y)});
    }
    const std::vector<std::vector<float>> channels = {
        make_pattern<float>(s_width * s_height, 1u),
        std::vector<float>(s_width * s_height, -0.0f),
        make_pattern<float>(s_width * s_height, 2u),
        make_pattern<float>(s_width * s_height, 3u),
    };
    for (const auto codec : s_codecs)
    {
        if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
        {
            continue;
        }
        for (const std::optional<size_t> chunk : {std::optional<size_t>{s_chunk_size}, std::optional<size_t>{}})
        {
            INFO("codec ", compressed::enums::to_string(codec), " chunk ", chunk.value_or(0));
            const compressed::image<float> image(
                channels,
                s_width,
                s_height,
                {"R", "G", "B", "A"},
                {.codec = codec, .chunk_bytes = chunk});
            const std::vector<size_t> subset = {3, 1, 0};
            for (const auto& area : regions)
            {
                INFO("region ", area.x, ",", area.y, " ", area.width, "x", area.height);
                std::vector<std::vector<float>> buffers(subset.size(), std::vector<float>(area.size()));
                std::vector<std::span<float>> spans(buffers.begin(), buffers.end());
                image.get_decompressed(area, std::span<const size_t>(subset), std::span<const std::span<float>>(spans));
                const auto all = image.get_decompressed(area);
                for (size_t k = 0; k < subset.size(); ++k)
                {
                    CHECK(bit_equal(buffers[k], crop(channels[subset[k]], s_width, area)));
                }
                for (size_t idx = 0; idx < channels.size(); ++idx)
                {
                    CHECK(bit_equal(all[idx], crop(channels[idx], s_width, area)));
                }
                if (!compressed::cuda::is_available() || area.size() == 0)
                {
                    continue;
                }
                std::vector<compressed::cuda::cuda_device_buffer<float>> device;
                std::vector<device_span<float>> device_spans;
                for (size_t k = 0; k < subset.size(); ++k)
                {
                    device.push_back(compressed::cuda::make_device_buffer<float>(area.size()));
                    device_spans.emplace_back(device.back().get(), area.size());
                }
                image.get_decompressed(
                    area,
                    std::span<const size_t>(subset),
                    std::span<const device_span<float>>(device_spans),
                    cudaStreamPerThread);
                compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                for (size_t k = 0; k < subset.size(); ++k)
                {
                    CHECK(bit_equal(download(device[k].get(), area.size()), crop(channels[subset[k]], s_width, area)));
                }
            }
        }
    }
}
