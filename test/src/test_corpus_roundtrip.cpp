#include "doctest.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <OpenImageIO/half.h>

#include <compressed/image.h>
#include <compressed/cuda/compression.h>

#include "util.h"

// Lossless gate for performance work: every codec x type must reproduce OIIO's decode bit-for-bit (memcmp, so NaN
// payloads and -0.0 count). Runs over the A/B corpus when COMPRESSED_BENCH_IMAGES points at it, skipped otherwise.

namespace
{
    template <typename T>
    bool bit_equal(const std::vector<T>& a, const std::vector<T>& b)
    {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
    }

    // Plain loops + INFO instead of SUBCASEs: same-named subcases inside a loop over files make doctest's
    // re-entry traversal run away (two small files never finished), and each re-entry re-read every file.
    constexpr std::array s_codecs = {
        compressed::enums::codec::blosclz, compressed::enums::codec::lz4, compressed::enums::codec::lz4hc,
        compressed::enums::codec::zstd, compressed::enums::codec::lz4_gpu, compressed::enums::codec::snappy_gpu,
        compressed::enums::codec::zstd_gpu, compressed::enums::codec::deflate_gpu,
        compressed::enums::codec::gdeflate_gpu, compressed::enums::codec::cascaded_gpu
    };

    template <typename T>
    void roundtrip_file(const std::filesystem::path& path)
    {
        // COMPRESSED_ROUNDTRIP_CODECS narrows the codecs by substring (e.g. "_gpu") for quick per-candidate gates.
        const char* codec_filter = std::getenv("COMPRESSED_ROUNDTRIP_CODECS");
        const auto expected = test_util::read_oiio<T>(path);
        for (const auto codec : s_codecs)
        {
            if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
            {
                continue;
            }
            if (codec_filter && *codec_filter &&
                std::string_view(compressed::enums::to_string(codec)).find(codec_filter) == std::string_view::npos)
            {
                continue;
            }
            auto decompressed = compressed::image<T>::read(path, {}, {.codec = codec}).get_decompressed();
            REQUIRE(decompressed.size() == expected.size());
            for (size_t c = 0; c < expected.size(); ++c)
            {
                INFO(path.filename().string(), " <", typeid(T).name(), "> ", compressed::enums::to_string(codec),
                     " channel ", c);
                CHECK(bit_equal(decompressed[c], expected[c]));
            }
        }
    }

    /// Bit patterns every float pipeline must preserve: +-0, +-Inf, several NaN payloads, denormals, extremes.
    template <typename Bits>
    std::vector<Bits> edge_case_bits()
    {
        if constexpr (sizeof(Bits) == 4)
        {
            return {
                0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u, 0x7F800001u,
                0x7FBFFFFFu, 0xFFC12345u, 0x00000001u, 0x807FFFFFu, 0x00400000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
                0x00800000u, 0x80800000u, 0x3F800000u, 0xBF800000u
            };
        }
        else
        {
            return {
                0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7DFF, 0xFE34, 0x0001, 0x83FF, 0x0200,
                0x7BFF, 0xFBFF, 0x0400, 0x8400, 0x3C00, 0xBC00
            };
        }
    }

    template <typename T, typename Bits>
    void gpu_edge_cases()
    {
        // Enough elements for multiple nvcomp blocks, cycling through the edge values with some smooth data
        // mixed in so the delta stages see both jumps and runs.
        const auto bits = edge_case_bits<Bits>();
        std::vector<T> input(3 * compressed::s_default_block_bytes / sizeof(T) + 17);
        for (size_t i = 0; i < input.size(); ++i)
        {
            const Bits b = (i % 3 == 0) ? static_cast<Bits>(i) : bits[i % bits.size()];
            std::memcpy(static_cast<void*>(&input[i]), &b, sizeof(T));
        }

        for (const auto codec : {
                 compressed::enums::codec::lz4_gpu, compressed::enums::codec::snappy_gpu,
                 compressed::enums::codec::zstd_gpu, compressed::enums::codec::deflate_gpu,
                 compressed::enums::codec::gdeflate_gpu, compressed::enums::codec::cascaded_gpu
             })
        {
            INFO("codec ", compressed::enums::to_string(codec));
            auto ctx = compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_block_bytes);
            auto compressor_var = compressed::cuda::make_compressor<T>(codec);
            std::visit(
                [&](auto& compressor)
                {
                    auto chunk = compressor.compress(std::span<const T>(input), ctx);
                    std::vector<T> output(input.size());
                    compressor.decompress(chunk, std::span<T>(output));
                    CHECK(bit_equal(output, input));
                },
                compressor_var
            );
        }
    }
}


TEST_CASE("Corpus round-trip is bit-exact for every codec and type")
{
    const char* dir = std::getenv("COMPRESSED_BENCH_IMAGES");
    if (!dir || !*dir || !std::filesystem::exists(dir))
    {
        MESSAGE("COMPRESSED_BENCH_IMAGES not set, skipping corpus round-trip");
        return;
    }

    for (const auto& entry : std::filesystem::directory_iterator(dir))
    {
        if (entry.path().extension() != ".exr")
        {
            continue;
        }
        roundtrip_file<uint8_t>(entry.path());
        roundtrip_file<uint16_t>(entry.path());
        roundtrip_file<uint32_t>(entry.path());
        roundtrip_file<Imath::half>(entry.path());
        roundtrip_file<float>(entry.path());
    }
}


TEST_CASE("GPU float pipelines preserve IEEE edge-case bit patterns")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    gpu_edge_cases<float, uint32_t>();
    gpu_edge_cases<Imath::half, uint16_t>();
}


namespace
{
    template <typename T>
    void gpu_filter_roundtrip()
    {
        using enum compressed::cuda::enums::filter;
        using U = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;
        // Random bits (every sign / NaN / INT_MIN residual) interleaved with runs and smooth ramps; the odd
        // length leaves a tail that bitshuffle must pass through.
        std::vector<T> input(2 * compressed::s_default_block_bytes / sizeof(T) + 45);
        uint64_t state = 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < input.size(); ++i)
        {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            U bits{0};
            switch (i % 4)
            {
            case 0: bits = static_cast<U>(state >> 33); break;
            case 1: bits = static_cast<U>(i); break;
            case 2: bits = static_cast<U>(U{1} << (sizeof(U) * 8 - 1)); break; // INT_MIN residuals for signmag
            default: break;
            }
            std::memcpy(&input[i], &bits, sizeof(T));
        }

        const std::vector<std::vector<compressed::cuda::gpu_filter>> pipelines = {
            {{zigzag}}, {{signmag}}, {{bitshuffle}}, {{delta}, {zigzag}, {bitshuffle}},
            {{delta}, {signmag}, {bitshuffle}}, {{delta}, {signmag}, {shuffle}},
            {{med}}, {{hilbert}}, {{med}, {signmag}, {hilbert}, {bitshuffle}},
        };
        const auto codec = compressed::enums::codec::zstd_gpu;
        // A scanline width that is no multiple of the med strip or the hilbert tile, and a partial last row.
        constexpr size_t row_stride = 200;
        auto ctx = compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_block_bytes, row_stride);
        auto compressor_var = compressed::cuda::make_compressor<T>(codec);
        for (const auto& filters : pipelines)
        {
            INFO("pipeline starting ", compressed::cuda::enums::to_string(filters.front().type), " of ",
                 filters.size(), " typesize ", sizeof(T));
            std::visit(
                [&](auto& compressor)
                {
                    auto chunk = compressor.compress(std::span<const T>(input), ctx, filters);
                    std::vector<T> output(input.size());
                    compressor.decompress(chunk, std::span<T>(output));
                    CHECK(bit_equal(output, input));
                },
                compressor_var
            );
        }
    }
}


TEST_CASE("zigzag, signmag, bitshuffle, med and hilbert round-trip every bit pattern")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    gpu_filter_roundtrip<uint8_t>();
    gpu_filter_roundtrip<uint16_t>();
    gpu_filter_roundtrip<uint32_t>();
    gpu_filter_roundtrip<float>();
}


namespace
{
    /// The compressed bytes of a gpu chunk, downloaded.
    template <typename T>
    std::vector<std::byte> chunk_bytes(const compressed::cuda::compressed_chunk<T>& chunk)
    {
        std::vector<std::byte> bytes(chunk.csize());
        if (!bytes.empty())
        {
            compressed::cuda::cuda_api::instance().memcpy(
                bytes.data(), chunk.compressed_data.get(), bytes.size(), cudaMemcpyDeviceToHost);
        }
        return bytes;
    }

    /// Batched compression (one filter launch per batch, segment tables) must write exactly the chunks per-chunk
    /// compression writes - that is the compressed format - for every filter, and batched decompression of chunks with
    /// different pipelines in one call must restore every input.
    template <typename T>
    void batched_filters_match_per_chunk()
    {
        using enum compressed::cuda::enums::filter;
        using U = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;
        constexpr size_t row_stride = 200;
        // Two equal full chunks, a partial one with fewer than 64 rows (hilbert identity) and a last row cut short,
        // one of exactly 64 rows, and one whose tail is no multiple of 32 elements (bitshuffle copies it through).
        const std::vector<size_t> lengths = {row_stride * 150, row_stride * 150, row_stride * 37 + 13, row_stride * 64,
                                             777};
        std::vector<std::vector<T>> inputs;
        uint64_t state = 0x2545F4914F6CDD1Dull;
        for (const size_t length : lengths)
        {
            std::vector<T> input(length);
            for (size_t i = 0; i < length; ++i)
            {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                U bits{0};
                switch (i % 3)
                {
                case 0: bits = static_cast<U>(state >> 40); break;
                case 1: bits = static_cast<U>(i / 7); break;
                default: bits = static_cast<U>((i % row_stride) * 3); break;
                }
                std::memcpy(static_cast<void*>(&input[i]), &bits, sizeof(T));
            }
            inputs.push_back(std::move(input));
        }
        const std::vector<std::span<const T>> spans(inputs.begin(), inputs.end());

        std::vector<std::vector<compressed::cuda::gpu_filter>> pipelines = {
            {{delta}}, {{xordelta}}, {{zigzag}}, {{signmag}}, {{shuffle}}, {{shuffle}, {bytedelta}}, {{bitshuffle}},
            {{med}}, {{hilbert}}, {{delta}, {signmag}, {bitshuffle}}, {{med}, {zigzag}, {hilbert}, {bitshuffle}},
        };
        if constexpr (sizeof(T) >= 2)
        {
            pipelines.push_back({{fmap}});
            pipelines.push_back({{fmap}, {med}, {signmag}, {hilbert}, {bitshuffle}});
        }

        const auto codec = compressed::enums::codec::zstd_gpu;
        auto ctx = compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_block_bytes, row_stride);
        auto compressor_var = compressed::cuda::make_compressor<T>(codec);
        std::visit(
            [&](auto& compressor)
            {
                std::vector<compressed::cuda::compressed_chunk<T>> all_chunks;
                for (const auto& filters : pipelines)
                {
                    INFO("pipeline starting ", compressed::cuda::enums::to_string(filters.front().type), " of ",
                         filters.size(), " typesize ", sizeof(T));
                    auto batched = compressor.compress_batch(std::span<const std::span<const T>>(spans), ctx, 0, filters);
                    REQUIRE(batched.size() == spans.size());
                    for (size_t i = 0; i < spans.size(); ++i)
                    {
                        INFO("input ", i, " of ", lengths[i], " elements");
                        const auto single = compressor.compress(spans[i], ctx, filters);
                        CHECK(batched[i].compressed_block_sizes == single.compressed_block_sizes);
                        CHECK(chunk_bytes(batched[i]) == chunk_bytes(single));
                        all_chunks.push_back(std::move(batched[i]));
                    }
                }

                // Every pipeline's chunks in one batched call: the backward pass groups them by pipeline.
                std::vector<const compressed::cuda::compressed_chunk<T>*> chunk_ptrs;
                std::vector<std::vector<T>> outputs;
                for (const auto& chunk : all_chunks)
                {
                    chunk_ptrs.push_back(&chunk);
                    outputs.emplace_back(chunk.size());
                }
                const std::vector<std::span<T>> output_spans(outputs.begin(), outputs.end());
                compressor.decompress_batch(
                    std::span<const compressed::cuda::compressed_chunk<T>* const>(chunk_ptrs),
                    std::span<const std::span<T>>(output_spans));
                for (size_t k = 0; k < outputs.size(); ++k)
                {
                    INFO("chunk ", k, " (pipeline ", k / inputs.size(), ", input ", k % inputs.size(), ")");
                    CHECK(bit_equal(outputs[k], inputs[k % inputs.size()]));
                }
            },
            compressor_var
        );
    }
}


TEST_CASE("Vector API skips only constant chunks of zero bits")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    // Chunks of 16 rows: +0.0 (skipped: the vector is already zero), -0.0 and 1.5 (constant, must be written), a ramp,
    // 2.0 except its very last element, and NaNs whose payloads differ (neither of the last two is constant).
    // Bitwise comparison, so a -0.0 left as +0.0 or a wrongly detected constant fails.
    constexpr size_t width = 256;
    constexpr size_t rows = 16;
    constexpr size_t chunk = width * rows;
    std::vector<float> input(chunk * 6, 0.0f);
    std::fill(input.begin() + chunk, input.begin() + 2 * chunk, -0.0f);
    std::fill(input.begin() + 2 * chunk, input.begin() + 3 * chunk, 1.5f);
    for (size_t i = 3 * chunk; i < 4 * chunk; ++i)
    {
        input[i] = static_cast<float>(i) * 0.25f;
    }
    std::fill(input.begin() + 4 * chunk, input.begin() + 5 * chunk, 2.0f);
    input[5 * chunk - 1] = std::nextafter(2.0f, 3.0f);
    for (size_t i = 5 * chunk; i < 6 * chunk; ++i)
    {
        const uint32_t nan = 0x7FC00000u | (i == 6 * chunk - 1 ? 1u : 0u);
        std::memcpy(&input[i], &nan, sizeof(float));
    }
    const size_t height = input.size() / width;
    compressed::channel<float> channel(
        std::span<const float>(input), width, height,
        {.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = chunk * sizeof(float)}
    );
    REQUIRE(channel.num_chunks() == 6);
    CHECK(bit_equal(channel.get_decompressed(), input));

    std::vector<std::span<const float>> spans = {std::span<const float>(input), std::span<const float>(input)};
    compressed::image<float> image(
        spans, width, height, {},
        {.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = width * rows * sizeof(float)}
    );
    for (const auto& decompressed : image.get_decompressed())
    {
        CHECK(bit_equal(decompressed, input));
    }
}


TEST_CASE("Page-locked inputs and outputs round-trip through the direct DMA path")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    constexpr size_t width = 300;
    constexpr size_t height = 700;
    constexpr size_t count = width * height;
    std::vector<float> pageable(count);
    for (size_t i = 0; i < count; ++i)
    {
        pageable[i] = (i / width) % 50 == 0 ? 0.0f : std::sin(static_cast<float>(i) * 0.01f);  // some constant chunks
    }
    auto pinned_input = compressed::cuda::make_host_mem<float>(count);
    std::copy(pageable.begin(), pageable.end(), pinned_input.get());
    REQUIRE(compressed::cuda::cuda_api::instance().is_pinned_host_pointer(pinned_input.get()));
    REQUIRE_FALSE(compressed::cuda::cuda_api::instance().is_pinned_host_pointer(pageable.data()));

    for (const auto codec : {compressed::enums::codec::zstd_gpu, compressed::enums::codec::lz4_gpu})
    {
        INFO("codec ", compressed::enums::to_string(codec));
        const std::vector<std::span<const float>> from_pinned = {std::span<const float>(pinned_input.get(), count)};
        const std::vector<std::span<const float>> from_pageable = {std::span<const float>(pageable)};
        const auto chunk_size = width * 64 * sizeof(float);
        compressed::image<float> image(from_pinned, width, height, {}, {.codec = codec, .chunk_bytes = chunk_size});
        compressed::image<float> reference(from_pageable, width, height, {}, {.codec = codec, .chunk_bytes = chunk_size});
        CHECK(image.compressed_bytes() == reference.compressed_bytes());

        auto pinned_output = compressed::cuda::make_host_mem<float>(count);
        const std::vector<std::span<float>> outputs = {std::span<float>(pinned_output.get(), count)};
        image.get_decompressed(std::span<const std::span<float>>(outputs));
        CHECK(std::memcmp(pinned_output.get(), pageable.data(), count * sizeof(float)) == 0);
    }
}


TEST_CASE("Batched filter launches write the per-chunk bytes and round-trip mixed pipelines")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    batched_filters_match_per_chunk<uint8_t>();
    batched_filters_match_per_chunk<uint16_t>();
    batched_filters_match_per_chunk<uint32_t>();
    batched_filters_match_per_chunk<float>();
    batched_filters_match_per_chunk<Imath::half>();
}
