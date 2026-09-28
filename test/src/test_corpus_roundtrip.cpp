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
            auto decompressed = compressed::image<T>::read(path, 0, codec).get_decompressed();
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
        std::vector<T> input(3 * compressed::s_default_blocksize / sizeof(T) + 17);
        for (size_t i = 0; i < input.size(); ++i)
        {
            const Bits b = (i % 3 == 0) ? static_cast<Bits>(i) : bits[i % bits.size()];
            std::memcpy(&input[i], &b, sizeof(T));
        }

        for (const auto codec : {
                 compressed::enums::codec::lz4_gpu, compressed::enums::codec::snappy_gpu,
                 compressed::enums::codec::zstd_gpu, compressed::enums::codec::deflate_gpu,
                 compressed::enums::codec::gdeflate_gpu, compressed::enums::codec::cascaded_gpu
             })
        {
            INFO("codec ", compressed::enums::to_string(codec));
            auto ctx = compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_blocksize);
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
        std::vector<T> input(2 * compressed::s_default_blocksize / sizeof(T) + 45);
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
        auto ctx = compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_blocksize, row_stride);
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
