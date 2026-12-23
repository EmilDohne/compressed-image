#include <OpenImageIO/half.h>
#include <array>
#include <bit>
#include <compressed/image.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "doctest.h"
#include "util.h"


namespace
{
    template<typename T>
    using bits_t = compressed::blosc2::detail::colour_bits<T>;

    /// A smooth parent channel, a child that follows it plus small noise (so colour prediction pays), with the
    /// float IEEE edge patterns sprinkled into both.
    template<typename T>
    std::array<std::vector<T>, 3> colour_channels(const size_t width, const size_t height, const bool constant_parent)
    {
        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> noise(-2, 2);
        std::array<std::vector<T>, 3> out;
        for (auto& channel : out)
        {
            channel.resize(width * height);
        }
        for (size_t y = 0; y < height; ++y)
        {
            for (size_t x = 0; x < width; ++x)
            {
                const size_t i = y * width + x;
                // The parent is noisy, the children are the parent plus a little noise of their own.
                const double base =
                    constant_parent ? 40.0
                                    : 40.0 + 30.0 * std::sin(0.01 * static_cast<double>(x + 2 * y)) + 4 * noise(rng);
                for (size_t c = 0; c < 3; ++c)
                {
                    const double value =
                        c == 1 ? base
                               : base + 5.0 * static_cast<double>(c) + (noise(rng) / 2) * (constant_parent ? 8 : 1);
                    if constexpr (std::is_integral_v<T>)
                    {
                        out[c][i] = static_cast<T>(static_cast<int64_t>(value));
                    }
                    else
                    {
                        out[c][i] = static_cast<T>(static_cast<float>(value) * 0.125f);
                    }
                }
            }
        }
        if constexpr (!std::is_integral_v<T>)
        {
            // NaN payloads, +-Inf, -0.0, denormals, in the children and the parent.
            const std::array<bits_t<T>, 8> patterns =
                sizeof(T) == 2
                    ? std::array<bits_t<T>, 8>{0x7C01, 0xFE37, 0x7C00, 0xFC00, 0x8000, 0x0001, 0x83FF, 0x7FFF}
                    : std::array<bits_t<T>, 8>{
                          static_cast<bits_t<T>>(0x7F800001u),
                          static_cast<bits_t<T>>(0xFFC12345u),
                          static_cast<bits_t<T>>(0x7F800000u),
                          static_cast<bits_t<T>>(0xFF800000u),
                          static_cast<bits_t<T>>(0x80000000u),
                          static_cast<bits_t<T>>(0x00000001u),
                          static_cast<bits_t<T>>(0x807FFFFFu),
                          static_cast<bits_t<T>>(0x7FFFFFFFu)};
            for (size_t k = 0; k < 64; ++k)
            {
                const size_t i = (k * 7919) % (width * height);
                std::memcpy(static_cast<void*>(&out[k % 3][i]), &patterns[k % patterns.size()], sizeof(T));
            }
        }
        return out;
    }

    using test_util::bit_equal;
} // namespace


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Cpu colour prediction round-trips bit-exactly and shrinks correlated channels")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            for (const auto codec :
                 {compressed::enums::codec::zstd,
                  compressed::enums::codec::lz4,
                  compressed::enums::codec::lz4hc,
                  compressed::enums::codec::blosclz})
            {
                // Odd width and height, several chunks and a short last one.
                for (const bool constant_parent : {false, true})
                {
                    const size_t width = 1031;
                    const size_t height = 67;
                    const auto data = colour_channels<T>(width, height, constant_parent);
                    std::vector<std::span<const T>> spans(data.begin(), data.end());
                    const compressed::params with{.codec = codec, .chunk_bytes = 64 * 1024};
                    const compressed::params without{.codec = codec, .chunk_bytes = 64 * 1024, .cross_channel = false};
                    compressed::image<T> predicted(spans, width, height, {"R", "G", "B"}, with);
                    compressed::image<T> plain(spans, width, height, {"R", "G", "B"}, without);

                    const auto decoded = predicted.get_decompressed();
                    REQUIRE(decoded.size() == 3);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        CHECK(bit_equal(decoded[c], data[c]));
                        // A single channel decodes on its own (the parent comes along).
                        CHECK(bit_equal(predicted.channel(c).get_decompressed(), data[c]));
                        // Chunk by chunk too.
                        size_t offset = 0;
                        for (size_t k = 0; k < predicted.channel(c).num_chunks(); ++k)
                        {
                            std::vector<T> chunk(predicted.channel(c).chunk_elems(k));
                            predicted.channel(c).get_chunk(k, std::span<T>(chunk));
                            CHECK(bit_equal(chunk, std::span<const T>(data[c]).subspan(offset, chunk.size())));
                            offset += chunk.size();
                        }
                    }
                    if (!constant_parent && std::is_integral_v<T>)
                    {
                        CHECK(predicted.compressed_bytes() < plain.compressed_bytes());
                    }
                }
            }
        });
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Cpu colour chunks are marked and refuse to decode without their parent")
{
    using T = uint16_t;
    const size_t width = 1031;
    const size_t height = 13;
    const auto data = colour_channels<T>(width, height, false);
    auto context = compressed::detail::create_compression_context<T>(
        compressed::enums::codec::zstd,
        std::thread::hardware_concurrency(),
        5,
        64 * 1024,
        0,
        width);
    auto& cctx = std::get<compressed::cpu_compression_context>(context).compression_ctx;
    const size_t bytes = width * height * sizeof(T);
    compressed::detail::schunk<T> parent(64 * 1024, bytes);
    parent.resize(1);
    parent.set_chunk(cctx, std::span<const T>(data[1]), 0, false);
    compressed::detail::schunk<T> child(64 * 1024, bytes);
    child.resize(1);
    child.set_chunk_from_parent(cctx, std::span<const T>(data[0]), std::span<const T>(data[1]), parent, 0);
    const auto* chunk = child.cpu_chunk_at(0);
    REQUIRE(chunk->parent);
    CHECK(compressed::blosc2::detail::chunk_colour(std::span<const std::byte>(chunk->data(), chunk->size())));
    CHECK_FALSE(
        compressed::blosc2::detail::chunk_colour(
            std::span<const std::byte>(parent.cpu_chunk_at(0)->data(), parent.cpu_chunk_at(0)->size())));

    auto dctx = compressed::blosc2::create_decompression_context(1);
    std::vector<T> out(width * height);
    child.chunk(dctx.get(), std::span<T>(out), 0);
    CHECK(bit_equal(out, data[0]));

    // The bytes alone (an older reader, or a lost link) must not decode as the channel.
    const compressed::detail::cpu_chunk orphan(chunk->begin(), chunk->end());
    CHECK_THROWS(compressed::detail::decompress_chunk(dctx.get(), std::span<T>(out), orphan));
}
