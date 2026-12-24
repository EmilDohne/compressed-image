#include <algorithm>
#include <bit>
#include <compressed/blosc2/schunk.h>
#include <compressed/blosc2/wrapper.h>
#include <compressed/channel.h>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "doctest.h"
#include "half.h"
#include "util.h"


// ##########################################################################
// ##########################################################################
TEST_CASE(
    "Initialize channel from incorrect schunk" * doctest::no_breaks(true) * doctest::no_output(true) *
    doctest::should_fail(true))
{
    auto schunk = compressed::detail::schunk<uint8_t>();
    auto channel = compressed::channel<uint8_t>(std::move(schunk), 1, 1);
}


// ##########################################################################
// ##########################################################################
TEST_CASE(
    "Initialize channel from incorrect span" * doctest::no_breaks(true) * doctest::no_output(true) *
    doctest::should_fail(true))
{
    auto vec = std::vector<uint8_t>(50);
    auto channel = compressed::channel<uint8_t>(std::span<uint8_t>(vec), 1, 1);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Empty channel creation")
{
    auto vec = std::vector<uint8_t>(0);

    auto channel = compressed::channel<uint8_t>(std::span<uint8_t>(vec), 0, 0);

    CHECK(channel.uncompressed_bytes() == 0);
    CHECK(channel.width() == 0);
    CHECK(channel.height() == 0);

    auto decompressed = channel.get_decompressed();
    CHECK(decompressed.size() == 0);
}

// ##########################################################################
// ##########################################################################
TEST_CASE("Roundtrip channel creation")
{
    auto vec = std::vector<uint8_t>(50);
    std::iota(vec.begin(), vec.end(), 0);

    auto channel = compressed::channel<uint8_t>(std::span<uint8_t>(vec), 10, 5);
    auto roundtripped = channel.get_decompressed();

    CHECK(vec == roundtripped);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Roundtrip channel creation larger than chunksize")
{
    auto vec = std::vector<uint8_t>(8192);
    std::iota(vec.begin(), vec.end(), 0);

    auto channel = compressed::channel<uint8_t>(
        std::span<uint8_t>(vec),
        128,
        64,
        {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 128, .chunk_bytes = 4096});
    auto roundtripped = channel.get_decompressed();

    CHECK(vec == roundtripped);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Channel get attributes")
{
    auto vec = std::vector<uint8_t>(50);
    auto channel = compressed::channel<uint8_t>(
        std::span<uint8_t>(vec),
        10,
        5,
        {.codec = compressed::enums::codec::blosclz, .level = 9});

    CHECK(channel.width() == 10);
    CHECK(channel.height() == 5);
    CHECK(channel.codec() == compressed::enums::codec::blosclz);
    CHECK(channel.uncompressed_bytes() == 50);
    CHECK(channel.num_chunks() == 1);
}

// ##########################################################################
// ##########################################################################
TEST_CASE("Channel iterate")
{
    auto vec = std::vector<uint16_t>(128, 255);
    auto channel = compressed::channel<uint16_t>(std::span<uint16_t>(vec), 16, 8);

    SUBCASE("Read")
    {
        size_t count = 0;

        for (auto chunk_span : channel)
        {
            for (auto& pixel : chunk_span)
            {
                CHECK(pixel == 255);
                ++count;
            }
        }

        CHECK(count == vec.size());
    }

    SUBCASE("Modify")
    {
        for (auto chunk_span : channel)
        {
            for (auto& pixel : chunk_span)
            {
                pixel = 128;
            }
        }

        for (auto chunk_span : channel)
        {
            for (auto& pixel : chunk_span)
            {
                CHECK(pixel == 128);
            }
        }

        auto decompressed = channel.get_decompressed();
        test_util::check_vector_verbose(decompressed, static_cast<uint16_t>(128));
    }
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Channel iterate multiple chunks")
{
    auto vec = std::vector<uint16_t>(128);
    std::iota(vec.begin(), vec.end(), uint16_t{0});

    auto channel = compressed::channel<uint16_t>(
        std::span<uint16_t>(vec),
        16,
        8,
        {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 64, .chunk_bytes = 64});

    size_t count = 0;
    for (auto chunk_span : channel)
    {
        for (auto& pixel : chunk_span)
        {
            pixel = 42;
            ++count;
        }
    }

    CHECK(count == vec.size());

    auto decompressed = channel.get_decompressed();
    CHECK(decompressed.size() == vec.size());
    CHECK(std::ranges::all_of(decompressed, [](auto value) { return value == 42; }));
}


// ##########################################################################
// ##########################################################################
namespace
{
    /// \brief Write `values` to `channel` through the iterator, then compare the channel with them.
    template<typename T>
    void write_through_iterator(compressed::channel<T>& channel, const std::vector<T>& values)
    {
        size_t offset = 0;
        for (auto chunk_span : channel)
        {
            std::ranges::copy(std::span(values).subspan(offset, chunk_span.size()), chunk_span.begin());
            offset += chunk_span.size();
        }
        CHECK(offset == values.size());
        CHECK(channel.get_decompressed() == values);

        offset = 0;
        bool equal = true;
        for (auto chunk_span : channel)
        {
            equal = equal && std::ranges::equal(chunk_span, std::span(values).subspan(offset, chunk_span.size()));
            offset += chunk_span.size();
        }
        CHECK(equal);
    }
} // namespace

TEST_CASE("Channel iterate across windows")
{
    // 80 MB, which is more than s_iterator_window_bytes. The last chunk is partial.
    constexpr size_t width = 4096;
    constexpr size_t height = 5000;
    std::vector<uint32_t> original(width * height);
    std::vector<uint32_t> modified(width * height);
    for (size_t i = 0; i < original.size(); ++i)
    {
        original[i] = static_cast<uint32_t>(i * 2654435761u) >> (i % 29);
        modified[i] = static_cast<uint32_t>(i / 3);
    }

    SUBCASE("cpu")
    {
        auto channel = compressed::channel<uint32_t>(
            std::span<uint32_t>(original),
            width,
            height,
            {.codec = compressed::enums::codec::lz4});
        write_through_iterator(channel, modified);
    }

    SUBCASE("gpu")
    {
        if (!compressed::cuda::is_available())
        {
            MESSAGE("CUDA unavailable, skipping");
            return;
        }
        auto channel = compressed::channel<uint32_t>(
            std::span<uint32_t>(original),
            width,
            height,
            {.codec = compressed::enums::codec::zstd_gpu});
        write_through_iterator(channel, modified);
    }

    SUBCASE("gpu lazy")
    {
        if (!compressed::cuda::is_available())
        {
            MESSAGE("CUDA unavailable, skipping");
            return;
        }
        auto channel =
            compressed::channel<uint32_t>::full(width, height, 7, {.codec = compressed::enums::codec::zstd_gpu});
        write_through_iterator(channel, modified);
    }
}


namespace
{
    /// \brief Reading a lazy channel and its chunks must return the bits of `fill`.
    template<typename T, typename Bits>
    void check_lazy_fill_bits(const T fill)
    {
        auto channel = compressed::channel<T>::full(64, 64, fill);
        const auto expected = std::bit_cast<Bits>(fill);
        for (const auto value : channel.get_decompressed())
        {
            REQUIRE(std::bit_cast<Bits>(value) == expected);
        }
        std::vector<T> chunk(channel.chunk_elems(0));
        channel.get_chunk(0, std::span<T>(chunk));
        CHECK(std::bit_cast<Bits>(chunk.front()) == expected);
    }
} // namespace


// ##########################################################################
// ##########################################################################
TEST_CASE("Channel iterators don't reuse the memory of a chunk that is still in use")
{
    auto vec = std::vector<uint16_t>(320);
    std::iota(vec.begin(), vec.end(), uint16_t{0});
    auto channel = compressed::channel<uint16_t>(
        std::span<uint16_t>(vec),
        16,
        20,
        {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 64, .chunk_bytes = 64});
    REQUIRE(channel.num_chunks() == 10);

    std::vector<std::shared_ptr<const void>> owners;
    std::vector<std::span<uint16_t>> chunks;
    for (auto it = channel.begin(); it != channel.end(); ++it)
    {
        auto chunk = *it;
        for (auto& pixel : chunk)
        {
            ++pixel;
        }
        chunks.emplace_back(chunk.data(), chunk.size());
        owners.push_back(it.chunk_owner());
    }

    std::vector<uint16_t> kept;
    for (const auto& chunk : chunks)
    {
        kept.insert(kept.end(), chunk.begin(), chunk.end());
    }
    for (auto& value : vec)
    {
        ++value;
    }
    CHECK(kept == vec);
    CHECK(channel.get_decompressed() == vec);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Channel iterators store the modified chunks before the end")
{
    auto channel = compressed::channel<uint16_t>::zeros(
        16,
        20,
        {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 64, .chunk_bytes = 64});

    auto it = channel.begin();
    for (int chunk = 0; chunk < 3; ++chunk)
    {
        std::ranges::fill(*it, uint16_t{7});
        ++it;
    }
    std::ranges::fill(*it, uint16_t{7});

    std::vector<uint16_t> buffer(channel.chunk_elems());
    it.wait_for_stores();
    channel.get_chunk(2, std::span<uint16_t>(buffer));
    CHECK(std::ranges::all_of(buffer, [](auto value) { return value == 7; }));

    it.store();
    const auto decompressed = channel.get_decompressed();
    CHECK(std::ranges::count(decompressed, uint16_t{7}) == 4 * 32);

    // The iteration can continue after this.
    ++it;
    std::ranges::fill(*it, uint16_t{8});
    it.store();
    CHECK(std::ranges::count(channel.get_decompressed(), uint16_t{8}) == 32);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Lazy channels keep the exact bits of their fill value")
{
    // Comparing -0.0 and NaNs by value does not work, so compare the bits.
    check_lazy_fill_bits<float, uint32_t>(-0.0f);
    check_lazy_fill_bits<float, uint32_t>(std::bit_cast<float>(0x7fc01234u));
    check_lazy_fill_bits<Imath::half, uint16_t>(Imath::half(-0.0f));
}


// ##########################################################################
// ##########################################################################
TEST_CASE("get_chunk reads the lazy chunks of a gpu-codec channel")
{
    // Lazy chunks are cpu chunks for every codec.
    auto channel = compressed::channel<float>::full(64, 64, 1.5f, {.codec = compressed::enums::codec::zstd_gpu});
    std::vector<float> chunk(channel.chunk_elems(0));
    channel.get_chunk(0, std::span<float>(chunk));
    CHECK(std::ranges::all_of(chunk, [](const float value) { return value == 1.5f; }));
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Invalid block sizes, chunk sizes and gpu devices are rejected")
{
    constexpr size_t width = 64;
    constexpr size_t height = 64;
    const std::vector<float> data(width * height, 1.0f);
    const auto make = [&](const compressed::enums::codec codec,
                          const std::optional<size_t> block_size,
                          const std::optional<size_t> chunk_size,
                          const std::optional<int> gpu_device = std::nullopt)
    {
        return compressed::channel<float>(
            std::span<const float>(data),
            width,
            height,
            {.codec = codec, .block_bytes = block_size, .chunk_bytes = chunk_size, .gpu_device = gpu_device});
    };
    CHECK_THROWS_AS(make(compressed::enums::codec::lz4, 0, std::nullopt), std::invalid_argument);
    CHECK_THROWS_AS(make(compressed::enums::codec::lz4, std::nullopt, size_t{1} << 31), std::invalid_argument);
    CHECK_THROWS_AS(
        compressed::channel<float>(std::span<const float>(data), width, height, {.level = 10}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        compressed::channel<float>::full(
            width,
            height,
            1.0f,
            {.codec = compressed::enums::codec::lz4, .block_bytes = 0}),
        std::invalid_argument);
    // This is checked with and without a gpu.
    CHECK_THROWS_AS(make(compressed::enums::codec::zstd_gpu, 0, std::nullopt), std::invalid_argument);

    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping the gpu device checks");
        return;
    }
    const int devices = compressed::cuda::device_count();
    CHECK_THROWS_AS(make(compressed::enums::codec::zstd_gpu, std::nullopt, std::nullopt, -1), std::invalid_argument);
    CHECK_THROWS_AS(
        make(compressed::enums::codec::zstd_gpu, std::nullopt, std::nullopt, devices),
        std::invalid_argument);
    const auto channel = make(compressed::enums::codec::zstd_gpu, std::nullopt, std::nullopt, devices - 1);
    CHECK(channel.get_decompressed() == data);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("A lazy schunk of the wrong size is rejected with invalid_argument")
{
    compressed::detail::lazy_schunk<float> lazy(0.0f, 10, 32768, 1024 * 1024);
    CHECK_THROWS_AS(compressed::channel<float>(std::move(lazy), 4, 4), std::invalid_argument);
}


// ##########################################################################
// ##########################################################################
TEST_CASE("Channel iterators are single-pass, and iterating a const channel compresses nothing back")
{
    // Copies of an iterator share their state, so these are input iterators.
    using iterator = compressed::channel<float>::iterator;
    using const_iterator = compressed::channel<float>::const_iterator;
    static_assert(std::input_iterator<iterator> && !std::forward_iterator<iterator>);
    static_assert(std::input_iterator<const_iterator> && !std::forward_iterator<const_iterator>);

    // A lazy channel only needs a few bytes per chunk until one is modified.
    constexpr size_t width = 256;
    auto channel = compressed::channel<float>::zeros(
        width,
        256,
        {.codec = compressed::enums::codec::lz4, .chunk_bytes = width * sizeof(float) * 16});
    REQUIRE(channel.num_chunks() == 16);
    const auto lazy_bytes = channel.compressed_bytes();

    size_t chunks = 0;
    for (const auto chunk : std::as_const(channel))
    {
        CHECK(std::ranges::all_of(chunk, [](const float value) { return value == 0.0f; }));
        ++chunks;
    }
    CHECK(chunks == 16);
    CHECK(channel.compressed_bytes() == lazy_bytes);

    // Iterating the mutable channel does compress every chunk.
    for ([[maybe_unused]] auto chunk : channel)
    {
    }
    CHECK(channel.compressed_bytes() != lazy_bytes);
}
