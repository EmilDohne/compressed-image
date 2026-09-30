#include "doctest.h"

#include <ranges>
#include <span>
#include <vector>
#include <algorithm>
#include <thread>
#include <numeric>

#define _COMPRESSED_PROFILE 1
#include <compressed/blosc2/schunk.h>
#include <compressed/blosc2/wrapper.h>

#include "util.h"
#include "compressed/channel.h"


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Schunk: initialize with chunk size")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            compressed::detail::schunk<T> super_chunk(128, 4096);

            auto ctx = compressed::blosc2::create_decompression_context(std::thread::hardware_concurrency());

            auto compression_ctx = compressed::cpu_compression_context{
                .compression_ctx = nullptr,
                .decompression_ctx = std::move(ctx),
                .nthreads = std::thread::hardware_concurrency()
            };

            // this schunk is empty so we expect no items
            auto decompressed = super_chunk.to_uncompressed(compression_ctx);
            CHECK(decompressed.size() == 0);
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Schunk: initialize with data")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            std::vector<T> data(4096);
            std::iota(data.begin(), data.end(), T{0});

            auto ctx = compressed::channel<T>::create_compression_context(
                compressed::enums::codec::lz4,
                std::thread::hardware_concurrency(),
                9,
                128,
                0
            );
            compressed::detail::schunk<T> super_chunk(std::span<const T>(data), 64, 256, std::move(ctx));

            auto decomp_ctx = compressed::channel<T>::create_compression_context(
                compressed::enums::codec::lz4,
                std::thread::hardware_concurrency(),
                9,
                128,
                0
            );
            SUBCASE("Check decompressed")
            {
                // We expect the same number of elements
                auto decompressed = super_chunk.to_uncompressed(
                    std::get<compressed::cpu_compression_context>(decomp_ctx)
                );
                CHECK(decompressed.size() == 4096);
                CHECK(decompressed == data);
            }
            SUBCASE("Get chunk")
            {
                auto chunk = super_chunk.chunk(std::get<compressed::cpu_compression_context>(decomp_ctx), size_t{0});
                CHECK(chunk.size() == 256 / sizeof(T));
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Schunk: get gpu chunk by nvcomp context")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            std::vector<T> data(4096);
            std::iota(data.begin(), data.end(), T{0});

            auto ctx = compressed::channel<T>::create_compression_context(
                compressed::enums::codec::zstd_gpu, 1, 9, 128, 0
            );
            const auto nvcomp_ctx = std::get<compressed::gpu_compression_context>(ctx).ctx;
            compressed::detail::schunk<T> super_chunk(std::span<const T>(data), 64, 256, std::move(ctx));

            // Previously recursed into itself; must return exactly the first chunk.
            auto chunk = super_chunk.chunk(nvcomp_ctx, size_t{0});
            REQUIRE(chunk.size() == 256 / sizeof(T));
            CHECK(std::equal(chunk.begin(), chunk.end(), data.begin()));
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Schunk: an empty schunk validates and rejects every index")
{
    compressed::detail::schunk<float> super_chunk(32768, 1024 * 1024);
    CHECK_NOTHROW(super_chunk.validate_chunk_sizes());

    compressed::detail::lazy_schunk<float> lazy(0.0f, 0, 32768, 1024 * 1024);
    REQUIRE(lazy.num_chunks() == 0);
    CHECK_NOTHROW(lazy.validate_chunk_sizes());
    CHECK_THROWS_AS(lazy.chunk_bytes(0), std::out_of_range);
    CHECK_THROWS_AS(lazy.chunk(nullptr, 0), std::out_of_range);
}
