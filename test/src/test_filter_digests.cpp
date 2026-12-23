#include <algorithm>
#include <compressed/cuda/compression.h>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "doctest.h"

// The filters' output bytes are the stored format: a filter writing different bytes for the same input makes chunks
// compressed before the change decode wrong. These digests pin every length-preserving filter's forward output (and
// its round trip) over a fixed input, independently of nvcomp.

namespace
{
    uint64_t fnv1a(const std::byte* data, const size_t bytes, uint64_t hash)
    {
        for (size_t i = 0; i < bytes; ++i)
        {
            hash = (hash ^ static_cast<uint64_t>(data[i])) * 0x100000001b3ull;
        }
        return hash;
    }

    std::vector<std::byte> download(const std::byte* device, const size_t bytes)
    {
        std::vector<std::byte> host(bytes);
        compressed::cuda::cuda_api::instance().memcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost);
        return host;
    }
} // namespace


TEST_CASE("Every filter writes the pinned bytes and round-trips")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    using compressed::cuda::enums::filter;
    // Rows of 130 elements (a 128-column med strip plus a remainder): a multi-tile chunk, a partial last row, 65 rows.
    constexpr size_t width = 130;
    const std::vector<size_t> elements = {width * 70, width * 3 + 7, width * 65};
    const std::map<std::pair<filter, size_t>, uint64_t> expected = {
        {{filter::bytedelta, 1}, 0x9dc9f538e6a18908ull},  {{filter::bytedelta, 2}, 0x27e3426f8b22375eull},
        {{filter::bytedelta, 4}, 0x1289d8023f80e7daull},  {{filter::bytedelta, 8}, 0x3fbc81f2321c5a03ull},
        {{filter::delta, 1}, 0x9dc9f538e6a18908ull},      {{filter::delta, 2}, 0x699d7ee5e4c89888ull},
        {{filter::delta, 4}, 0x03e1d75f08ee6394ull},      {{filter::delta, 8}, 0x8d5434b93ec2dad0ull},
        {{filter::xordelta, 1}, 0x561c88d8db92bf08ull},   {{filter::xordelta, 2}, 0x576fef5a7803d1f5ull},
        {{filter::xordelta, 4}, 0xa4834a4b00da1ca8ull},   {{filter::xordelta, 8}, 0x9903e10f19d63f29ull},
        {{filter::shuffle, 1}, 0xdaa8cdd5b33fee17ull},    {{filter::shuffle, 2}, 0xad0287a8c7f5495bull},
        {{filter::shuffle, 4}, 0xfcb867581d11ee1eull},    {{filter::shuffle, 8}, 0x32805df5180e3ea1ull},
        {{filter::fmap, 2}, 0x91e970738602f671ull},       {{filter::fmap, 4}, 0x9ca5ed9d34a68c78ull},
        {{filter::fmap, 8}, 0x1dced9f50929b20dull},       {{filter::zigzag, 1}, 0xe8f60e06dbe0a45eull},
        {{filter::zigzag, 2}, 0x6c99406dd1739be4ull},     {{filter::zigzag, 4}, 0x1f96d23374099e59ull},
        {{filter::zigzag, 8}, 0x702a63f6d2abb4ecull},     {{filter::signmag, 1}, 0xaee12adf4258f6ecull},
        {{filter::signmag, 2}, 0xc2258152fd9d485eull},    {{filter::signmag, 4}, 0x46d0f80fbe2bf15bull},
        {{filter::signmag, 8}, 0xaa5215c524b48fe6ull},    {{filter::bitshuffle, 1}, 0xa54ca5f3fd493b1dull},
        {{filter::bitshuffle, 2}, 0x1b2d7ed02b074cffull}, {{filter::bitshuffle, 4}, 0x19084b6a68b5ee1bull},
        {{filter::bitshuffle, 8}, 0xe005c5e84eb6aa74ull}, {{filter::med, 1}, 0xe5a6346b6bb32fc3ull},
        {{filter::med, 2}, 0x0427f49b6853fd93ull},        {{filter::med, 4}, 0x1c608e5e6d2a90aeull},
        {{filter::med, 8}, 0x608d4e8bc3099279ull},        {{filter::hilbert, 1}, 0x2e7c4722bcc0e79bull},
        {{filter::hilbert, 2}, 0xb1180bf8f6c8d16full},    {{filter::hilbert, 4}, 0xc22e01e6ff0a41a0ull},
        {{filter::hilbert, 8}, 0xa1b8aa723ffede41ull},    {{filter::f2h, 4}, 0x9032970d24ff8388ull},
        {{filter::med2, 1}, 0xea16be8fd71ebdebull},       {{filter::med2, 2}, 0x7613286cd927c7d8ull},
        {{filter::med2, 4}, 0x9204828e0d067697ull},       {{filter::med2, 8}, 0x19e3a17d1c9dc79aull},
        {{filter::q255, 2}, 0x1a9325615f8bbbb9ull},       {{filter::q255, 4}, 0x9efe2e6721708725ull},
        {{filter::q65535, 2}, 0x670d43093712f731ull},     {{filter::q65535, 4}, 0x289e952923d4374bull},
    };

    std::map<std::pair<filter, size_t>, uint64_t> actual;
    for (const auto& info : compressed::cuda::enums::s_filters)
    {
        if (info.type == filter::planepack)
        {
            continue;
        }
        for (const size_t typesize : {size_t{1}, size_t{2}, size_t{4}, size_t{8}})
        {
            const bool supported = info.type == filter::fmap  ? typesize != 1
                                   : info.type == filter::f2h ? typesize == 4
                                   : info.type == filter::q255 || info.type == filter::q65535
                                       ? typesize == 2 || typesize == 4
                                       : true;
            if (!supported)
            {
                continue;
            }
            INFO(info.name, " typesize ", typesize);
            std::vector<size_t> offsets;
            std::vector<size_t> lengths;
            size_t total = 0;
            for (const size_t n : elements)
            {
                offsets.push_back(total);
                lengths.push_back(n * typesize);
                total += (n * typesize + 255) / 256 * 256;
            }
            // Smooth ramps with low-bit noise, a constant row every 7 rows and the occasional spike.
            std::vector<std::byte> input(total);
            uint64_t state = 0x9E3779B97F4A7C15ull;
            for (size_t s = 0; s < elements.size(); ++s)
            {
                for (size_t i = 0; i < elements[s]; ++i)
                {
                    state = state * 6364136223846793005ull + 1442695040888963407ull;
                    const size_t row = i / width;
                    uint64_t value = row % 7 == 3 ? 0x3F800000ull : (i % width) * 37 + row * 11 + (state >> 61);
                    if ((state >> 40) % 97 == 0)
                    {
                        value = state;
                    }
                    for (size_t b = 0; b < typesize; ++b)
                    {
                        input[offsets[s] + i * typesize + b] = static_cast<std::byte>(value >> (8 * b));
                    }
                }
            }

            auto a = compressed::cuda::make_device_buffer<std::byte>(total);
            auto b = compressed::cuda::make_device_buffer<std::byte>(total);
            auto& api = compressed::cuda::cuda_api::instance();
            api.memcpy(a.get(), input.data(), total, cudaMemcpyHostToDevice);
            const compressed::cuda::segment_table table(offsets, lengths);
            const auto batch = [&](const std::byte* from, std::byte* to)
            {
                return compressed::cuda::abi::filter_batch{
                    .input = from,
                    .output = to,
                    .segments = table.device(),
                    .typesize = typesize,
                    .row_stride = width,
                    .stream = cudaStreamPerThread,
                };
            };
            const bool ran = compressed::cuda::detail::with_plugin(
                {info.type},
                [&](const auto& plugin)
                {
                    REQUIRE(plugin.available());
                    plugin.forward(batch(a.get(), b.get()));
                    api.stream_synchronize(cudaStreamPerThread);
                    const auto forward = download(b.get(), total);
                    uint64_t hash = 0xcbf29ce484222325ull;
                    for (size_t s = 0; s < offsets.size(); ++s)
                    {
                        hash = fnv1a(forward.data() + offsets[s], lengths[s], hash);
                    }
                    actual[{info.type, typesize}] = hash;
                    plugin.backward(batch(b.get(), a.get()));
                    api.stream_synchronize(cudaStreamPerThread);
                    return true;
                });
            REQUIRE(ran);
            const auto restored = download(a.get(), total);
            for (size_t s = 0; s < offsets.size(); ++s)
            {
                CHECK(
                    std::equal(
                        restored.begin() + static_cast<std::ptrdiff_t>(offsets[s]),
                        restored.begin() + static_cast<std::ptrdiff_t>(offsets[s] + lengths[s]),
                        input.begin() + static_cast<std::ptrdiff_t>(offsets[s])));
            }
        }
    }

    std::string table_text;
    for (const auto& [key, hash] : actual)
    {
        table_text += std::format(
            "        {{{{filter::{}, {}}}, 0x{:016x}ull}},\n",
            compressed::cuda::enums::to_string(key.first),
            key.second,
            hash);
    }
    INFO("actual digests:\n", table_text);
    CHECK(actual == expected);
}
