#include <OpenImageIO/half.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <compressed/cuda/compression.h>
#include <compressed/image.h>
#include <cstring>
#include <limits>
#include <vector>

#include "doctest.h"
#include "util.h"

// Cross-channel prediction (plugins/cross) with every way to predict three channels from each other, for every gpu
// type.

namespace
{
    using compressed::cuda::chunk_group;
    using compressed::cuda::compressed_chunk;

    using test_util::bit_equal;

    template<typename T>
    using bits_t = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;

    /// \brief Three channels of a ramp with a little noise. Each has the edge cases of its type at different places.
    template<typename T>
    std::array<std::vector<T>, 3> make_triple(const size_t count, const uint64_t seed)
    {
        using U = bits_t<T>;
        std::array<std::vector<T>, 3> out;
        uint64_t state = seed;
        const auto next = [&]
        {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return state >> 33;
        };
        for (size_t c = 0; c < 3; ++c)
        {
            out[c].resize(count);
        }
        std::vector<U> specials;
        if constexpr (std::is_integral_v<T>)
        {
            specials = {0, std::numeric_limits<U>::max(), static_cast<U>(U{1} << (sizeof(U) * 8 - 1)), 1};
        }
        else if constexpr (sizeof(T) == 4)
        {
            specials = {0x7FC00001u, 0xFFC12345u, 0x7F800000u, 0xFF800000u, 0x80000000u, 0x00000001u, 0x807FFFFFu};
        }
        else
        {
            specials = {0x7E01u, 0xFE3Fu, 0x7C00u, 0xFC00u, 0x8000u, 0x0001u, 0x83FFu};
        }
        for (size_t i = 0; i < count; ++i)
        {
            const double base = static_cast<double>(i % 997) * 0.25;
            for (size_t c = 0; c < 3; ++c)
            {
                const double v = base + static_cast<double>(next() % 7) * 0.125 + static_cast<double>(c);
                if constexpr (std::is_integral_v<T>)
                {
                    out[c][i] = static_cast<T>(static_cast<uint64_t>(v * 4.0));
                }
                else
                {
                    out[c][i] = static_cast<T>(static_cast<float>(c == 2 ? -v : v));
                }
                if ((i + 31 * c) % 211 == 0)
                {
                    const U bits = specials[(i / 211 + c) % specials.size()];
                    std::memcpy(static_cast<void*>(&out[c][i]), &bits, sizeof(T));
                }
            }
        }
        return out;
    }

    /// \brief Every way to assign a parent to 3 channels without a cycle, where -1 is no parent.
    std::vector<std::array<int8_t, 3>> all_modes()
    {
        std::vector<std::array<int8_t, 3>> modes;
        for (int combo = 0; combo < 27; ++combo)
        {
            std::array<int8_t, 3> p{};
            int rest = combo;
            for (int c = 0; c < 3; ++c)
            {
                const int choice = rest % 3;
                rest /= 3;
                p[c] = static_cast<int8_t>(choice == 0 ? -1 : (c + choice) % 3);
            }
            bool acyclic = true;
            for (int c = 0; c < 3; ++c)
            {
                int node = c;
                for (int step = 0; step < 3 && node >= 0; ++step)
                {
                    node = p[node];
                }
                acyclic = acyclic && node < 0;
            }
            if (acyclic)
            {
                modes.push_back(p);
            }
        }
        return modes;
    }

    /// \brief Write `bits` to the first position from `from` on that the check for half values does not sample, so
    /// `data` still counts as half data.
    void place_unsampled(std::vector<float>& data, size_t from, const uint32_t bits)
    {
        using sampler = compressed::cuda::detail::compressor<float>;
        const auto view = compressed::cuda::pitched_span<const float>::contiguous(data.data(), data.size());
        REQUIRE(sampler::is_halfable(view));
        for (size_t i = from; i < data.size(); ++i)
        {
            const float old = data[i];
            std::memcpy(&data[i], &bits, sizeof(float));
            if (sampler::is_halfable(view))
            {
                return;
            }
            data[i] = old;
        }
        FAIL("no unsampled position");
    }

    template<typename T, typename Compressor>
    std::vector<std::vector<T>> decode(
        const Compressor& compressor,
        const std::vector<const compressed_chunk<T>*>& chunks)
    {
        std::vector<std::vector<T>> outputs;
        for (const auto* chunk : chunks)
        {
            outputs.emplace_back(chunk->size());
        }
        const std::vector<std::span<T>> spans(outputs.begin(), outputs.end());
        compressor.decompress_batch(
            std::span<const compressed_chunk<T>* const>(chunks),
            std::span<const std::span<T>>(spans));
        return outputs;
    }

    template<typename T>
    void every_mode_roundtrips()
    {
        constexpr size_t width = 300;
        constexpr size_t count = width * 70 + 17; // With a partial last row.
        const auto triple = make_triple<T>(count, 0x1234 + sizeof(T));
        const std::vector<std::span<const T>> spans(triple.begin(), triple.end());
        const auto codec = compressed::enums::codec::zstd_gpu;
        const auto ctx =
            compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_block_bytes, width);
        auto compressor_var = compressed::cuda::make_compressor<T>(codec);
        std::visit(
            [&](auto& compressor)
            {
                for (const auto& mode : all_modes())
                {
                    INFO("typesize ", sizeof(T), " parents ", int(mode[0]), " ", int(mode[1]), " ", int(mode[2]));
                    const std::vector<chunk_group> groups = {{.chunks = {0, 1, 2}, .parents = mode}};
                    auto chunks =
                        compressor
                            .compress_batch(std::span<const std::span<const T>>(spans), ctx, 0, std::nullopt, groups);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        CHECK(static_cast<bool>(chunks[c].parent) == (mode[c] >= 0));
                    }

                    // All of them together, each one alone and a single chunk.
                    const auto all = decode<T>(compressor, {&chunks[0], &chunks[1], &chunks[2]});
                    for (size_t c = 0; c < 3; ++c)
                    {
                        CHECK(bit_equal(all[c], triple[c]));
                        CHECK(bit_equal(decode<T>(compressor, {&chunks[c]})[0], triple[c]));
                        std::vector<T> single(count);
                        compressor.decompress(chunks[c], std::span<T>(single));
                        CHECK(bit_equal(single, triple[c]));
                    }

                    // Into device memory with the children first.
                    std::vector<compressed::cuda::cuda_device_buffer_async<T>> device;
                    std::vector<compressed::cuda::device_span<T>> device_spans;
                    for (size_t c = 0; c < 3; ++c)
                    {
                        device.push_back(compressed::cuda::make_device_buffer_async<T>(count));
                        device_spans.emplace_back(device.back().get(), count);
                    }
                    const std::vector<const compressed_chunk<T>*> reversed = {&chunks[2], &chunks[1], &chunks[0]};
                    const std::vector<compressed::cuda::device_span<T>> reversed_spans = {
                        device_spans[2],
                        device_spans[1],
                        device_spans[0]};
                    compressor.decompress_batch(
                        std::span<const compressed_chunk<T>* const>(reversed),
                        std::span<const compressed::cuda::device_span<T>>(reversed_spans));
                    for (size_t c = 0; c < 3; ++c)
                    {
                        std::vector<T> host(count);
                        device[c].to_host(std::span<T>(host));
                        compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        CHECK(bit_equal(host, triple[c]));
                    }

                    // The children keep the data of their parents alive.
                    auto child = std::move(chunks[2]);
                    chunks.clear();
                    CHECK(bit_equal(decode<T>(compressor, {&child})[0], triple[2]));
                }
            },
            compressor_var);
    }
} // namespace


TEST_CASE("Cross-channel prediction round-trips every mode, type and IEEE edge pattern")
{
    if (!compressed::cuda::is_available() || !compressed::cuda::cross::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    every_mode_roundtrips<uint8_t>();
    every_mode_roundtrips<uint16_t>();
    every_mode_roundtrips<uint32_t>();
    every_mode_roundtrips<Imath::half>();
    every_mode_roundtrips<float>();
}


TEST_CASE("Cross-channel groups survive batch splits and skip constant members")
{
    if (!compressed::cuda::is_available() || !compressed::cuda::cross::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    constexpr size_t width = 256;
    constexpr size_t count = width * 64;
    // Group a is grey except for one value.
    auto a = make_triple<float>(count, 7);
    a[1] = a[0];
    a[2] = a[0];
    a[2][5] = -2.0f;
    const auto b = make_triple<float>(count, 8);
    const std::vector<float> constant(count, 3.5f);
    // An unrelated channel, the two groups and a constant channel, which is a member of the second group.
    const std::vector<std::vector<float>> inputs = {b[0], a[0], a[1], constant, a[2], b[1]};
    const std::vector<std::span<const float>> spans(inputs.begin(), inputs.end());
    const std::vector<chunk_group> groups = {{.chunks = {1, 2, 4}}, {.chunks = {5, 3, 0}}};
    const auto codec = compressed::enums::codec::zstd_gpu;
    const auto ctx =
        compressed::cuda::make_compression_context<float>(codec, 0, compressed::s_default_block_bytes, width);
    auto compressor_var = compressed::cuda::make_compressor<float>(codec);
    const auto settings = compressed::cuda::get_gpu_settings();
    std::visit(
        [&](auto& compressor)
        {
            // With a batch size of one byte every input is compressed on its own, except for the members of a group.
            auto chunks =
                compressor.compress_batch(std::span<const std::span<const float>>(spans), ctx, 1, std::nullopt, groups);
            CHECK((chunks[1].parent || chunks[2].parent || chunks[4].parent));
            CHECK_FALSE((chunks[0].parent || chunks[3].parent || chunks[5].parent));
            // By default the parent of a channel is never predicted itself.
            CHECK(
                static_cast<int>(static_cast<bool>(chunks[1].parent)) + static_cast<bool>(chunks[2].parent) +
                    static_cast<bool>(chunks[4].parent) ==
                2);
            for (const auto& chunk : chunks)
            {
                CHECK_FALSE((chunk.parent && chunk.parent->parent));
            }

            auto tiny = settings;
            tiny.decompress_batch_bytes = 1;
            compressed::cuda::set_gpu_settings(tiny);
            std::vector<const compressed_chunk<float>*> ptrs;
            for (const auto& chunk : chunks)
            {
                ptrs.push_back(&chunk);
            }
            const auto outputs = decode<float>(compressor, ptrs);
            compressed::cuda::set_gpu_settings(settings);
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                INFO("input ", i);
                CHECK(bit_equal(outputs[i], inputs[i]));
            }
        },
        compressor_var);
}


TEST_CASE("Images predict colour groups found by channel name and decode single channels")
{
    const auto groups = compressed::detail::colour_groups(
        std::vector<std::string>{
            "R",
            "G",
            "B",
            "A",
            "VRayAO.R",
            "VRayAO.G",
            "VRayAO.B",
            "N.X",
            "N.Z",
            "N.Y",
            "foo.r",
            "foo.g",
            "P.x",
            "P.y",
            "P.z"});
    REQUIRE(groups.size() == 4);
    CHECK(groups[0] == std::array<size_t, 3>{0, 1, 2});
    CHECK(groups[1] == std::array<size_t, 3>{7, 9, 8});
    CHECK(groups[2] == std::array<size_t, 3>{12, 13, 14});
    CHECK(groups[3] == std::array<size_t, 3>{4, 5, 6});

    if (!compressed::cuda::is_available() || !compressed::cuda::cross::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    constexpr size_t width = 512;
    constexpr size_t height = 300;
    const auto triple = make_triple<float>(width * height, 99);
    const std::vector<float> alpha(width * height, 1.0f);
    const std::vector<std::span<const float>> channels = {triple[0], triple[1], triple[2], alpha};
    for (const bool cross : {true, false})
    {
        INFO("cross_channel ", cross);
        compressed::image<float> image(
            channels,
            width,
            height,
            {"R", "G", "B", "A"},
            {.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = 64 * 1024, .cross_channel = cross});
        const auto all = image.get_decompressed();
        for (size_t c = 0; c < 3; ++c)
        {
            CHECK(bit_equal(all[c], triple[c]));
            CHECK(bit_equal(image.channel(c).get_decompressed(), triple[c]));
        }
        // An extracted channel can be decompressed without the others.
        auto blue = image.extract_channel("B");
        image = compressed::image<float>{};
        CHECK(bit_equal(blue.get_decompressed(), triple[2]));
    }
}


TEST_CASE("Chunks edited through the iterator keep the cross-channel gain and round-trip")
{
    if (!compressed::cuda::is_available() || !compressed::cuda::cross::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    constexpr size_t width = 512;
    constexpr size_t height = 300;
    const compressed::params params{.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = 64 * 1024};
    // A noisy texture with a different gain in each channel, which benefits from prediction.
    std::array<std::vector<float>, 3> original;
    uint64_t state = 7;
    for (size_t i = 0; i < width * height; ++i)
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const float texture =
            0.5f + 0.4f * std::sin(static_cast<float>(i % width) * 0.05f) + static_cast<float>(state >> 40) * 1e-8f;
        for (size_t c = 0; c < 3; ++c)
        {
            original[c].push_back(texture * (1.0f - 0.25f * static_cast<float>(c)));
        }
    }
    // Doubling the values keeps the relation between the channels, so chunks may be predicted from one that was already
    // replaced.
    const auto edit = [](const float v) { return v * 2.0f; };
    auto edited = original;
    for (auto& channel : edited)
    {
        std::ranges::transform(channel, channel.begin(), edit);
    }
    const auto make = [&](const std::array<std::vector<float>, 3>& data, const bool cross)
    {
        const std::vector<std::span<const float>> spans = {data[0], data[1], data[2]};
        auto p = params;
        p.cross_channel = cross;
        return compressed::image<float>(spans, width, height, {"R", "G", "B"}, p);
    };
    const size_t grouped = make(edited, true).compressed_bytes();
    const size_t ungrouped = make(edited, false).compressed_bytes();
    REQUIRE(grouped < ungrouped);

    auto image = make(original, true);
    for (size_t c = 0; c < 3; ++c)
    {
        for (auto chunk : image.channel(c))
        {
            std::ranges::transform(chunk, chunk.begin(), edit);
        }
    }
    const size_t after = image.compressed_bytes();
    MESSAGE("grouped ", grouped, ", ungrouped ", ungrouped, ", after the iterator edit ", after);
    CHECK(static_cast<double>(after) <= 1.02 * static_cast<double>(grouped));
    const auto all = image.get_decompressed();
    for (size_t c = 0; c < 3; ++c)
    {
        CHECK(bit_equal(all[c], edited[c]));
        CHECK(bit_equal(image.channel(c).get_decompressed(), edited[c]));
    }

    // The same with set_chunk, and after the channel of the parent was removed.
    const size_t chunk_elements = image.channel(1).chunk_bytes() / sizeof(float);
    image.channel(1).set_chunk(0, std::span<const float>(original[1].data(), chunk_elements));
    std::copy_n(original[1].begin(), chunk_elements, edited[1].begin());
    auto green = image.extract_channel("G");
    auto blue = image.extract_channel("B");
    image = compressed::image<float>{};
    CHECK(bit_equal(green.get_decompressed(), edited[1]));
    CHECK(bit_equal(blue.get_decompressed(), edited[2]));
}


// Cross-layer prediction (params::predict_layers), which predicts a render pass from the beauty.

namespace
{
    /// \brief The three channels of the beauty and of a layer that is close to it. The layer has edge cases of its own.
    template<typename T>
    std::array<std::array<std::vector<T>, 3>, 2> make_beauty_and_layer(const size_t count, const uint64_t seed)
    {
        using U = bits_t<T>;
        const auto beauty = make_triple<T>(count, seed);
        auto layer = beauty;
        uint64_t state = seed;
        for (size_t c = 0; c < 3; ++c)
        {
            for (size_t i = 0; i < count; ++i)
            {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                U bits;
                std::memcpy(&bits, &beauty[c][i], sizeof(T));
                bits = static_cast<U>(bits + (state >> 33) % 3);
                // The edge cases of the next channel, where the beauty of this one has an ordinary value.
                const size_t next = (c + 1) % 3;
                if ((i + 31 * next) % 211 == 0)
                {
                    std::memcpy(&bits, &beauty[next][i], sizeof(T));
                }
                std::memcpy(static_cast<void*>(&layer[c][i]), &bits, sizeof(T));
            }
        }
        return {beauty, layer};
    }

    template<typename T>
    void layers_roundtrip()
    {
        constexpr size_t width = 300;
        constexpr size_t count = width * 70 + 17;
        const auto [beauty, layer] = make_beauty_and_layer<T>(count, 0x51 + sizeof(T));
        // The layer comes first, so the channels have to be reordered.
        const std::vector<std::span<const T>> spans = {layer[0], layer[1], layer[2], beauty[0], beauty[1], beauty[2]};
        const std::vector<chunk_group> groups = {{.chunks = {0, 1, 2}, .reference = 1}, {.chunks = {3, 4, 5}}};
        const auto codec = compressed::enums::codec::zstd_gpu;
        const auto ctx =
            compressed::cuda::make_compression_context<T>(codec, 0, compressed::s_default_block_bytes, width);
        auto compressor_var = compressed::cuda::make_compressor<T>(codec);
        const auto settings = compressed::cuda::get_gpu_settings();
        std::visit(
            [&](auto& compressor)
            {
                INFO("typesize ", sizeof(T));
                // With a batch size of one byte the channels are only compressed together because they belong together.
                for (const size_t batch_bytes : {size_t{0}, size_t{1}})
                {
                    auto chunks = compressor.compress_batch(
                        std::span<const std::span<const T>>(spans),
                        ctx,
                        batch_bytes,
                        std::nullopt,
                        groups);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        CHECK(static_cast<bool>(chunks[c].reference));
                        CHECK_FALSE(static_cast<bool>(chunks[c + 3].reference));
                    }
                    const std::vector<const compressed_chunk<T>*> ptrs =
                        {&chunks[0], &chunks[1], &chunks[2], &chunks[3], &chunks[4], &chunks[5]};
                    const auto all = decode<T>(compressor, ptrs);
                    for (size_t i = 0; i < 6; ++i)
                    {
                        INFO("chunk ", i);
                        const auto& expected = i < 3 ? layer[i] : beauty[i - 3];
                        CHECK(bit_equal(all[i], expected));
                        CHECK(bit_equal(decode<T>(compressor, {ptrs[i]})[0], expected));
                        std::vector<T> single(count);
                        compressor.decompress(*ptrs[i], std::span<T>(single));
                        CHECK(bit_equal(single, expected));
                    }

                    // Into device memory with a batch size of one byte.
                    auto tiny = settings;
                    tiny.decompress_batch_bytes = 1;
                    compressed::cuda::set_gpu_settings(tiny);
                    std::vector<compressed::cuda::cuda_device_buffer_async<T>> device;
                    std::vector<compressed::cuda::device_span<T>> device_spans;
                    for (size_t i = 0; i < 6; ++i)
                    {
                        device.push_back(compressed::cuda::make_device_buffer_async<T>(count));
                        device_spans.emplace_back(device.back().get(), count);
                    }
                    compressor.decompress_batch(
                        std::span<const compressed_chunk<T>* const>(ptrs),
                        std::span<const compressed::cuda::device_span<T>>(device_spans));
                    compressed::cuda::set_gpu_settings(settings);
                    for (size_t i = 0; i < 6; ++i)
                    {
                        std::vector<T> host(count);
                        device[i].to_host(std::span<T>(host));
                        compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        CHECK(bit_equal(host, i < 3 ? layer[i] : beauty[i - 3]));
                    }

                    // The layer keeps the data of the beauty alive.
                    auto red = std::move(chunks[0]);
                    auto blue = std::move(chunks[2]);
                    chunks.clear();
                    CHECK(bit_equal(decode<T>(compressor, {&red})[0], layer[0]));
                    CHECK(bit_equal(decode<T>(compressor, {&blue})[0], layer[2]));
                }
            },
            compressor_var);
    }
} // namespace


TEST_CASE("Cross-layer prediction round-trips every type and IEEE edge pattern")
{
    if (!compressed::cuda::is_available() || !compressed::cuda::layers::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    layers_roundtrip<uint8_t>();
    layers_roundtrip<uint16_t>();
    layers_roundtrip<uint32_t>();
    layers_roundtrip<Imath::half>();
    layers_roundtrip<float>();
}


TEST_CASE("Images predict their layers from the beauty only when asked, and decode them channel by channel")
{
    const std::vector<std::string> names = {
        "R",
        "G",
        "B",
        "A",
        "diffuse.R",
        "diffuse.G",
        "diffuse.B",
        "N.X",
        "N.Y",
        "N.Z",
        "VRayCryptomatte.R",
        "VRayCryptomatte.G",
        "VRayCryptomatte.B"};
    const auto groups = compressed::detail::colour_groups(names);
    const auto references = compressed::detail::layer_references(names, groups);
    REQUIRE(groups.size() == 4);
    for (size_t g = 0; g < groups.size(); ++g)
    {
        INFO("group ", names[groups[g][0]]);
        CHECK(references[g] == (names[groups[g][0]] == "diffuse.R" ? 0 : static_cast<size_t>(-1)));
    }
    CHECK(groups[0][0] == 0);
    CHECK(
        std::ranges::all_of(
            compressed::detail::layer_references(
                std::vector<std::string>{"diffuse.R", "diffuse.G", "diffuse.B"},
                compressed::detail::colour_groups(std::vector<std::string>{"diffuse.R", "diffuse.G", "diffuse.B"})),
            [](const size_t r) { return r == static_cast<size_t>(-1); }));

    if (!compressed::cuda::is_available() || !compressed::cuda::layers::instance().available())
    {
        MESSAGE("CUDA or the cross plugin unavailable, skipping");
        return;
    }
    constexpr size_t width = 512;
    constexpr size_t height = 300;
    const auto [beauty, layer] = make_beauty_and_layer<float>(width * height, 3);
    const std::vector<float> alpha(width * height, 1.0f);
    const std::vector<std::span<const float>> channels =
        {beauty[0], beauty[1], beauty[2], alpha, layer[0], layer[1], layer[2]};
    const std::vector<std::string> image_names = {"R", "G", "B", "A", "diffuse.R", "diffuse.G", "diffuse.B"};
    const auto make = [&](const bool predict)
    {
        return compressed::image<float>(
            channels,
            width,
            height,
            image_names,
            {.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = 64 * 1024, .predict_layers = predict});
    };
    const size_t colour_only = make(false).compressed_bytes();
    auto image = make(true);
    MESSAGE("colour only ", colour_only, " bytes, with layers ", image.compressed_bytes());
    CHECK(image.compressed_bytes() < colour_only);
    const auto all = image.get_decompressed();
    for (size_t c = 0; c < channels.size(); ++c)
    {
        const std::vector<float> expected(channels[c].begin(), channels[c].end());
        CHECK(bit_equal(all[c], expected));
        CHECK(bit_equal(image.channel(c).get_decompressed(), expected));
    }
    // An extracted channel of the layer can be decompressed without the beauty.
    auto green = image.extract_channel("diffuse.G");
    image = compressed::image<float>{};
    CHECK(bit_equal(green.get_decompressed(), layer[1]));
}


TEST_CASE("f2h colour groups predict in the f2h domain and round-trip with mixed halfable members")
{
    if (!compressed::cuda::is_available() || !compressed::cuda::cross::instance().available() ||
        !compressed::cuda::filter::f2h::instance().available())
    {
        MESSAGE("CUDA, the cross or the f2h plugin unavailable, skipping");
        return;
    }
    using compressed::cuda::gpu_filter;
    constexpr size_t width = 300;
    constexpr size_t count = width * 70 + 17;
    // Half values as float32, including the edge cases, and float data.
    const auto halfs = make_triple<Imath::half>(count, 21);
    std::array<std::vector<float>, 3> wide;
    for (size_t c = 0; c < 3; ++c)
    {
        for (const auto h : halfs[c])
        {
            wide[c].push_back(static_cast<float>(h));
        }
    }
    // Values that f2h has to keep or swap, placed where the check for half values does not sample.
    const std::array<uint32_t, 4> odd = {0x7FC00001u, 0x00000001u, 0x00012345u, 0x8001FFFFu};
    for (size_t k = 0; k < odd.size(); ++k)
    {
        place_unsampled(wide[k % 3], 1000 * (k + 1), odd[k]);
    }
    const auto floats = make_triple<float>(count, 22);
    // A group of half values, a group with one float channel, a single half channel and a single float channel.
    const std::vector<std::vector<float>> inputs =
        {wide[0], wide[1], wide[2], wide[1], floats[0], wide[2], wide[0], floats[1]};
    const std::vector<std::span<const float>> spans(inputs.begin(), inputs.end());
    const auto codec = compressed::enums::codec::zstd_gpu;
    const auto ctx =
        compressed::cuda::make_compression_context<float>(codec, 0, compressed::s_default_block_bytes, width);
    auto compressor_var = compressed::cuda::make_compressor<float>(codec);
    const auto settings = compressed::cuda::get_gpu_settings();
    std::visit(
        [&](auto& compressor)
        {
            for (const bool f2h : {true, false})
            {
                auto changed = settings;
                changed.f2h = f2h;
                compressed::cuda::set_gpu_settings(changed);
                for (const auto& mode : all_modes())
                {
                    INFO("f2h ", f2h, " parents ", int(mode[0]), " ", int(mode[1]), " ", int(mode[2]));
                    const std::vector<chunk_group> groups = {
                        {.chunks = {0, 1, 2}, .parents = mode},
                        {.chunks = {3, 4, 5}, .parents = mode}};
                    auto chunks = compressor.compress_batch(
                        std::span<const std::span<const float>>(spans),
                        ctx,
                        0,
                        std::nullopt,
                        groups);
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        INFO("input ", i);
                        const bool expect_f2h = f2h && (i <= 2 || i == 6);
                        CHECK((chunks[i].filters.front().type == compressed::cuda::enums::filter::f2h) == expect_f2h);
                    }
                    for (size_t c = 0; c < 6; ++c)
                    {
                        CHECK(static_cast<bool>(chunks[c].parent) == (mode[c % 3] >= 0));
                    }
                    std::vector<const compressed_chunk<float>*> ptrs;
                    for (const auto& chunk : chunks)
                    {
                        ptrs.push_back(&chunk);
                    }
                    const auto all = decode<float>(compressor, ptrs);
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        INFO("input ", i);
                        CHECK(bit_equal(all[i], inputs[i]));
                        CHECK(bit_equal(decode<float>(compressor, {&chunks[i]})[0], inputs[i]));
                        std::vector<float> single(count);
                        compressor.decompress(chunks[i], std::span<float>(single));
                        CHECK(bit_equal(single, inputs[i]));
                    }
                }
            }
            compressed::cuda::set_gpu_settings(settings);
        },
        compressor_var);
}
