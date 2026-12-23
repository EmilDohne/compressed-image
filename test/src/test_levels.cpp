#include <OpenImageIO/half.h>
#include <array>
#include <compressed/cuda/compression.h>
#include <compressed/image.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "doctest.h"
#include "util.h"

// Downsampled levels are derived data: building them must leave the channel's own bytes alone, and a read at any
// scale must return the same bits whether its level is stored or reduced on the fly. The host reduce must match the
// numpy oracle of tools/mip_lab.py bit for bit (COMPRESSED_MIP_ORACLE = the directory `mip_lab.py oracle` wrote).

namespace
{
    using compressed::region;
    using compressed::enums::reduction;

    /// Smooth ramp plus noise plus raw bit patterns (NaN payloads, -0, +-Inf, denormals for floats).
    template<typename T>
    std::vector<T> make_levels_pattern(const size_t width, const size_t height, const uint32_t seed)
    {
        std::mt19937 rng(seed);
        std::vector<T> data(width * height);
        for (size_t i = 0; i < data.size(); ++i)
        {
            const uint32_t r = rng();
            const size_t x = i % width;
            const size_t y = i / width;
            if constexpr (std::is_same_v<T, float>)
            {
                const std::array<uint32_t, 6> special =
                    {0x7FC00000u + (r & 0xFF), 0x80000000u, 0x7F800000u, 0xFF800000u, 0x00000003u, 0x7F7FFFFFu};
                float value = static_cast<float>(x + y) * 0.01f + static_cast<float>(r & 0xFF) * 1e-4f;
                if (r % 41 == 0)
                {
                    std::memcpy(&value, &special[(r >> 8) % special.size()], sizeof(float));
                }
                data[i] = value;
            }
            else if constexpr (std::is_same_v<T, half>)
            {
                const std::array<uint16_t, 5> special =
                    {static_cast<uint16_t>(0x7E00 + (r & 0x1F)), 0x8000, 0x7C00, 0x0003, 0x7BFF};
                half value =
                    static_cast<half>(static_cast<float>(x + y) * 0.01f + static_cast<float>(r & 0xFF) * 1e-3f);
                if (r % 41 == 0)
                {
                    std::memcpy(static_cast<void*>(&value), &special[(r >> 8) % special.size()], sizeof(half));
                }
                data[i] = value;
            }
            else
            {
                data[i] = static_cast<T>((x * 3 + y + (r & 0xF)) % (size_t{1} << (8 * std::min<size_t>(sizeof(T), 3))));
                if (r % 53 == 0)
                {
                    data[i] = std::numeric_limits<T>::max();
                }
            }
        }
        return data;
    }

    using test_util::bit_equal;

    template<typename T>
    std::vector<T> scaled_read(const compressed::channel<T>& channel, const region& area, const size_t shift)
    {
        std::vector<T> out(channel.scaled_region(area, shift).size());
        channel.get_decompressed(area, shift, std::span<T>(out));
        return out;
    }

    template<typename T>
    void check_levels(const compressed::enums::codec codec, const size_t width, const size_t height)
    {
        const auto data = make_levels_pattern<T>(width, height, static_cast<uint32_t>(width * 31 + height));
        const compressed::params params{.codec = codec, .block_bytes = 16384, .chunk_bytes = 65536};
        const std::array<size_t, 3> sparse = {2, 4, 6};
        const std::array<size_t, 7> full = {1, 2, 3, 4, 5, 6, 7};
        for (const auto method : {reduction::box, reduction::nearest})
        {
            INFO("codec ", static_cast<int>(codec), " ", width, "x", height, " method ", static_cast<int>(method));
            compressed::channel<T> plain(std::span<const T>(data), width, height, params);
            plain.build_levels({}, method); // no levels: every scale on the fly from full resolution
            auto with_sparse = plain.clone();
            auto with_full = plain.clone();
            const size_t base_bytes = plain.compressed_bytes();
            with_sparse.build_levels(sparse, method);
            with_full.build_levels(full, method);
            // P1: the channel's own chunks are untouched.
            CHECK(with_sparse.compressed_bytes() == base_bytes);
            CHECK(bit_equal(with_sparse.get_decompressed(), data));
            CHECK(with_full.levels().size() == full.size());
            for (size_t idx = 0; idx < full.size(); ++idx)
            {
                CHECK(with_full.levels()[idx].width() == compressed::channel<T>::level_size(width, full[idx]));
                CHECK(with_full.levels()[idx].height() == compressed::channel<T>::level_size(height, full[idx]));
            }
            // P2: stored == on the fly, for random regions and every scale.
            std::mt19937 rng(7);
            for (int trial = 0; trial < 60; ++trial)
            {
                const size_t x = rng() % width;
                const size_t y = rng() % height;
                const region area{.x = x, .y = y, .width = 1 + rng() % (width - x), .height = 1 + rng() % (height - y)};
                const size_t shift = rng() % 9;
                INFO("region ", area.x, ",", area.y, " ", area.width, "x", area.height, " shift ", shift);
                const auto fly = scaled_read(plain, area, shift);
                CHECK(bit_equal(scaled_read(with_sparse, area, shift), fly));
                CHECK(bit_equal(scaled_read(with_full, area, shift), fly));
            }
            const region all{.x = 0, .y = 0, .width = width, .height = height};
            for (size_t shift = 0; shift <= 8; ++shift)
            {
                CHECK(bit_equal(scaled_read(with_full, all, shift), scaled_read(plain, all, shift)));
            }
        }
    }

    template<typename T>
    void check_levels_all_codecs()
    {
        std::vector<compressed::enums::codec> codecs = {compressed::enums::codec::lz4};
        if (compressed::cuda::is_available())
        {
            codecs.push_back(compressed::enums::codec::zstd_gpu);
        }
        for (const auto codec : codecs)
        {
            check_levels<T>(codec, 517, 263);
            check_levels<T>(codec, 1, 1);
            check_levels<T>(codec, 64, 1);
            check_levels<T>(codec, 15, 129);
        }
    }

    template<typename T>
    int check_oracle_file(
        const std::filesystem::path& dir,
        const std::string& type,
        const std::string& method_name,
        const size_t width,
        const size_t height)
    {
        const auto path =
            dir / (type + "_" + method_name + "_" + std::to_string(width) + "x" + std::to_string(height) + ".bin");
        std::ifstream file(path, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
        const size_t out_count = ((width + 1) / 2) * ((height + 1) / 2);
        REQUIRE(bytes.size() == (width * height + out_count) * sizeof(T));
        std::vector<T> input(width * height);
        std::vector<T> expected(out_count);
        std::vector<T> got(out_count);
        std::memcpy(input.data(), bytes.data(), input.size() * sizeof(T));
        std::memcpy(expected.data(), bytes.data() + input.size() * sizeof(T), expected.size() * sizeof(T));
        compressed::detail::reduce2x<T>(
            input,
            width,
            height,
            got,
            method_name == "box" ? reduction::box : reduction::nearest);
        int differ = 0;
        for (size_t i = 0; i < out_count; ++i)
        {
            differ += std::memcmp(&got[i], &expected[i], sizeof(T)) != 0;
        }
        INFO(path.string());
        CHECK(differ == 0);
        return differ;
    }
} // namespace


TEST_CASE("Level geometry is OpenEXR ROUND_UP and covers every pixel once")
{
    using channel = compressed::channel<float>;
    for (size_t n = 1; n <= 70; ++n)
    {
        for (size_t shift = 0; shift < 10; ++shift)
        {
            const size_t block = size_t{1} << shift;
            const size_t round_up = std::max<size_t>(1, n / block + (n % block != 0 ? 1 : 0));
            CHECK(channel::level_size(n, shift) == round_up);
            CHECK(((n - 1) >> shift) == round_up - 1); // the last pixel lands in the last level pixel
        }
    }
    CHECK(channel::level_size(11608, 6) == 182);
    CHECK(channel::level_size(6997, 6) == 110);
}

TEST_CASE("Levels leave the channel alone and stored reads equal on-the-fly reads")
{
    check_levels_all_codecs<uint8_t>();
    check_levels_all_codecs<uint16_t>();
    check_levels_all_codecs<uint32_t>();
    check_levels_all_codecs<half>();
    check_levels_all_codecs<float>();
}

TEST_CASE("reduce2x matches the numpy oracle bit for bit")
{
    const char* dir = std::getenv("COMPRESSED_MIP_ORACLE");
    if (!dir)
    {
        MESSAGE("COMPRESSED_MIP_ORACLE not set, skipping");
        return;
    }
    const std::array<std::array<size_t, 2>, 6> shapes = {{{1, 1}, {2, 1}, {15, 17}, {64, 64}, {101, 37}, {33, 9}}};
    for (const auto& shape : shapes)
    {
        for (const std::string method : {"box", "nearest"})
        {
            check_oracle_file<uint8_t>(dir, "uint8", method, shape[0], shape[1]);
            check_oracle_file<uint16_t>(dir, "uint16", method, shape[0], shape[1]);
            check_oracle_file<uint32_t>(dir, "uint32", method, shape[0], shape[1]);
            check_oracle_file<half>(dir, "float16", method, shape[0], shape[1]);
            check_oracle_file<float>(dir, "float32", method, shape[0], shape[1]);
        }
    }
}

TEST_CASE("Level reductions are chosen from cryptomatte metadata and standard names")
{
    compressed::json_ordered meta = {
        {"cryptomatte/abc1234/name", "Matte"},
        {"cryptomatte/abc1234/conversion", "uint32_to_float32"}};
    const std::vector<std::string> names = {
        "R",
        "Z",
        "objectid",
        "Matte.R",
        "Matte00.R",
        "Matte00.A",
        "Matte02.B",
        "N.X",
        "N.Z",
        "P.Z",
        "depth.R",
        "materialId0",
        "crypto_object00.R"};
    const auto got = compressed::detail::classify_reductions(names, meta, names.size());
    const std::vector<reduction> want = {
        reduction::box,
        reduction::nearest,
        reduction::nearest,
        reduction::box,
        reduction::nearest,
        reduction::nearest,
        reduction::nearest,
        reduction::box,
        reduction::box,
        reduction::box,
        reduction::nearest,
        reduction::nearest,
        reduction::box};
    for (size_t idx = 0; idx < names.size(); ++idx)
    {
        INFO(names[idx]);
        CHECK(got[idx] == want[idx]);
    }

    const char* corpus = std::getenv("COMPRESSED_BENCH_IMAGES");
    if (!corpus)
    {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(corpus))
    {
        const auto file = entry.path().filename().string();
        if (entry.path().extension() != ".exr" || file.find("512x") == std::string::npos)
        {
            continue;
        }
        const auto image = compressed::image<half>::read(entry.path());
        const auto methods =
            compressed::detail::classify_reductions(image.channel_names(), image.metadata(), image.num_channels());
        size_t nearest = 0;
        for (size_t idx = 0; idx < methods.size(); ++idx)
        {
            const bool is_rank = image.channel_names()[idx].starts_with("VRayCryptomatte0");
            CHECK(methods[idx] == (is_rank ? reduction::nearest : reduction::box));
            nearest += methods[idx] == reduction::nearest;
        }
        MESSAGE(file, ": ", nearest, " nearest of ", methods.size());
    }
}

TEST_CASE("Image levels (batched gpu compression and decode) equal per-channel on-the-fly reads")
{
    for (const auto codec : {compressed::enums::codec::lz4, compressed::enums::codec::zstd_gpu})
    {
        if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
        {
            continue;
        }
        constexpr size_t width = 700;
        constexpr size_t height = 389;
        std::vector<std::vector<half>> data;
        std::vector<std::span<const half>> spans;
        for (uint32_t c = 0; c < 5; ++c)
        {
            data.push_back(make_levels_pattern<half>(width, height, c + 11));
        }
        for (const auto& d : data)
        {
            spans.emplace_back(d);
        }
        compressed::image<half> image(
            spans,
            width,
            height,
            {"R", "G", "B", "Matte00.R", "Matte00.G"},
            compressed::params{.codec = codec, .block_bytes = 16384, .chunk_bytes = 65536});
        image.metadata()["cryptomatte/abc1234/name"] = "Matte";
        image.build_levels(compressed::enums::levels::sparse);
        CHECK(image.channels()[3].reduction() == reduction::nearest);
        CHECK(image.channels()[0].level_shifts().size() == 1); // 700 -> 175 at shift 2 (<= 256)
        const region all{.x = 0, .y = 0, .width = width, .height = height};
        for (size_t shift = 1; shift <= 4; ++shift)
        {
            INFO("codec ", static_cast<int>(codec), " shift ", shift);
            const size_t count = image.channels().front().scaled_region(all, shift).size();
            std::vector<std::vector<half>> got(image.num_channels(), std::vector<half>(count));
            std::vector<std::span<half>> outputs(got.begin(), got.end());
            image.get_decompressed(all, shift, std::span<const std::span<half>>(outputs));
            for (size_t c = 0; c < image.num_channels(); ++c)
            {
                compressed::channel<half> plain(
                    std::span<const half>(data[c]),
                    width,
                    height,
                    compressed::params{.codec = codec, .block_bytes = 16384, .chunk_bytes = 65536});
                plain.build_levels({}, image.channels()[c].reduction());
                CHECK(bit_equal(got[c], scaled_read(plain, all, shift)));
            }
        }
    }
}

// ####################################################################################################
// Gpu levels (params::levels): reduced inside the compression batches, bit for bit the host build_levels
// ####################################################################################################

namespace
{
    /// `expect_levels`: fail if there is nothing to compare (an image too small for a stored level).
    template<typename T>
    void check_same_levels(
        const compressed::image<T>& eager,
        const compressed::image<T>& host,
        const bool expect_levels = true)
    {
        REQUIRE(eager.num_channels() == host.num_channels());
        REQUIRE(host.num_channels() > 0);
        REQUIRE((!expect_levels || !host.channels()[0].level_shifts().empty()));
        for (size_t c = 0; c < host.num_channels(); ++c)
        {
            const auto& a = eager.channels()[c];
            const auto& b = host.channels()[c];
            INFO("channel ", c);
            CHECK(a.reduction() == b.reduction());
            REQUIRE(a.level_shifts().size() == b.level_shifts().size());
            for (size_t level = 0; level < b.levels().size(); ++level)
            {
                INFO("shift ", b.level_shifts()[level]);
                CHECK(a.level_shifts()[level] == b.level_shifts()[level]);
                CHECK(a.levels()[level].width() == b.levels()[level].width());
                CHECK(a.levels()[level].height() == b.levels()[level].height());
                CHECK(bit_equal(a.levels()[level].get_decompressed(), b.levels()[level].get_decompressed()));
            }
        }
    }

    /// Four channels (box and nearest reductions, IEEE specials, a constant top half so that whole chunks are
    /// constant) compressed with gpu levels from host and from device memory, against the host build_levels.
    template<typename T>
    void check_gpu_levels(const size_t width, const size_t height, compressed::params params)
    {
        INFO(
            typeid(T).name(),
            " ",
            width,
            "x",
            height,
            " ",
            compressed::enums::to_string(*params.codec),
            " tile ",
            params.tile_width.value_or(0),
            "x",
            params.tile_height.value_or(0));
        const std::vector<std::string> names = {"R", "objectid", "G", "Z"};
        std::vector<std::vector<T>> data;
        for (uint32_t c = 0; c < names.size(); ++c)
        {
            data.push_back(make_levels_pattern<T>(width, height, c * 977 + static_cast<uint32_t>(width)));
        }
        T constant{};
        if constexpr (std::is_same_v<T, float>)
        {
            const uint32_t denormal = 0x00000003u; // its box reductions round
            std::memcpy(&constant, &denormal, sizeof(T));
        }
        else
        {
            constant = static_cast<T>(7);
        }
        std::fill(data[2].begin(), data[2].begin() + static_cast<std::ptrdiff_t>(width * (height / 2)), constant);
        std::vector<std::span<const T>> spans(data.begin(), data.end());

        params.levels = compressed::enums::levels::none;
        compressed::image<T> host(spans, width, height, names, params);
        host.build_levels(compressed::enums::levels::sparse);
        params.levels = compressed::enums::levels::sparse;
        const compressed::image<T> eager(spans, width, height, names, params);
        check_same_levels(eager, host);
        // The base chunks decode unchanged.
        const auto decoded = eager.get_decompressed();
        for (size_t c = 0; c < data.size(); ++c)
        {
            CHECK(bit_equal(decoded[c], data[c]));
        }

        auto& api = compressed::cuda::cuda_api::instance();
        std::vector<void*> buffers(data.size());
        std::vector<compressed::cuda::device_span<const T>> device;
        for (size_t c = 0; c < data.size(); ++c)
        {
            api.malloc(buffers[c], data[c].size() * sizeof(T));
            api.memcpy(buffers[c], data[c].data(), data[c].size() * sizeof(T), cudaMemcpyHostToDevice);
            device.emplace_back(static_cast<const T*>(buffers[c]), data[c].size());
        }
        const compressed::image<T> from_device(device, width, height, names, params);
        check_same_levels(from_device, host);
        for (void* buffer : buffers)
        {
            api.free(buffer);
        }
    }

    template<typename T>
    void check_gpu_levels_shapes()
    {
        for (const auto codec : {compressed::enums::codec::zstd_gpu, compressed::enums::codec::lz4_gpu})
        {
            check_gpu_levels<T>(517, 263, {.codec = codec, .block_bytes = 16384, .chunk_bytes = 65536});
            check_gpu_levels<T>(517, 263, {.codec = codec, .block_bytes = 16384, .tile_width = 128, .tile_height = 64});
            check_gpu_levels<T>(700, 389, {.codec = codec});
            check_gpu_levels<T>(1100, 37, {.codec = codec});
        }
        // Past the 64x level (from the 64x planes at the end).
        check_gpu_levels<T>(33000, 5, {.codec = compressed::enums::codec::zstd_gpu});
    }
} // namespace

TEST_CASE("Gpu levels equal host build_levels bit for bit (every type, bands, tiles, constant chunks, device input)")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("no gpu, skipping");
        return;
    }
    REQUIRE(compressed::cuda::reduce::instance().available());
    check_gpu_levels_shapes<uint8_t>();
    check_gpu_levels_shapes<uint16_t>();
    check_gpu_levels_shapes<uint32_t>();
    check_gpu_levels_shapes<half>();
    check_gpu_levels_shapes<float>();
}

TEST_CASE("Gpu levels reduce every half bit pattern like the host")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("no gpu, skipping");
        return;
    }
    // Channel 0: each of the 65536 halves as a constant 4x4 block; channel 1: random bits everywhere.
    constexpr size_t width = 1024;
    constexpr size_t height = 1024;
    std::vector<half> blocks(width * height);
    std::vector<half> random(width * height);
    std::mt19937 rng(5);
    for (size_t y = 0; y < height; ++y)
    {
        for (size_t x = 0; x < width; ++x)
        {
            const auto bits = static_cast<uint16_t>((y / 4) * (width / 4) + x / 4);
            std::memcpy(static_cast<void*>(&blocks[y * width + x]), &bits, sizeof(half));
            const auto noise = static_cast<uint16_t>(rng());
            std::memcpy(static_cast<void*>(&random[y * width + x]), &noise, sizeof(half));
        }
    }
    const std::vector<std::span<const half>> spans = {blocks, random};
    for (const auto tile : {size_t{0}, size_t{128}})
    {
        compressed::params params{.codec = compressed::enums::codec::zstd_gpu};
        if (tile != 0)
        {
            params.tile_width = tile;
            params.tile_height = tile;
        }
        compressed::image<half> host(spans, width, height, {"R", "G"}, params);
        host.build_levels(compressed::enums::levels::sparse);
        params.levels = compressed::enums::levels::sparse;
        const compressed::image<half> eager(spans, width, height, {"R", "G"}, params);
        check_same_levels(eager, host);
    }
}

TEST_CASE("Gpu levels reduce denormal floats like the host (no FMA contraction)")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("no gpu, skipping");
        return;
    }
    // Every reduction of these rounds (a/4 is inexact), so a fused a * 0.25 + b * 0.25 gives different bits.
    constexpr size_t width = 1024; // the smallest square with a stored level
    constexpr size_t height = 1024;
    std::vector<float> denormals(width * height);
    std::vector<float> random(width * height);
    std::mt19937 rng(9);
    for (size_t i = 0; i < denormals.size(); ++i)
    {
        const uint32_t tiny = rng() & 0x8000000Fu;
        const uint32_t noise = rng();
        std::memcpy(&denormals[i], &tiny, sizeof(float));
        std::memcpy(&random[i], &noise, sizeof(float));
    }
    const std::vector<std::span<const float>> spans = {denormals, random};
    compressed::params params{.codec = compressed::enums::codec::zstd_gpu};
    compressed::image<float> host(spans, width, height, {"R", "G"}, params);
    host.build_levels(compressed::enums::levels::sparse);
    params.levels = compressed::enums::levels::sparse;
    const compressed::image<float> eager(spans, width, height, {"R", "G"}, params);
    check_same_levels(eager, host);
}

TEST_CASE("Gpu levels of corpus reads equal host build_levels")
{
    const char* dir = std::getenv("COMPRESSED_BENCH_IMAGES");
    if (!dir || !*dir || !std::filesystem::exists(dir) || !compressed::cuda::is_available())
    {
        MESSAGE("COMPRESSED_BENCH_IMAGES not set or no gpu, skipping");
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir))
    {
        if (entry.path().extension() != ".exr")
        {
            continue;
        }
        INFO(entry.path().filename().string());
        const auto check = [&]<typename T>(T)
        {
            const compressed::params params{
                .codec = compressed::enums::codec::zstd_gpu,
                .levels = compressed::enums::levels::sparse};
            const auto eager = compressed::image<T>::read(entry.path(), {}, params);
            auto host = compressed::image<T>::read(entry.path(), {}, {.codec = compressed::enums::codec::zstd_gpu});
            host.build_levels(compressed::enums::levels::sparse);
            check_same_levels(eager, host, false);
            // Tiles (cut inside read's bands, with padded edge tiles: 1024 / 192 leaves a 64-wide one).
            auto tiled = params;
            tiled.tile_width = 192;
            tiled.tile_height = 128;
            check_same_levels(compressed::image<T>::read(entry.path(), {}, tiled), host, false);
        };
        check(uint8_t{});
        check(uint16_t{});
        check(uint32_t{});
        check(half{});
        check(float{});
    }
}
