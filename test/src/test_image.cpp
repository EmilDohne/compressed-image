#include "doctest.h"

#include <bit>
#include <mutex>
#include <set>
#include <ranges>
#include <sstream>
#include <string>

#include <OpenImageIO/half.h>

#include <compressed/image.h>
#include <compressed/ranges.h>

#include "util.h"


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file smaller than one chunk")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "uv_grid_2048x2048.jpg";
            auto path = std::filesystem::current_path() / "images" / name;

            auto image = compressed::image<uint8_t>::read(
                path,
                {},
                {
                    .codec = codec,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes * 2
                }
            );
            auto image_data = image.get_decompressed();
            auto image_ref = test_util::read_oiio<uint8_t>(path);


            test_util::compare_images(image_data, image_ref, name);
        }
    );
}

// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed tiled file and extract channels")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "tiled_cryptomatte.exr";
            auto path = std::filesystem::current_path() / "images" / name;

            auto image = compressed::image<uint8_t>::read(
                path,
                {},
                {
                    .codec = codec,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes * 2
                }
            );
            auto image_data = image.get_decompressed();
            auto image_ref = test_util::read_oiio<uint8_t>(path);

            test_util::compare_images(image_data, image_ref, name);
        }
    );
}

// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed multipart file and extract channels")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "multipart.0001.exr";
            auto path = std::filesystem::current_path() / "images" / name;

            for (int subimage = 0; subimage < 10; ++subimage)
            {
                auto image = compressed::image<uint8_t>::read(
                    path,
                    {.subimage = subimage},
                    {
                        .codec = codec,
                        .level = 9,
                        .block_bytes = compressed::s_default_block_bytes,
                        .chunk_bytes = compressed::s_default_chunk_bytes * 2
                    }
                );
                auto image_data = image.get_decompressed();
                auto image_ref = test_util::read_oiio<uint8_t>(path, subimage);

                test_util::compare_images(image_data, image_ref, name);
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file and extract channels")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "uv_grid_2048x2048.jpg";
            auto path = std::filesystem::current_path() / "images" / name;

            auto image = compressed::image<uint8_t>::read(path, {}, {.codec = codec});

            std::vector<std::vector<uint8_t>> decompressed;
            for ([[maybe_unused]] auto _ : std::views::iota(size_t{0}, image.num_channels()))
            {
                // Since we keep pulling out the channels the indices change back to zero
                auto channel = image.extract_channel(0);
                decompressed.push_back(channel.get_decompressed());
            }
            auto image_ref = test_util::read_oiio<uint8_t>(path);

            // Since we extracted the channels, the number of channels should be zero with the channelnames
            // also being empty
            CHECK(image.num_channels() == 0);
            CHECK(image.channel_names() == std::vector<std::string>{});

            test_util::compare_images(decompressed, image_ref, name);
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file get attributes")
{
    std::string name = "uv_grid_2048x2048.jpg";
    auto path = std::filesystem::current_path() / "images" / name;

    auto image = compressed::image<uint8_t>::read(path);

    CHECK(image.width() == 2048);
    CHECK(image.height() == 2048);
    CHECK(image.num_channels() == 3);
    CHECK(image.channel_names() == std::vector<std::string>{"R", "G", "B"});
    CHECK(image.metadata().size() > 0);
    CHECK(image.chunk_bytes() == compressed::s_default_chunk_bytes);
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file exactly than one chunk")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "uv_grid_2048x2048.jpg";
            auto path = std::filesystem::current_path() / "images" / name;

            auto image = compressed::image<uint8_t>::read(path, {}, {.codec = codec});
            auto image_data = image.get_decompressed();
            auto image_ref = test_util::read_oiio<uint8_t>(path);


            test_util::compare_images(image_data, image_ref, name);
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file larger than one chunk")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            std::string name = "multilayer_2560x1440.exr";
            auto path = std::filesystem::current_path() / "images" / name;

            auto image = compressed::image<float>::read(
                path,
                {},
                {
                    .codec = codec,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes / 2
                }
            );
            auto image_data = image.get_decompressed();
            auto image_ref = test_util::read_oiio<float>(path);


            test_util::compare_images(image_data, image_ref, name);
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, subset of channel indices")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_indices = {0, 1, 2, 3}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{"R", "G", "B", "A"});
                }

            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, non contiguous channel indices")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_indices = {0, 2, 3, 11}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{ "R", "B", "A", "VRayCryptomatte00.R"});
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, non contiguous channel indices, out of order")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_indices = {11, 0, 2, 3}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    // Despite us specifying "VRayCryptomatte00.R" first, since it appears later in the channels this should
                    // have the same ordering as the file
                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{ "R", "B", "A", "VRayCryptomatte00.R"});
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE(
    "Read compressed file, invalid channel index"
    * doctest::no_breaks(true)
    * doctest::no_output(true)
    * doctest::should_fail(true)
)
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            std::string name = "multilayer_2560x1440.exr";
            auto path = std::filesystem::current_path() / "images" / name;
            auto input_ptr = OIIO::ImageInput::open(path.string());

            // this should fail as this file does not have a 64th channel
            auto image = compressed::image<T>::read(
                std::move(input_ptr),
                {.channel_indices = {0, 1, 64}},
                {
                    .codec = compressed::enums::codec::lz4,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes / 2
                }
            );
        }

    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, subset of channel names")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_names = {"R", "G", "B", "A"}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{"R", "G", "B", "A"});
                }

            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, non contiguous channel names")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_names = {"R", "B", "A", "VRayCryptomatte00.R"}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{ "R", "B", "A", "VRayCryptomatte00.R"});
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file, non contiguous channel names, out of order")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {.channel_names = {"VRayCryptomatte00.R", "R", "B", "A"}},
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    // Despite us specifying "VRayCryptomatte00.R" first, since it appears later in the channels this should
                    // have the same ordering as the file
                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{ "R", "B", "A", "VRayCryptomatte00.R"});
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE(
    "Read compressed file, invalid channel name"
    * doctest::no_breaks(true)
    * doctest::no_output(true)
    * doctest::should_fail(true)
)
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            std::string name = "multilayer_2560x1440.exr";
            auto path = std::filesystem::current_path() / "images" / name;
            auto input_ptr = OIIO::ImageInput::open(path.string());

            // this should fail as this file does not have a z channel
            auto image = compressed::image<T>::read(
                std::move(input_ptr),
                {.channel_names = {"R", "G", "Z"}},
                {
                    .codec = compressed::enums::codec::lz4,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes / 2
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file with postprocess, subset of channel names")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {
                            .channel_names = {"R", "G", "B", "A"},
                            .postprocess = []([[maybe_unused]] size_t channel_idx, std::span<T> values)
                            {
                                for (auto& value : values)
                                {
                                    value = static_cast<T>(25);
                                }
                            }
                        },
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(image.channel_names() == std::vector<std::string>{"R", "G", "B", "A"});

                    // Check that our postprocess worked
                    auto decompressed = image.get_decompressed();
                    for (const auto& channel : decompressed)
                    {
                        test_util::check_vector_verbose(channel, static_cast<T>(25));
                    }
                }

            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file with postprocess, non contiguous channel names")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {
                            .channel_names = {"R", "B", "A", "VRayCryptomatte00.R"},
                            .postprocess = []([[maybe_unused]] size_t channel_idx, std::span<T> values)
                            {
                                for (auto& value : values)
                                {
                                    value = static_cast<T>(25);
                                }
                            }
                        },
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    CHECK(image.num_channels() == 4);
                    CHECK(
                        image.channel_names() == std::vector<std::string>{ "R",
                        "B",
                        "A",
                        "VRayCryptomatte00.R"}
                    );

                    // Check that our postprocess worked
                    auto decompressed = image.get_decompressed();
                    for (const auto& channel : decompressed)
                    {
                        test_util::check_vector_verbose(channel, static_cast<T>(25));
                    }
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file with postprocess, non contiguous channel names, out of order")
{
    test_util::parametrize_codecs(
        [&](compressed::enums::codec codec)
        {
            test_util::parametrize<uint8_t, uint16_t, uint32_t, Imath::half, float>(
                [&]<typename T>([[maybe_unused]] T type)
                {
                    std::string name = "multilayer_2560x1440.exr";
                    auto path = std::filesystem::current_path() / "images" / name;
                    auto input_ptr = OIIO::ImageInput::open(path.string());

                    auto image = compressed::image<T>::read(
                        std::move(input_ptr),
                        {
                            .channel_names = {"VRayCryptomatte00.R", "R", "B", "A"},
                            .postprocess = []([[maybe_unused]] size_t channel_idx, std::span<T> values)
                            {
                                for (auto& value : values)
                                {
                                    value = static_cast<T>(25);
                                }
                            }
                        },
                        {
                            .codec = codec,
                            .level = 9,
                            .block_bytes = compressed::s_default_block_bytes,
                            .chunk_bytes = compressed::s_default_chunk_bytes / 2
                        }
                    );

                    // Despite us specifying "VRayCryptomatte00.R" first, since it appears later in the channels this should
                    // have the same ordering as the file
                    CHECK(image.num_channels() == 4);
                    CHECK(
                        image.channel_names() == std::vector<std::string>{ "R",
                        "B",
                        "A",
                        "VRayCryptomatte00.R"}
                    );

                    // Check that our postprocess worked
                    auto decompressed = image.get_decompressed();
                    for (const auto& channel : decompressed)
                    {
                        test_util::check_vector_verbose(channel, static_cast<T>(25));
                    }
                }

            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE(
    "Read compressed file with postprocess, invalid channel name"
    * doctest::no_breaks(true)
    * doctest::no_output(true)
    * doctest::should_fail(true)
)
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            std::string name = "multilayer_2560x1440.exr";
            auto path = std::filesystem::current_path() / "images" / name;
            auto input_ptr = OIIO::ImageInput::open(path.string());

            // this should fail as this file does not have a z channel
            auto image = compressed::image<T>::read(
                std::move(input_ptr),
                {
                    .channel_names = {"R", "G", "Z"},
                    .postprocess = []([[maybe_unused]] size_t channel_idx, std::span<T> values)
                    {
                        for (auto& value : values)
                        {
                            value = static_cast<T>(25);
                        }
                    }
                },
                {
                    .codec = compressed::enums::codec::lz4,
                    .level = 9,
                    .block_bytes = compressed::s_default_block_bytes,
                    .chunk_bytes = compressed::s_default_chunk_bytes / 2
                }
            );
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Initialize image and iterate parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(128, static_cast<T>(255));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data},
                16,
                8
            );

            SUBCASE("Read")
            {
                auto& r_ref = image.channel(0);
                for (auto chunk : r_ref)
                {
                    for (auto& pixel : chunk)
                    {
                        CHECK(pixel == static_cast<T>(255));
                    }
                }
            }

            SUBCASE("Modify")
            {
                auto& r_ref = image.channel(0);
                for (auto chunk : r_ref)
                {
                    for (auto& pixel : chunk)
                    {
                        pixel = static_cast<T>(128);
                    }
                }

                auto& r_ref_2 = image.channel(0);
                for (auto chunk_ : r_ref_2)
                {
                    for (auto& pixel : chunk_)
                    {
                        CHECK(pixel == static_cast<T>(128));
                    }
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip image channels parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(128, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(128, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(128, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                16,
                8
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(255));
                    CHECK(g_pixel == static_cast<T>(0));
                    CHECK(b_pixel == static_cast<T>(199));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip image channels equal to chunk size parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(1024, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(1024, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(1024, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                64,
                16,
                {},
                {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 256, .chunk_bytes = 1024}
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(255));
                    CHECK(g_pixel == static_cast<T>(0));
                    CHECK(b_pixel == static_cast<T>(199));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip image channels larger to chunk size parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(1024, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(1024, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(1024, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                64,
                16,
                {},
                {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 256, .chunk_bytes = 768}
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(255));
                    CHECK(g_pixel == static_cast<T>(0));
                    CHECK(b_pixel == static_cast<T>(199));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip modify image channels parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(128, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(128, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(128, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                16,
                8
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    r_pixel = static_cast<T>(12);
                    g_pixel = static_cast<T>(13);
                    b_pixel = static_cast<T>(14);
                }
            }

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(12));
                    CHECK(g_pixel == static_cast<T>(13));
                    CHECK(b_pixel == static_cast<T>(14));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip modify image channels equal to chunk size parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(1024, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(1024, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(1024, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                64,
                16,
                {},
                {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 256, .chunk_bytes = 1024}
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    r_pixel = static_cast<T>(12);
                    g_pixel = static_cast<T>(13);
                    b_pixel = static_cast<T>(14);
                }
            }

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(12));
                    CHECK(g_pixel == static_cast<T>(13));
                    CHECK(b_pixel == static_cast<T>(14));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Zip modify image channels larger to chunk size parametrized")
{
    test_util::parametrize<uint8_t, uint16_t, uint32_t, float>(
        [&]<typename T>([[maybe_unused]] T type)
        {
            auto channel_r_data = std::vector<T>(1024, static_cast<T>(255));
            auto channel_g_data = std::vector<T>(1024, static_cast<T>(0));
            auto channel_b_data = std::vector<T>(1024, static_cast<T>(199));

            auto image = compressed::image<T>(
                std::vector<std::vector<T>>{channel_r_data, channel_g_data, channel_b_data},
                64,
                16,
                {},
                {.codec = compressed::enums::codec::lz4, .level = 9, .block_bytes = 256, .chunk_bytes = 768}
            );

            auto [r, g, b] = image.channels(0, 1, 2);
            CHECK(&r == &image.channel(0));
            CHECK(&g == &image.channel(1));
            CHECK(&b == &image.channel(2));

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    r_pixel = static_cast<T>(12);
                    g_pixel = static_cast<T>(13);
                    b_pixel = static_cast<T>(14);
                }
            }

            for (auto [r_chunk, g_chunk, b_chunk] : compressed::ranges::zip(r, g, b))
            {
                for (auto [r_pixel, g_pixel, b_pixel] : compressed::ranges::zip(r_chunk, g_chunk, b_chunk))
                {
                    CHECK(r_pixel == static_cast<T>(12));
                    CHECK(g_pixel == static_cast<T>(13));
                    CHECK(b_pixel == static_cast<T>(14));
                }
            }
        }
    );
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Codec defaults: nullopt resolves per codec, explicit values override")
{
    // 1024 * sizeof(uint16_t) = 2KB scanlines divide every table entry, so the scanline alignment is a no-op.
    constexpr size_t width = 1024;
    constexpr size_t height = 64;
    std::vector<uint16_t> data(width * height);
    for (size_t i = 0; i < data.size(); ++i)
    {
        data[i] = static_cast<uint16_t>(i * 7);
    }

    std::vector<compressed::enums::codec> codecs = {compressed::enums::codec::zstd, compressed::enums::codec::lz4};
    if (compressed::cuda::is_available())
    {
        codecs.push_back(compressed::enums::codec::zstd_gpu);
        codecs.push_back(compressed::enums::codec::cascaded_gpu);
    }
    for (const auto codec : codecs)
    {
        CAPTURE(compressed::enums::to_string(codec));
        const auto expected = compressed::get_codec_defaults(codec);

        compressed::channel<uint16_t> channel(std::span<const uint16_t>(data), width, height, {.codec = codec});
        CHECK(channel.block_bytes() == expected.block_bytes);
        CHECK(channel.chunk_bytes() == expected.chunk_bytes);
        CHECK(channel.level() == expected.level);

        auto zeros = compressed::channel<uint16_t>::zeros(width, height, {.codec = codec});
        CHECK(zeros.block_bytes() == expected.block_bytes);
        CHECK(zeros.chunk_bytes() == expected.chunk_bytes);
        CHECK(zeros.level() == expected.level);

        compressed::image<uint16_t> image(
            std::vector<std::span<const uint16_t>>{data, data},
            width,
            height,
            {"R", "G"},
            {.codec = codec}
        );
        CHECK(image.block_bytes() == expected.block_bytes);
        CHECK(image.chunk_bytes() == expected.chunk_bytes);
        CHECK(image.channel(0).level() == expected.level);

        // A channel added with another codec keeps the image's block/chunk size, its level follows its codec.
        image.add_channel(
            std::span<const uint16_t>(data), width, height, "B", {.codec = compressed::enums::codec::zstd}
        );
        CHECK(image.block_bytes() == expected.block_bytes);
        CHECK(image.chunk_bytes() == expected.chunk_bytes);
        CHECK(image.channel(2).level() == 4);
        CHECK(image.get_decompressed().at(2) == data);

        compressed::channel<uint16_t> explicit_channel(
            std::span<const uint16_t>(data),
            width,
            height,
            {.codec = codec, .level = 2, .block_bytes = 16 * 1024, .chunk_bytes = 512 * 1024}
        );
        CHECK(explicit_channel.block_bytes() == 16 * 1024);
        CHECK(explicit_channel.chunk_bytes() == 512 * 1024);
        CHECK(explicit_channel.level() == 2);
    }

    CHECK(compressed::get_codec_defaults(compressed::enums::codec::zstd).level == 4);
    CHECK(compressed::get_codec_defaults(compressed::enums::codec::zstd).chunk_bytes == 16 * 1024 * 1024);
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Removing and extracting channels of an unnamed image")
{
    const size_t width = 32;
    const size_t height = 16;
    std::vector<std::vector<uint8_t>> data;
    for (uint8_t value = 1; value <= 3; ++value)
    {
        data.emplace_back(width * height, value);
    }
    compressed::image<uint8_t> image(data, width, height);
    REQUIRE(image.channel_names().empty());

    image.remove_channel(0);
    auto extracted = image.extract_channel(1);
    CHECK(image.num_channels() == 1);
    CHECK(image.channel_names().empty());
    CHECK(extracted.get_decompressed() == data[2]);
    CHECK(image.channel(0).get_decompressed() == data[1]);
    CHECK_THROWS_AS(image.remove_channel(1), std::out_of_range);
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Decompressing an image without channels")
{
    compressed::image<float> image;
    CHECK(image.get_decompressed().empty());
    CHECK_NOTHROW(image.get_decompressed(std::span<const std::span<float>>{}));
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("print_statistics reports sizes in bytes")
{
    const size_t width = 64;
    const size_t height = 32;
    std::vector<std::vector<uint16_t>> data(2, std::vector<uint16_t>(width * height, 7));
    const compressed::image<uint16_t> image(data, width, height);

    std::ostringstream captured;
    auto* previous = std::cout.rdbuf(captured.rdbuf());
    image.print_statistics();
    std::cout.rdbuf(previous);

    const auto expected = std::format("Uncompressed Size: {} bytes", width * height * data.size() * sizeof(uint16_t));
    CHECK_MESSAGE(captured.str().find(expected) != std::string::npos, captured.str());
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Read compressed file with postprocess and channel indices")
{
    auto path = std::filesystem::current_path() / "images" / "multilayer_2560x1440.exr";
    auto image = compressed::image<float>::read(
        OIIO::ImageInput::open(path.string()),
        {
            .channel_indices = {0, 1, 2, 3},
            .postprocess = []([[maybe_unused]] size_t channel_idx, std::span<float> values)
            {
                std::ranges::fill(values, 25.0f);
            }
        }
    );
    CHECK(image.num_channels() == 4);
    for (const auto& channel : image.get_decompressed())
    {
        test_util::check_vector_verbose(channel, 25.0f);
    }
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Gpu codecs work with or without a gpu")
{
    // Without a usable gpu (e.g. the cpu build) every entry point falls back to the codec's cpu equivalent.
    const auto path = std::filesystem::current_path() / "images" / "tiled_cryptomatte.exr";
    const auto reference =
        compressed::image<float>::read(path, {}, {.codec = compressed::enums::codec::lz4}).get_decompressed();
    const auto same_bits = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
    for (const auto codec : {compressed::enums::codec::zstd_gpu, compressed::enums::codec::lz4_gpu})
    {
        INFO(compressed::enums::to_string(codec));
        const auto expected = compressed::cuda::is_available() ? codec : compressed::enums::s_gpu_codec_fallback.at(codec);

        auto image = compressed::image<float>::read(path, {}, {.codec = codec});
        CHECK(image.channel(0).codec() == expected);
        const auto decompressed = image.get_decompressed();
        REQUIRE(decompressed.size() == reference.size());
        for (size_t idx = 0; idx < reference.size(); ++idx)
        {
            CHECK(std::ranges::equal(decompressed[idx], reference[idx], same_bits));
        }

        auto lazy = compressed::channel<float>::zeros(64, 64, {.codec = codec});
        CHECK(lazy.codec() == expected);
        std::vector<float> chunk(lazy.chunk_elems(0), 1.0f);
        lazy.set_chunk(0, std::span<const float>(chunk));
        CHECK(lazy.get_decompressed() == std::vector<float>(64 * 64, 1.0f));
    }
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Image constructors reject channel names that do not match the channels")
{
    const std::vector<float> data(64 * 16, 1.0f);
    const std::vector<std::span<const float>> spans = {data, data};
    CHECK_THROWS_AS(compressed::image<float>(spans, 64, 16, {"R"}), std::invalid_argument);
    CHECK_NOTHROW(compressed::image<float>(spans, 64, 16, {}));
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("add_channel without a codec takes the image's codec and level")
{
    const std::vector<uint16_t> data(64 * 16, 3);
    compressed::image<uint16_t> image(
        std::vector<std::span<const uint16_t>>{data},
        64,
        16,
        {"R"},
        {.codec = compressed::enums::codec::zstd, .level = 2}
    );
    image.add_channel(std::span<const uint16_t>(data), 64, 16, "G");
    CHECK(image.channel(1).codec() == compressed::enums::codec::zstd);
    CHECK(image.channel(1).level() == 2);
    CHECK(image.get_decompressed().at(1) == data);
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("read takes channel names or indices, and the postprocess sees file channel indices")
{
    const auto path = std::filesystem::current_path() / "images" / "multilayer_1920x1080.exr";
    CHECK_THROWS_AS(
        compressed::image<float>::read(path, {.channel_names = {"R"}, .channel_indices = {0}}),
        std::invalid_argument
    );

    std::mutex mutex;
    std::set<size_t> seen;
    const auto image = compressed::image<float>::read(
        path,
        {
            .channel_names = {"A", "R"},
            .postprocess = [&](const size_t channel_idx, std::span<float>)
            {
                std::scoped_lock lock(mutex);
                seen.insert(channel_idx);
            }
        }
    );
    CHECK(image.channel_names() == std::vector<std::string>{"R", "A"});
    CHECK(seen == std::set<size_t>{0, 3});
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Errors are typed: missing files, unknown subimages and names, channels that do not fit")
{
    const auto images = std::filesystem::current_path() / "images";
    CHECK_THROWS_AS(compressed::image<float>::read(images / "missing.exr"), std::filesystem::filesystem_error);
    CHECK_THROWS_AS(
        compressed::image<float>::read(images / "multilayer_1920x1080.exr", {.subimage = 9}),
        std::out_of_range
    );

    const std::vector<float> data(64 * 16, 1.0f);
    const std::vector<std::span<const float>> one = {data};
    compressed::image<float> named(one, 64, 16, {"R"});
    CHECK_THROWS_AS(named.channel("X"), std::out_of_range);
    // Names are all or nothing.
    CHECK_THROWS_AS(named.add_channel(std::span<const float>(data), 64, 16), std::invalid_argument);
    compressed::image<float> unnamed(one, 64, 16);
    CHECK_THROWS_AS(unnamed.add_channel(std::span<const float>(data), 64, 16, "G"), std::invalid_argument);
    // Every channel shares the image's chunk size.
    CHECK_THROWS_AS(
        named.add_channel(std::span<const float>(data), 64, 16, "G", {.chunk_bytes = 64 * sizeof(float) * 4}),
        std::invalid_argument
    );
    CHECK(named.num_channels() == 1);
}


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Images and channels are owning containers, not views")
{
    static_assert(!std::ranges::view<compressed::image<float>>);
    static_assert(!std::ranges::view<compressed::channel<float>>);

    const compressed::image<float> empty;
    CHECK(empty.width() == 0);
    CHECK(empty.height() == 0);

    const std::vector<float> data(64 * 16, 2.0f);
    const compressed::image<float> image(std::vector<std::span<const float>>{data}, 64, 16, {"R"});
    CHECK(&image.channel(0) == &image.channel("R"));
    CHECK(image.channel(0).get_decompressed() == data);
}




// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Identical gpu chunks share their compressed bytes")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    // A grey AOV written as R = G = B plus a different A; several chunks per channel.
    constexpr size_t width = 512;
    constexpr size_t height = 1200;
    std::vector<float> grey(width * height);
    std::vector<float> alpha(width * height);
    for (size_t i = 0; i < grey.size(); ++i)
    {
        grey[i] = static_cast<float>((i % width) * 0.25 + (i / width) * 0.5);
        alpha[i] = static_cast<float>(i % 7);
    }
    compressed::image<float> image(
        std::vector<std::span<const float>>{grey, grey, grey, alpha},
        width,
        height,
        {"R", "G", "B", "A"},
        {.codec = compressed::enums::codec::zstd_gpu, .cross_channel = false}
    );
    REQUIRE(image.channel(0).num_chunks() > 1);
    const size_t grey_bytes = image.channel(0).compressed_bytes();
    CHECK(image.channel(1).compressed_bytes() == grey_bytes);
    CHECK(image.channel(2).compressed_bytes() == grey_bytes);
    CHECK(image.compressed_bytes() == grey_bytes + image.channel(3).compressed_bytes());
    auto decompressed = image.get_decompressed();
    CHECK(decompressed.at(0) == grey);
    CHECK(decompressed.at(1) == grey);
    CHECK(decompressed.at(2) == grey);
    CHECK(decompressed.at(3) == alpha);

    // Replacing an alias leaves the chunks it shared with untouched.
    std::vector<float> replacement(image.channel(1).chunk_elems(0), 3.0f);
    replacement[5] = 1.0f;
    image.channel(1).set_chunk(0, std::span<const float>(replacement));
    decompressed = image.get_decompressed();
    CHECK(decompressed.at(0) == grey);
    CHECK(decompressed.at(2) == grey);
    CHECK(std::equal(replacement.begin(), replacement.end(), decompressed.at(1).begin()));
    CHECK(std::equal(grey.begin() + static_cast<std::ptrdiff_t>(replacement.size()), grey.end(),
                     decompressed.at(1).begin() + static_cast<std::ptrdiff_t>(replacement.size())));
    CHECK(image.compressed_bytes() > grey_bytes + image.channel(3).compressed_bytes());
}
