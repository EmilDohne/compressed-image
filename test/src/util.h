#pragma once

#include <compressed/cuda/gpu.h>
#include <compressed/enums.h>
#include <compressed/image_algo.h>
#include <cstring>
#include <filesystem>
#include <format>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
#include <OpenImageIO/imageio.h>
#endif

#include "doctest.h"
#include "half.h"

// Let doctest print Imath::half.
namespace doctest
{
    template<>
    struct StringMaker<Imath::half>
    {
        static String convert(const Imath::half& value)
        {
            return toString(static_cast<float>(value));
        }
    };
} // namespace doctest

namespace test_util
{
    /// \brief Whether two contiguous ranges hold the same bits. This differs from comparing values for NaNs and -0.0.
    template<std::ranges::contiguous_range A, std::ranges::contiguous_range B>
    bool bit_equal(const A& a, const B& b)
    {
        using T = std::ranges::range_value_t<A>;
        static_assert(std::is_same_v<T, std::ranges::range_value_t<B>>, "bit_equal compares ranges of one type");
        const size_t bytes = std::ranges::size(a) * sizeof(T);
        return std::ranges::size(a) == std::ranges::size(b) &&
               (bytes == 0 || std::memcmp(std::ranges::data(a), std::ranges::data(b), bytes) == 0);
    }

#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE
    /// \brief Read the channels of an image with OpenImageIO.
    ///
    /// \tparam T The type to convert the pixels to.
    /// \param filepath The path of the image.
    /// \param subimage The subimage to read.
    ///
    /// \return The pixels of each channel.
    ///
    /// \throws std::runtime_error if the image fails to open or read.
    template<typename T>
    std::vector<std::vector<T>> read_oiio(std::filesystem::path filepath, int subimage = 0)
    {
        auto input_ptr = OIIO::ImageInput::open(filepath.string());
        if (!input_ptr)
        {
            throw std::runtime_error(std::format("Failed to open image {}", filepath.string()));
        }
        auto res = input_ptr->seek_subimage(subimage, 0);
        if (!res)
        {
            throw std::runtime_error(std::format("Image {} does not contain subimage {}", filepath.string(), subimage));
        }
        const OIIO::ImageSpec& spec = input_ptr->spec();
        std::vector<T> pixels(static_cast<size_t>(spec.width) * spec.height * spec.nchannels);
        std::vector<std::vector<T>> channels;
        for ([[maybe_unused]] auto _ : std::views::iota(0, spec.nchannels))
        {
            channels.push_back(std::vector<T>(static_cast<size_t>(spec.width) * spec.height));
        }

        auto typedesc = compressed::enums::get_type_desc<T>();
        auto ok = input_ptr->read_image(subimage, 0, 0, spec.nchannels, typedesc, static_cast<void*>(pixels.data()));
        if (!ok)
        {
            throw std::runtime_error(
                std::format("Image {} failed to read because: {}", filepath.string(), input_ptr->geterror()));
        }
        compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
        return channels;
    }
#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE


    /// \brief Check that the channels of two images are equal.
    ///
    /// \tparam T The type of the pixels.
    /// \param a The first image.
    /// \param b The second image.
    /// \param name The name of the images for the error message.
    ///
    /// \throws std::runtime_error if the images differ in structure or content.
    template<typename T>
    void compare_images(std::vector<std::vector<T>> a, std::vector<std::vector<T>> b, std::string name)
    {
        if (a.size() != b.size())
        {
            throw std::runtime_error(
                std::format(
                    "{}: Error while comparing images, mismatch in number of channels {} : {}",
                    name,
                    a.size(),
                    b.size()));
        }

        for (auto channel_idx : std::views::iota(static_cast<size_t>(0), a.size()))
        {
            if (a[channel_idx].size() != b[channel_idx].size())
            {
                throw std::runtime_error(
                    std::format(
                        "{}: Error while comparing images, mismatch in number of items while comparing channel {} a: "
                        "{:L} b: {:L}",
                        name,
                        channel_idx,
                        a[channel_idx].size(),
                        b[channel_idx].size()));
            }

            for (auto i : std::views::iota(static_cast<size_t>(0), a[channel_idx].size()))
            {
                if (a[channel_idx][i] != b[channel_idx][i])
                {
                    throw std::runtime_error(
                        std::format(
                            "{}: Error while comparing images, mismatch at element {} in channel {}. a: {}, b: {}",
                            name,
                            i,
                            channel_idx,
                            a[channel_idx][i],
                            b[channel_idx][i]));
                }
            }
        }
    }


    /// \brief Run a test for each of the types.
    template<typename... Types, typename Lambda>
    void parametrize(Lambda&& lambda)
    {
        (
            [&]<typename T>()
            {
                if constexpr (std::is_same_v<T, Imath::half>)
                {
                    SUBCASE("<half>")
                    lambda(T{});
                }
                else
                {
                    const std::string name = std::format("<{}>", typeid(T).name());
                    SUBCASE(name.c_str())
                    lambda(T{});
                }
            }.template operator()<Types>(),
            ...);
    }

    /// \brief Run a test for each of the codecs. The gpu codecs are skipped if there is no gpu.
    template<typename Lambda>
    void parametrize_codecs(Lambda&& lambda)
    {
        constexpr std::array all_codecs = {
            compressed::enums::codec::blosclz,
            compressed::enums::codec::lz4,
            compressed::enums::codec::lz4hc,
            compressed::enums::codec::zstd,
            compressed::enums::codec::lz4_gpu,
            compressed::enums::codec::snappy_gpu,
            compressed::enums::codec::zstd_gpu,
            compressed::enums::codec::deflate_gpu,
            compressed::enums::codec::gdeflate_gpu,
            compressed::enums::codec::cascaded_gpu};

        for (const auto codec : all_codecs)
        {
            if (compressed::enums::is_gpu_codec(codec) && !compressed::cuda::is_available())
            {
                continue;
            }

            // The subcase refers to the string.
            const std::string codec_name = std::string(compressed::enums::to_string(codec));

            SUBCASE(codec_name.c_str())
            {
                lambda(codec);
            }
        }
    }

    namespace detail
    {
        template<typename Container1, typename Container2>
        concept container_pair = requires(Container1 x, Container2 y) {
            { x.size() } -> std::convertible_to<std::size_t>;
            { y.size() } -> std::convertible_to<std::size_t>;
            { x[0] } -> std::same_as<decltype(y[0])>;
        };

        template<typename Container, typename T>
        concept container_and_value = requires(Container x, T val) {
            { x.size() } -> std::convertible_to<std::size_t>;
            { x[0] != val } -> std::convertible_to<bool>;
        };
    } // namespace detail


    /// \brief Check that two containers are equal, which prints the index of the first difference.
    template<typename Container1, typename Container2>
        requires detail::container_pair<Container1, Container2>
    void check_vector_verbose(const Container1& x, const Container2& y)
    {
        REQUIRE(x.size() == y.size());
        for (size_t i = 0; i < x.size(); ++i)
        {
            if (x[i] != y[i])
            {
                REQUIRE_MESSAGE(x[i] == y[i], "Failed vector index: " << i);
            }
        }
    }

    /// \brief Check that every element of a container is `y`, which prints the index of the first difference.
    template<typename Container, typename T>
        requires detail::container_and_value<Container, T>
    void check_vector_verbose(const Container& x, T y)
    {
        for (size_t i = 0; i < x.size(); ++i)
        {
            if (x[i] != y)
            {
                REQUIRE_MESSAGE(x[i] == y, "Failed vector index: " << i);
            }
        }
    }
} // namespace test_util
