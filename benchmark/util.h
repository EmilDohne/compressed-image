#pragma once

#include <OpenImageIO/half.h>
#include <OpenImageIO/imageio.h>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

/// \brief Read a number from an environment variable, or nullopt if it is not set or empty.
inline std::optional<size_t> env_optional(const char* name)
{
    const char* value = std::getenv(name);
    return value && *value ? std::optional<size_t>(std::stoull(value)) : std::nullopt;
}

/// The directory of the images, which can be changed with COMPRESSED_BENCH_IMAGES.
static const std::filesystem::path s_images_path = []
{
    const char* dir = std::getenv("COMPRESSED_BENCH_IMAGES");
    return dir && *dir ? std::filesystem::path(dir) : std::filesystem::current_path() / "images";
}();


/// \brief The name of a type for the names of the benchmarks.
template<typename T>
constexpr std::string_view type_name()
{
    if constexpr (std::is_same_v<T, uint8_t>)
    {
        return "uint8_t";
    }
    else if constexpr (std::is_same_v<T, uint16_t>)
    {
        return "uint16_t";
    }
    else if constexpr (std::is_same_v<T, uint32_t>)
    {
        return "uint32_t";
    }
    else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, Imath::half>)
    {
        return "half";
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return "float";
    }
    else
    {
        return "unknown_t";
    }
}

/// \brief The paths of all benchmark images.
inline std::vector<std::filesystem::path> get_images()
{
    std::vector<std::filesystem::path> result{};
    if (!std::filesystem::exists(s_images_path))
    {
        return result;
    }

    for (const auto& entry : std::filesystem::directory_iterator(s_images_path))
    {
        if (std::filesystem::is_regular_file(entry))
        {
            const auto ext = entry.path().extension();
            if (ext == ".exr" || ext == ".jpg" || ext == ".png" || ext == ".tiff" || ext == ".tif" || ext == ".bmp" ||
                ext == ".webp" || ext == ".tga" || ext == ".hdr")
            {
                result.push_back(entry.path());
            }
        }
    }
    return result;
}
