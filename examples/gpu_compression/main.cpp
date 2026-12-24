
#include <compressed/channel.h>
#include <compressed/cuda/gpu.h>
#include <compressed/enums.h>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <vector>


auto main() -> int
{
    // The *_gpu codecs compress the data on an NVIDIA gpu with nvcomp. If there is no gpu, or the CUDA runtime cannot
    // be loaded, they fall back to a cpu codec such as zstd for zstd_gpu, so this example always runs.
    //
    // Checking whether a gpu is available is therefore optional.
    if (compressed::cuda::is_available())
    {
        std::cout << "CUDA available, using the gpu codec path. Devices:\n";
        for (const auto& name : compressed::cuda::device_names())
        {
            std::cout << "  - " << name << '\n';
        }
    }
    else
    {
        std::cout << "No CUDA device available, the gpu codec will fall back to its cpu equivalent.\n";
    }

    // Some data to compress. A gradient compresses well and is cheap to verify.
    constexpr size_t width = 2048;
    constexpr size_t height = 2048;

    std::vector<uint16_t> data(width * height);
    std::iota(data.begin(), data.end(), uint16_t{0});

    // Constructing a channel with a gpu codec is the same as with a cpu codec.
    auto channel = compressed::channel<uint16_t>(
        std::span<const uint16_t>(data),
        width,
        height,
        {.codec = compressed::enums::codec::zstd_gpu});

    std::cout << "Uncompressed: " << channel.uncompressed_bytes() << " bytes\n";
    std::cout << "Compressed:   " << channel.compressed_bytes() << " bytes\n";

    // Compression is lossless for every codec.
    const auto decompressed = channel.get_decompressed();
    if (decompressed != data)
    {
        std::cerr << "Round-trip mismatch!\n";
        return 1;
    }
    std::cout << "Round-trip verified.\n";

    // If you have more than one gpu you can select the device to use by its index.
    if (compressed::cuda::is_available() && compressed::cuda::device_count() > 1)
    {
        auto on_second_device = compressed::channel<uint16_t>(
            std::span<const uint16_t>(data),
            width,
            height,
            {.codec = compressed::enums::codec::zstd_gpu, .gpu_device = 1});
        std::cout << "Also compressed on device 1: " << on_second_device.compressed_bytes() << " bytes\n";
    }

    return 0;
}
