#include "doctest.h"

#include <array>
#include <cstring>
#include <vector>

#include <OpenImageIO/half.h>

#include <compressed/image.h>
#include <compressed/cuda/compression.h>

#include "util.h"

// Compressing from and decompressing into device (gpu) memory must be bit-exact with the host paths, for every
// gpu codec and pixel type, including constant chunks (filled on the device) and the cpu-codec fallback.

namespace
{
    using compressed::cuda::device_span;

    constexpr std::array s_device_codecs = {
        compressed::enums::codec::lz4_gpu, compressed::enums::codec::snappy_gpu, compressed::enums::codec::zstd_gpu,
        compressed::enums::codec::deflate_gpu, compressed::enums::codec::gdeflate_gpu,
        compressed::enums::codec::cascaded_gpu,
        compressed::enums::codec::lz4  // cpu codec: download/upload fallback
    };

    constexpr size_t s_width = 700;
    constexpr size_t s_height = 300;
    // Small chunks so every channel spans several chunks plus a partial one.
    constexpr size_t s_chunk_size = 65536;
    constexpr size_t s_block_size = 16384;

    compressed::params params_for(const compressed::enums::codec codec)
    {
        return {.codec = codec, .level = 9, .block_bytes = s_block_size, .chunk_bytes = s_chunk_size};
    }

    /// Smooth ramp with noise and a sprinkling of raw bit patterns (NaN payloads, -0, denormals for floats).
    template <typename T>
    std::vector<T> make_pattern(const size_t count, const uint32_t seed)
    {
        std::vector<T> data(count);
        uint32_t state = seed;
        for (size_t i = 0; i < count; ++i)
        {
            state = state * 1664525u + 1013904223u;
            if constexpr (sizeof(T) == 4)
            {
                uint32_t bits = (i % 97 == 0) ? 0x7FC00000u + (state & 0xFF) : (i % 89 == 0) ? 0x80000000u
                    : static_cast<uint32_t>(0x3F800000u + (i * 13) + (state & 0x3F));
                std::memcpy(&data[i], &bits, sizeof(T));
            }
            else if constexpr (sizeof(T) == 2)
            {
                uint16_t bits = (i % 97 == 0) ? static_cast<uint16_t>(0x7E00 + (state & 0x1F))
                    : static_cast<uint16_t>(0x3C00 + (i % 2048) + (state & 0x7));
                std::memcpy(static_cast<void*>(&data[i]), &bits, sizeof(T));
            }
            else
            {
                data[i] = static_cast<T>((i / 7 + (state >> 29)) & 0xFF);
            }
        }
        return data;
    }

    /// A constant whose bytes are not all equal (exercises the doubling-copy device fill).
    template <typename T>
    T mixed_byte_constant()
    {
        if constexpr (sizeof(T) == 1)
        {
            return static_cast<T>(7);
        }
        else
        {
            T value{};
            const uint32_t bits = 0x3F81'0203u;
            std::memcpy(static_cast<void*>(&value), &bits, sizeof(T));
            return value;
        }
    }

    template <typename T>
    bool bit_equal(const std::vector<T>& a, const std::vector<T>& b)
    {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
    }

    template <typename T>
    compressed::cuda::cuda_device_buffer<T> upload(const std::vector<T>& host)
    {
        auto device = compressed::cuda::make_device_buffer<T>(host.size());
        compressed::cuda::cuda_api::instance().memcpy(device.get(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
        return device;
    }

    template <typename T>
    std::vector<T> download(const compressed::cuda::cuda_device_buffer<T>& device)
    {
        std::vector<T> host(device.size);
        compressed::cuda::cuda_api::instance().memcpy(host.data(), device.get(), device.bytes(), cudaMemcpyDeviceToHost);
        return host;
    }

    template <typename T>
    device_span<T> span_of(compressed::cuda::cuda_device_buffer<T>& buffer)
    {
        return device_span<T>(buffer.get(), buffer.size);
    }

    template <typename T>
    device_span<const T> const_span_of(compressed::cuda::cuda_device_buffer<T>& buffer)
    {
        return device_span<const T>(buffer.get(), buffer.size);
    }

    template <typename T>
    void channel_round_trip()
    {
        const auto source = make_pattern<T>(s_width * s_height, 1234u);
        auto device_source = upload(source);
        for (const auto codec : s_device_codecs)
        {
            INFO("codec ", compressed::enums::to_string(codec), " type ", typeid(T).name());
            compressed::channel<T> channel(
                const_span_of(device_source), s_width, s_height, params_for(codec)
            );
            CHECK(bit_equal(channel.get_decompressed(), source));

            auto device_out = compressed::cuda::make_device_buffer<T>(source.size());
            channel.get_decompressed(span_of(device_out));
            CHECK(bit_equal(download(device_out), source));

            // Asynchronous form: enqueue on a stream, then synchronize it ourselves.
            auto device_async = compressed::cuda::make_device_buffer<T>(source.size());
            channel.get_decompressed(span_of(device_async), cudaStreamPerThread);
            compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
            CHECK(bit_equal(download(device_async), source));
        }
    }

    template <typename T>
    void image_round_trip()
    {
        const size_t count = s_width * s_height;
        std::vector<std::vector<T>> channels = {
            make_pattern<T>(count, 1u),
            std::vector<T>(count, mixed_byte_constant<T>()),
            std::vector<T>(count, T{}),
            make_pattern<T>(count, 99u),
        };
        std::vector<compressed::cuda::cuda_device_buffer<T>> device_channels;
        std::vector<device_span<const T>> inputs;
        for (const auto& channel : channels)
        {
            device_channels.push_back(upload(channel));
            inputs.push_back(const_span_of(device_channels.back()));
        }

        for (const auto codec : s_device_codecs)
        {
            INFO("codec ", compressed::enums::to_string(codec), " type ", typeid(T).name());
            std::vector<compressed::cuda::cuda_device_buffer<T>> outputs;
            std::vector<device_span<T>> output_spans;
            for (size_t i = 0; i < channels.size(); ++i)
            {
                outputs.push_back(compressed::cuda::make_device_buffer<T>(count));
                output_spans.push_back(span_of(outputs.back()));
            }

            // device -> compressed -> device
            compressed::image<T> from_device(inputs, s_width, s_height, {}, params_for(codec));
            from_device.get_decompressed(std::span<const device_span<T>>(output_spans));
            for (size_t i = 0; i < channels.size(); ++i)
            {
                CHECK(bit_equal(download(outputs[i]), channels[i]));
            }
            CHECK(bit_equal(from_device.get_decompressed()[1], channels[1]));

            // host -> compressed (constant chunks take the host shortcut) -> device (filled on the device)
            std::vector<std::span<const T>> host_spans(channels.begin(), channels.end());
            compressed::image<T> from_host(host_spans, s_width, s_height, {}, params_for(codec));
            from_host.get_decompressed(std::span<const device_span<T>>(output_spans), cudaStreamPerThread);
            compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
            for (size_t i = 0; i < channels.size(); ++i)
            {
                CHECK(bit_equal(download(outputs[i]), channels[i]));
            }
        }
    }
}


TEST_CASE("Device I/O: channel round trip through device memory")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    channel_round_trip<uint8_t>();
    channel_round_trip<uint16_t>();
    channel_round_trip<uint32_t>();
    channel_round_trip<Imath::half>();
    channel_round_trip<float>();
}


TEST_CASE("Device I/O: image round trip with constant and zero channels")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    image_round_trip<uint8_t>();
    image_round_trip<uint16_t>();
    image_round_trip<uint32_t>();
    image_round_trip<Imath::half>();
    image_round_trip<float>();
}


TEST_CASE("Device I/O: host memory and wrong sizes are rejected")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    std::vector<float> host(s_width * s_height, 1.0f);
    CHECK_THROWS_AS(
        compressed::channel<float>(device_span<const float>(host.data(), host.size()), s_width, s_height),
        std::invalid_argument
    );

    auto device = upload(host);
    compressed::channel<float> channel(const_span_of(device), s_width, s_height);
    CHECK_THROWS_AS(channel.get_decompressed(device_span<float>(host.data(), host.size())), std::invalid_argument);
    CHECK_THROWS_AS(channel.get_decompressed(device_span<float>(device.get(), host.size() - 1)), std::invalid_argument);

    // The device constructors compress on `gpu_device`, so an invalid one is rejected rather than ignored.
    const compressed::params invalid_device{
        .codec = compressed::enums::codec::zstd_gpu,
        .gpu_device = compressed::cuda::device_count()
    };
    CHECK_THROWS_AS(
        compressed::channel<float>(const_span_of(device), s_width, s_height, invalid_device),
        std::invalid_argument
    );
    CHECK_THROWS_AS(
        compressed::image<float>(std::vector{const_span_of(device)}, s_width, s_height, {}, invalid_device),
        std::invalid_argument
    );
}


TEST_CASE("gpu_settings rejects invalid values, and one lane with small batches round-trips")
{
    const auto defaults = compressed::cuda::get_gpu_settings();
    auto settings = defaults;
    settings.lanes = 0;
    CHECK_THROWS_AS(compressed::cuda::set_gpu_settings(settings), std::invalid_argument);
    settings.lanes = 5;
    CHECK_THROWS_AS(compressed::cuda::set_gpu_settings(settings), std::invalid_argument);
    settings = defaults;
    settings.compress_batch_bytes = 0;
    CHECK_THROWS_AS(compressed::cuda::set_gpu_settings(settings), std::invalid_argument);

    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping the round trip");
        return;
    }
    struct restore_settings
    {
        compressed::cuda::gpu_settings settings;
        ~restore_settings()
        {
            compressed::cuda::set_gpu_settings(settings);
        }
    } restore{defaults};

    settings = defaults;
    settings.lanes = 1;
    settings.compress_batch_bytes = size_t{1} << 20;
    settings.decompress_batch_bytes = size_t{1} << 20;
    compressed::cuda::set_gpu_settings(settings);
    const auto source = make_pattern<float>(s_width * s_height, 99u);
    const compressed::image<float> image(
        std::vector<std::span<const float>>{source, source},
        s_width,
        s_height,
        {},
        {.codec = compressed::enums::codec::zstd_gpu, .chunk_bytes = s_chunk_size}
    );
    for (const auto& decompressed : image.get_decompressed())
    {
        CHECK(bit_equal(decompressed, source));
    }
}
