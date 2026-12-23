#include <OpenImageIO/half.h>
#include <OpenImageIO/imageio.h>
#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <execution>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Enable this to write a trace of the individual function calls to 'results.json', which can be opened with
// ui.perfetto.dev. Note that this affects the results, especially for the gpu codecs.
// #define _COMPRESSED_PROFILE 1

#include <compressed/detail/scoped_timer.h>
#include <compressed/enums.h>
#include <compressed/image.h>
#include <compressed/ranges.h>

#include "util.h"
#include "util/memory_sampling.h"

/// The number of iterations per benchmark repetition.
static const size_t s_iterations = env_optional("COMPRESSED_BENCH_ITERATIONS").value_or(3);

/// The block size, chunk size and compression level of every benchmark, or the defaults of the codec if not set.
static const std::optional<size_t> s_block_size = env_optional("COMPRESSED_BENCH_BLOCK_SIZE");
static const std::optional<size_t> s_chunk_size = env_optional("COMPRESSED_BENCH_CHUNK_SIZE");
static const std::optional<uint8_t> s_clevel = []
{
    const auto v = env_optional("COMPRESSED_BENCH_CLEVEL");
    return v ? std::optional<uint8_t>(static_cast<uint8_t>(*v)) : std::nullopt;
}();

/// Whether to build sparse levels while compressing (params::levels).
static const bool s_levels = env_optional("COMPRESSED_BENCH_LEVELS").value_or(0) != 0;

/// Whether to use cross-channel prediction (params::cross_channel).
static const std::optional<bool> s_cross_channel = []
{
    const auto v = env_optional("COMPRESSED_BENCH_CROSS_CHANNEL");
    return v ? std::optional<bool>(*v != 0) : std::nullopt;
}();

/// Whether to use cross-layer prediction (params::predict_layers).
static const bool s_predict_layers = env_optional("COMPRESSED_BENCH_PREDICT_LAYERS").value_or(0) != 0;

/// \brief The compression parameters for `codec` with the settings above.
compressed::params bench_params(const compressed::enums::codec codec)
{
    return {
        .codec = codec,
        .level = s_clevel,
        .block_bytes = s_block_size,
        .chunk_bytes = s_chunk_size,
        .levels = s_levels ? compressed::enums::levels::sparse : compressed::enums::levels::none,
        .cross_channel = s_cross_channel,
        .predict_layers = s_predict_layers};
}

/// \brief Read and compress the image with the settings above.
template<typename T>
compressed::image<T> read_compressed(const std::filesystem::path& image_path, compressed::enums::codec codec)
{
    return compressed::image<T>::read(image_path, {}, bench_params(codec));
}

// ##########################################################################
// Images for the benchmarks
// ##########################################################################

/// \brief The uncompressed channels of an image.
template<typename T>
struct planar_image
{
    size_t width = 0;
    size_t height = 0;
    std::vector<std::vector<T>> channels;
    std::vector<std::string> names;
};

/// The last image that was read and compressed with its key, so that consecutive benchmarks can share it.
static std::pair<std::string, std::shared_ptr<void>> s_planar_cache;
static std::pair<std::string, std::shared_ptr<void>> s_compressed_cache;

/// \brief The uncompressed channels of the image, or nullptr if it cannot be read.
template<typename T>
std::shared_ptr<const planar_image<T>> cached_planar(const std::filesystem::path& image_path)
{
    const std::string key = std::format("{}|{}", image_path.string(), type_name<T>());
    if (s_planar_cache.first != key)
    {
        // Release the previous image before reading the next one.
        s_compressed_cache = {};
        s_planar_cache = {};
        auto input_ptr = OIIO::ImageInput::open(image_path);
        if (!input_ptr)
        {
            return nullptr;
        }
        const OIIO::ImageSpec& spec = input_ptr->spec();
        auto image = std::make_shared<planar_image<T>>();
        image->width = static_cast<size_t>(spec.width);
        image->height = static_cast<size_t>(spec.height);
        image->names = spec.channelnames;
        std::vector<T> pixels(image->width * image->height * spec.nchannels);
        image->channels.assign(spec.nchannels, std::vector<T>(image->width * image->height));
        input_ptr->read_image(0, 0, 0, spec.nchannels, compressed::enums::get_type_desc<T>(), pixels.data());
        compressed::image_algo::deinterleave(std::span<const T>(pixels), image->channels);
        s_planar_cache = {key, image};
    }
    return std::static_pointer_cast<const planar_image<T>>(s_planar_cache.second);
}

/// \brief The compressed image, or nullptr if it cannot be read.
template<typename T, compressed::enums::codec Codec>
std::shared_ptr<compressed::image<T>> cached_compressed(const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return nullptr;
    }
    const std::string key =
        std::format("{}|{}|{}", image_path.string(), type_name<T>(), compressed::enums::to_string(Codec));
    if (s_compressed_cache.first != key)
    {
        s_compressed_cache = {};
        const std::vector<std::span<const T>> spans(planar->channels.begin(), planar->channels.end());
        s_compressed_cache = {
            key,
            std::make_shared<compressed::image<T>>(
                spans,
                planar->width,
                planar->height,
                planar->names,
                bench_params(Codec))};
    }
    return std::static_pointer_cast<compressed::image<T>>(s_compressed_cache.second);
}

/// \brief Whether `bytes` can be allocated on the device while leaving 3 GB for the library.
bool fits_on_device(const size_t bytes)
{
    const auto [free_bytes, total_bytes] = compressed::cuda::memory_info();
    return bytes + (size_t{3} << 30) <= free_bytes;
}

// ##########################################################################
// Benchmarks
// ##########################################################################

/// \brief Read the channels of an image with OpenImageIO.
template<typename T>
void bench_image_read_oiio(benchmark::State& state, const std::filesystem::path& image_path)
{
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto input_ptr = OIIO::ImageInput::open(image_path);
            if (!input_ptr)
            {
                return;
            }

            const OIIO::ImageSpec& spec = input_ptr->spec();
            std::vector<T> pixels(static_cast<size_t>(spec.width) * spec.height * spec.nchannels);
            std::vector<std::vector<T>> channels(
                spec.nchannels,
                std::vector<T>(static_cast<size_t>(spec.width) * spec.height));

            auto typedesc = compressed::enums::get_type_desc<T>();
            input_ptr->read_image(0, 0, 0, spec.nchannels, typedesc, static_cast<void*>(pixels.data()));

            compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
            benchmark::ClobberMemory();
        });
}

/// \brief Read an image and compress it.
template<typename T, compressed::enums::codec Codec>
void bench_image_read_compressed(benchmark::State& state, const std::filesystem::path& image_path)
{
    size_t compressed_size = 0;
    size_t uncompressed_size = 0;
    size_t gpu_resident = 0;
    double compression_ratio = 0;

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto image = read_compressed<T>(image_path, Codec);
            benchmark::DoNotOptimize(image);
            benchmark::ClobberMemory();
            compressed_size = image.compressed_bytes();
            // The device memory of the compressed image.
            gpu_resident = cuda_memory_tracker::get_bytes_used();
            uncompressed_size = image.uncompressed_bytes();
            compression_ratio = image.compression_ratio();
        });

    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
    state.counters["uncompressed_bytes"] = static_cast<double>(uncompressed_size);
    state.counters["compression_ratio"] = compression_ratio;
    state.counters["gpu_resident_mb"] = static_cast<double>(gpu_resident) / (1024.0 * 1024.0);
}

/// \brief Compress channels from host memory one by one.
template<typename T, compressed::enums::codec Codec>
void bench_construct_mem(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return;
    }

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            std::vector<compressed::channel<T>> compressed_channels;
            compressed_channels.reserve(planar->channels.size());
            for (const auto& channel : planar->channels)
            {
                compressed_channels
                    .emplace_back(std::span<const T>(channel), planar->width, planar->height, bench_params(Codec));
            }
            compressed_size = 0;
            for (const auto& channel : compressed_channels)
            {
                compressed_size += channel.compressed_bytes();
            }
            benchmark::DoNotOptimize(compressed_channels);
        });
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// \brief Compress an image from host memory.
template<typename T, compressed::enums::codec Codec>
void bench_construct_image_mem(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return;
    }
    const std::vector<std::span<const T>> spans(planar->channels.begin(), planar->channels.end());

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            compressed::image<T> image(spans, planar->width, planar->height, planar->names, bench_params(Codec));
            compressed_size = image.compressed_bytes();
            benchmark::DoNotOptimize(image);
        });
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// \brief Decompress an image into existing device memory.
template<typename T, compressed::enums::codec Codec>
void bench_decompress_device(benchmark::State& state, const std::filesystem::path& image_path)
{
    if (!compressed::enums::is_gpu_codec(Codec) || !compressed::cuda::is_available())
    {
        return;
    }
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    const size_t count = image->width() * image->height();
    if (!fits_on_device(count * image->num_channels() * sizeof(T)))
    {
        state.SkipWithMessage("the decompressed image does not fit in device memory");
        return;
    }
    std::vector<compressed::cuda::cuda_device_buffer<T>> buffers;
    std::vector<compressed::cuda::device_span<T>> outputs;
    for (size_t i = 0; i < image->num_channels(); ++i)
    {
        buffers.push_back(compressed::cuda::make_device_buffer<T>(count));
        outputs.emplace_back(buffers.back().get(), count);
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]() { image->get_decompressed(std::span<const compressed::cuda::device_span<T>>(outputs)); });
}

/// \brief Decompress the colour channels one by one, which also decompresses the channels they are predicted from.
template<typename T, compressed::enums::codec Codec, bool Device>
void bench_decompress_group_channels(benchmark::State& state, const std::filesystem::path& image_path)
{
    if (Device && (!compressed::enums::is_gpu_codec(Codec) || !compressed::cuda::is_available()))
    {
        return;
    }
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    std::vector<size_t> members;
    for (const auto& group : compressed::detail::colour_groups(image->channel_names()))
    {
        members.insert(members.end(), group.begin(), group.end());
    }
    if (members.empty())
    {
        state.SkipWithMessage("no colour groups");
        return;
    }
    const size_t count = image->width() * image->height();
    std::optional<compressed::cuda::cuda_device_buffer<T>> buffer;
    if constexpr (Device)
    {
        buffer = compressed::cuda::make_device_buffer<T>(count);
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            for (const size_t c : members)
            {
                if constexpr (Device)
                {
                    image->channel(c).get_decompressed(compressed::cuda::device_span<T>(buffer->get(), count));
                }
                else
                {
                    auto pixels = image->channel(c).get_decompressed();
                    benchmark::DoNotOptimize(pixels);
                }
            }
        });
    state.counters["channels"] = static_cast<double>(members.size());
}

/// \brief Decompress an image into new host memory.
template<typename T, compressed::enums::codec Codec>
void bench_decompress_host(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            auto data = image->get_decompressed();
            benchmark::DoNotOptimize(data);
        });
}

/// \brief Decompress an image into existing host memory.
template<typename T, compressed::enums::codec Codec>
void bench_decompress_host_reuse(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    std::vector<compressed::util::default_init_vector<T>> buffers(image->num_channels());
    std::vector<std::span<T>> outputs;
    for (auto& buffer : buffers)
    {
        buffer.resize(image->width() * image->height());
        outputs.emplace_back(buffer);
    }
    image->get_decompressed(std::span<const std::span<T>>(outputs));
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            image->get_decompressed(std::span<const std::span<T>>(outputs));
            benchmark::ClobberMemory();
        });
}

/// \brief The region to decompress, which is always in the center of the image.
enum class region_case
{
    /// 512 x 512 pixels of the first channel into device memory.
    one_device,
    /// 512 x 512 pixels of the first channel into host memory.
    one_host,
    /// 512 x 512 pixels of every channel into device memory.
    all_device,
    /// 256 columns of every channel into host memory.
    strip_all_host
};

/// \brief Decompress a region of an image into existing memory.
template<typename T, compressed::enums::codec Codec>
void bench_region(benchmark::State& state, const std::filesystem::path& image_path, const region_case which)
{
    const bool device = which == region_case::one_device || which == region_case::all_device;
    if (device && !compressed::cuda::is_available())
    {
        return;
    }
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    const size_t width = image->width();
    const size_t height = image->height();
    compressed::region area;
    if (which == region_case::strip_all_host)
    {
        area.width = std::min<size_t>(256, width);
        area.height = height;
    }
    else
    {
        area.width = std::min<size_t>(512, width);
        area.height = std::min<size_t>(512, height);
    }
    area.x = (width - area.width) / 2;
    area.y = (height - area.height) / 2;
    const size_t nch = which == region_case::one_device || which == region_case::one_host ? 1 : image->num_channels();

    std::vector<compressed::cuda::cuda_device_buffer<T>> device_buffers;
    std::vector<compressed::cuda::device_span<T>> device_outputs;
    std::vector<compressed::util::default_init_vector<T>> host_buffers;
    std::vector<std::span<T>> host_outputs;
    for (size_t c = 0; c < nch; ++c)
    {
        if (device)
        {
            device_buffers.push_back(compressed::cuda::make_device_buffer<T>(area.size()));
            device_outputs.emplace_back(device_buffers.back().get(), area.size());
        }
        else
        {
            host_buffers.emplace_back(area.size());
            host_outputs.emplace_back(host_buffers.back());
        }
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            switch (which)
            {
            case region_case::one_device:
                image->channels().front().get_decompressed(area, device_outputs.front());
                break;
            case region_case::one_host:
                image->channels().front().get_decompressed(area, host_outputs.front());
                break;
            case region_case::all_device:
                image->get_decompressed(area, std::span<const compressed::cuda::device_span<T>>(device_outputs));
                break;
            case region_case::strip_all_host:
                image->get_decompressed(area, std::span<const std::span<T>>(host_outputs));
                break;
            }
            benchmark::ClobberMemory();
        });
}

/// \brief Decompress an image at 1/2^shift of its resolution into existing host memory.
template<typename T, compressed::enums::codec Codec>
void bench_scaled(benchmark::State& state, const std::filesystem::path& image_path, const size_t shift)
{
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image || image->num_channels() == 0)
    {
        return;
    }
    const compressed::region all{.width = image->width(), .height = image->height()};
    const size_t count = image->channels().front().scaled_region(all, shift).size();
    std::vector<compressed::util::default_init_vector<T>> buffers(image->num_channels());
    std::vector<std::span<T>> outputs;
    for (auto& buffer : buffers)
    {
        buffer = compressed::util::default_init_vector<T>(count);
        outputs.emplace_back(buffer);
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            image->get_decompressed(all, shift, std::span<const std::span<T>>(outputs));
            benchmark::ClobberMemory();
        });
}

/// \brief A page-locked buffer of `count` elements for each channel, or none if the allocation fails.
template<typename T>
std::vector<compressed::cuda::cuda_host_ptr<T>> pinned_buffers(const size_t channels, const size_t count)
{
    std::vector<compressed::cuda::cuda_host_ptr<T>> buffers;
    try
    {
        for (size_t i = 0; i < channels; ++i)
        {
            buffers.push_back(compressed::cuda::make_host_mem<T>(count));
        }
    }
    catch (const std::exception&)
    {
        buffers.clear();
    }
    return buffers;
}

/// \brief Decompress an image into existing page-locked host memory.
template<typename T, compressed::enums::codec Codec>
void bench_decompress_host_pinned(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto image = cached_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    const size_t count = image->width() * image->height();
    auto buffers = pinned_buffers<T>(image->num_channels(), count);
    if (buffers.empty())
    {
        state.SkipWithMessage("the outputs could not be page-locked");
        return;
    }
    std::vector<std::span<T>> outputs;
    for (auto& buffer : buffers)
    {
        outputs.emplace_back(buffer.get(), count);
    }
    image->get_decompressed(std::span<const std::span<T>>(outputs));
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            image->get_decompressed(std::span<const std::span<T>>(outputs));
            benchmark::ClobberMemory();
        });
}

/// \brief Compress an image from page-locked host memory.
template<typename T, compressed::enums::codec Codec>
void bench_construct_image_mem_pinned(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return;
    }
    const size_t count = planar->width * planar->height;
    auto buffers = pinned_buffers<T>(planar->channels.size(), count);
    if (buffers.empty())
    {
        state.SkipWithMessage("the inputs could not be page-locked");
        return;
    }
    std::vector<std::span<const T>> spans;
    for (size_t i = 0; i < buffers.size(); ++i)
    {
        std::copy(planar->channels[i].begin(), planar->channels[i].end(), buffers[i].get());
        spans.emplace_back(buffers[i].get(), count);
    }

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            compressed::image<T> image(spans, planar->width, planar->height, planar->names, bench_params(Codec));
            compressed_size = image.compressed_bytes();
            benchmark::DoNotOptimize(image);
        });
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// \brief Compress an image from device memory.
template<typename T, compressed::enums::codec Codec>
void bench_construct_device(benchmark::State& state, const std::filesystem::path& image_path)
{
    if (!compressed::enums::is_gpu_codec(Codec) || !compressed::cuda::is_available())
    {
        return;
    }
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return;
    }
    if (!fits_on_device(planar->width * planar->height * planar->channels.size() * sizeof(T)))
    {
        state.SkipWithMessage("the image does not fit in device memory");
        return;
    }

    std::vector<compressed::cuda::cuda_device_buffer<T>> buffers;
    std::vector<compressed::cuda::device_span<const T>> inputs;
    for (const auto& channel : planar->channels)
    {
        buffers.push_back(compressed::cuda::make_device_buffer<T>(channel.size()));
        compressed::cuda::cuda_api::instance()
            .memcpy(buffers.back().get(), channel.data(), channel.size() * sizeof(T), cudaMemcpyHostToDevice);
        inputs.emplace_back(buffers.back().get(), channel.size());
    }

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            compressed::image<T> image(inputs, planar->width, planar->height, planar->names, bench_params(Codec));
            compressed_size = image.compressed_bytes();
            benchmark::DoNotOptimize(image);
        });
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// \brief Apply a gamma to a pixel, which is the work that the iter_* benchmarks do. Negative values keep their sign.
template<typename T>
T gamma_shift(const T pixel, const float exponent)
{
    if constexpr (std::is_integral_v<T>)
    {
        constexpr double max = static_cast<double>(std::numeric_limits<T>::max());
        return static_cast<T>(std::pow(static_cast<double>(pixel) / max, static_cast<double>(exponent)) * max + 0.5);
    }
    else
    {
        const float value = static_cast<float>(pixel);
        return static_cast<T>(std::copysign(std::pow(std::abs(value), exponent), value));
    }
}

/// \brief Alternates between a gamma of 1/2.2 and 2.2, so modifying an image repeatedly keeps it close to the original.
struct gamma_exponent
{
    size_t run = 0;

    float next()
    {
        return run++ % 2 == 0 ? 1.0f / 2.2f : 2.2f;
    }
};

/// \brief A compressed image that the benchmark can modify, or nullopt if it cannot be read.
template<typename T, compressed::enums::codec Codec>
std::optional<compressed::image<T>> make_compressed(const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return std::nullopt;
    }
    const std::vector<std::span<const T>> spans(planar->channels.begin(), planar->channels.end());
    return compressed::image<T>(spans, planar->width, planar->height, planar->names, bench_params(Codec));
}

/// \brief Modify the uncompressed channels of an image.
template<typename T>
void bench_image_iteration_normal(benchmark::State& state, const std::filesystem::path& image_path)
{
    const auto planar = cached_planar<T>(image_path);
    if (!planar)
    {
        return;
    }
    auto channels = planar->channels;
    gamma_exponent gamma;

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const float exponent = gamma.next();
            for (auto& channel : channels)
            {
                std::for_each(
                    std::execution::par_unseq,
                    channel.begin(),
                    channel.end(),
                    [exponent](auto& pixel) { pixel = gamma_shift(pixel, exponent); });
            }
            benchmark::ClobberMemory();
        });
}

/// \brief Modify an image chunk by chunk.
template<typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = make_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    gamma_exponent gamma;

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const float exponent = gamma.next();
            for (auto& channel : image->channels())
            {
                for (auto chunk_span : channel)
                {
                    std::for_each(
                        std::execution::par_unseq,
                        chunk_span.begin(),
                        chunk_span.end(),
                        [exponent](auto& pixel) { pixel = gamma_shift(pixel, exponent); });
                }
            }
            benchmark::ClobberMemory();
        });
    state.counters["compressed_bytes"] = static_cast<double>(image->compressed_bytes());
}

/// \brief Modify the first three channels of an image together, chunk by chunk.
template<typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed_zip(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = make_compressed<T, Codec>(image_path);
    if (!image || image->num_channels() < 3)
    {
        return;
    }
    gamma_exponent gamma;

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const float exponent = gamma.next();
            auto [channel_r, channel_g, channel_b] = image->channels(0, 1, 2);
            for (auto [chunk_r, chunk_g, chunk_b] : compressed::ranges::zip(channel_r, channel_g, channel_b))
            {
                auto gen = compressed::ranges::zip(chunk_r, chunk_g, chunk_b);
                std::for_each(
                    std::execution::par_unseq,
                    gen.begin(),
                    gen.end(),
                    [exponent](auto pixels)
                    {
                        auto& [r, g, b] = pixels;
                        r = gamma_shift(r, exponent);
                        g = gamma_shift(g, exponent);
                        b = gamma_shift(b, exponent);
                    });
            }
            benchmark::ClobberMemory();
        });
}

/// \brief Decompress an image and modify the result without compressing it again.
template<typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed_get_decompressed(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = make_compressed<T, Codec>(image_path);
    if (!image)
    {
        return;
    }
    gamma_exponent gamma;

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const float exponent = gamma.next();
            auto data = image->get_decompressed();
            for (auto& channel : data)
            {
                std::for_each(
                    std::execution::par_unseq,
                    channel.begin(),
                    channel.end(),
                    [exponent](auto& pixel) { pixel = gamma_shift(pixel, exponent); });
            }
            benchmark::ClobberMemory();
        });
}

// ##########################################################################
// Registration
// ##########################################################################

constexpr std::array s_all_codecs = {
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

/// \brief Register the benchmarks of a codec.
template<typename T, size_t CodecIdx>
void register_codec_benchmarks_for_type(
    const std::filesystem::path& image,
    const std::string& filename,
    std::string_view tname)
{
    constexpr auto codec = s_all_codecs[CodecIdx];
    const std::string_view cname = compressed::enums::to_string(codec);

    benchmark::RegisterBenchmark(
        std::format("read_compressed<{}_{}>/{}", tname, cname, filename),
        &bench_image_read_compressed<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("construct_mem<{}_{}>/{}", tname, cname, filename),
        &bench_construct_mem<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("construct_image_mem<{}_{}>/{}", tname, cname, filename),
        &bench_construct_image_mem<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("decompress_host<{}_{}>/{}", tname, cname, filename),
        &bench_decompress_host<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);
    benchmark::RegisterBenchmark(
        std::format("decompress_host_reuse<{}_{}>/{}", tname, cname, filename),
        &bench_decompress_host_reuse<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("decompress_group_channels_host<{}_{}>/{}", tname, cname, filename),
        &bench_decompress_group_channels<T, codec, false>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    if (compressed::enums::is_gpu_codec(codec))
    {
        benchmark::RegisterBenchmark(
            std::format("decompress_group_channels_device<{}_{}>/{}", tname, cname, filename),
            &bench_decompress_group_channels<T, codec, true>,
            image)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
        benchmark::RegisterBenchmark(
            std::format("decompress_device<{}_{}>/{}", tname, cname, filename),
            &bench_decompress_device<T, codec>,
            image)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
        benchmark::RegisterBenchmark(
            std::format("construct_device<{}_{}>/{}", tname, cname, filename),
            &bench_construct_device<T, codec>,
            image)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
        benchmark::RegisterBenchmark(
            std::format("decompress_host_pinned<{}_{}>/{}", tname, cname, filename),
            &bench_decompress_host_pinned<T, codec>,
            image)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
        benchmark::RegisterBenchmark(
            std::format("construct_image_mem_pinned<{}_{}>/{}", tname, cname, filename),
            &bench_construct_image_mem_pinned<T, codec>,
            image)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
    }

    for (const auto& [name, which] :
         {std::pair{"region_one_device", region_case::one_device},
          std::pair{"region_one_host", region_case::one_host},
          std::pair{"region_all_device", region_case::all_device},
          std::pair{"region_strip_all_host", region_case::strip_all_host}})
    {
        benchmark::RegisterBenchmark(
            std::format("{}<{}_{}>/{}", name, tname, cname, filename),
            &bench_region<T, codec>,
            image,
            which)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
    }

    for (const size_t shift : {size_t{2}, size_t{4}})
    {
        benchmark::RegisterBenchmark(
            std::format("scaled_host_{}<{}_{}>/{}", size_t{1} << shift, tname, cname, filename),
            &bench_scaled<T, codec>,
            image,
            shift)
            ->Unit(benchmark::kMillisecond)
            ->Iterations(s_iterations);
    }

    benchmark::RegisterBenchmark(
        std::format("iter_chunked<{}_{}>/{}", tname, cname, filename),
        &bench_image_iteration_compressed<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("iter_zip_rgb<{}_{}>/{}", tname, cname, filename),
        &bench_image_iteration_compressed_zip<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);
    benchmark::RegisterBenchmark(
        std::format("iter_get_decompressed<{}_{}>/{}", tname, cname, filename),
        &bench_image_iteration_compressed_get_decompressed<T, codec>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);
}

/// \brief Register the benchmarks of every codec for a type.
template<typename T, size_t... Is>
void register_benchmarks_for_type_impl(const std::filesystem::path& image, std::index_sequence<Is...>)
{
    const std::string filename = image.filename().string();
    const std::string_view tname = type_name<T>();

    // These do not use a codec.
    benchmark::RegisterBenchmark(std::format("read_oiio<{}>/{}", tname, filename), &bench_image_read_oiio<T>, image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
        std::format("iter_no_compression<{}>/{}", tname, filename),
        &bench_image_iteration_normal<T>,
        image)
        ->Unit(benchmark::kMillisecond)
        ->Iterations(s_iterations);

    (register_codec_benchmarks_for_type<T, Is>(image, filename, tname), ...);
}

/// \brief Register the benchmarks of every codec for a type.
template<typename T>
void register_benchmarks_for_type(const std::filesystem::path& image)
{
    register_benchmarks_for_type_impl<T>(image, std::make_index_sequence<s_all_codecs.size()>());
}

/// \brief Register the benchmarks of every image and type.
template<typename... Types>
void register_all_permutations(const std::vector<std::filesystem::path>& images)
{
    for (const auto& image : images)
    {
        (register_benchmarks_for_type<Types>(image), ...);
    }
}

// ##########################################################################
// Main
// ##########################################################################

auto main(int argc, char** argv) -> int
{
    cuda_memory_tracker::initialize();
    compressed::detail::instrumentor::get().begin_session();

    // The settings that tools/ab_bench.py can change with --env.
    auto gpu_settings = compressed::cuda::get_gpu_settings();
    if (const auto lanes = env_optional("COMPRESSED_GPU_LANES"))
    {
        gpu_settings.lanes = *lanes;
    }
    if (const auto mb = env_optional("COMPRESSED_GPU_COMPRESS_BATCH_MB"))
    {
        gpu_settings.compress_batch_bytes = *mb << 20;
    }
    if (const auto mb = env_optional("COMPRESSED_GPU_DECOMPRESS_BATCH_MB"))
    {
        gpu_settings.decompress_batch_bytes = *mb << 20;
    }
    if (const auto mb = env_optional("COMPRESSED_GPU_STAGING_MB"))
    {
        gpu_settings.staging_bytes = *mb << 20;
    }
    if (const auto f2h = env_optional("COMPRESSED_GPU_F2H"))
    {
        gpu_settings.f2h = *f2h != 0;
    }
    if (const auto quant = env_optional("COMPRESSED_GPU_QUANT"))
    {
        gpu_settings.quant = *quant != 0;
    }
    if (const auto mb = env_optional("COMPRESSED_GPU_PARENT_CACHE_MB"))
    {
        gpu_settings.parent_cache_bytes = *mb << 20;
    }
    compressed::cuda::set_gpu_settings(gpu_settings);

    const auto images = get_images();

    register_all_permutations<uint8_t, uint16_t, uint32_t, Imath::half, float>(images);

    // tools/ab_bench.py needs each result as soon as it is printed.
    std::cout << std::unitbuf;
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();

    // Release the device memory while CUDA is still loaded.
    s_compressed_cache = {};
    s_planar_cache = {};
    compressed::detail::instrumentor::get().end_session();
    return 0;
}
