#include <iostream>
#include <vector>
#include <filesystem>
#include <execution>
#include <algorithm>
#include <span>
#include <string_view>
#include <optional>
#include <utility>

#include <benchmark/benchmark.h>
#include <OpenImageIO/imageio.h>
#include <OpenImageIO/half.h>

// Re-enable this if you wish to see json profiling of all the individual function calls. This adds some overhead so
// we disable this by default. The json is called 'results.json' and will live in the same directory as the benchmark
// executable. The trace is ui.perfetto.dev compatible.
// Note:
//      This more heavily affects gpu benchmarks as we do more verbose tracking there. This should only be used if you
//      want to debug performance issues in the library as it might skew the results.
// #define _COMPRESSED_PROFILE 1

#include <compressed/enums.h>
#include <compressed/image.h>
#include <compressed/ranges.h>
#include <compressed/detail/scoped_timer.h>

#include "util/memory_sampling.h"
#include "util.h"

/// The number of executions per benchmark
constexpr static size_t s_iterations = 3;

/// Block/chunk size and compression level for every benchmark: the per-codec defaults (compressed::get_codec_defaults)
/// unless overridden for sweeps. blosc2 maps zstd clevel 9 to zstd level 22.
static const std::optional<size_t> s_block_size = env_optional("COMPRESSED_BENCH_BLOCK_SIZE");
static const std::optional<size_t> s_chunk_size = env_optional("COMPRESSED_BENCH_CHUNK_SIZE");
static const std::optional<uint8_t> s_clevel = [] { const auto v = env_optional("COMPRESSED_BENCH_CLEVEL");
    return v ? std::optional<uint8_t>(static_cast<uint8_t>(*v)) : std::nullopt; }();

template <typename T>
compressed::image<T> read_compressed(const std::filesystem::path& image_path, compressed::enums::codec codec)
{
    return compressed::image<T>::read(image_path, 0, codec, s_clevel, s_block_size, s_chunk_size);
}

// ============================================================================
// BENCHMARK DEFINITIONS
// ============================================================================

template <typename T>
void bench_image_read_oiio(benchmark::State& state, const std::filesystem::path& image_path)
{
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto input_ptr = OIIO::ImageInput::open(image_path);
            if (!input_ptr) return;

            const OIIO::ImageSpec& spec = input_ptr->spec();
            std::vector<T> pixels(static_cast<size_t>(spec.width) * spec.height * spec.nchannels);
            std::vector<std::vector<T>> channels(
                spec.nchannels,
                std::vector<T>(static_cast<size_t>(spec.width) * spec.height)
            );

            auto typedesc = compressed::enums::get_type_desc<T>();
            input_ptr->read_image(0, 0, 0, spec.nchannels, typedesc, static_cast<void*>(pixels.data()));

            compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
            benchmark::ClobberMemory();
        }
    );
}

template <typename T, compressed::enums::codec Codec>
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
            // Pass 0 for subimage, followed by the specific Codec
            auto image = read_compressed<T>(image_path, Codec);
            benchmark::DoNotOptimize(image);
            benchmark::ClobberMemory();
            compressed_size = image.compressed_bytes();
            // Device memory still held once the read finished, i.e. what keeping the compressed image costs in VRAM.
            gpu_resident = cuda_memory_tracker::get_bytes_used();
            uncompressed_size = image.uncompressed_bytes();
            compression_ratio = image.compression_ratio();
        }
    );

    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
    state.counters["uncompressed_bytes"] = static_cast<double>(uncompressed_size);
    state.counters["compression_ratio"] = compression_ratio;
    state.counters["gpu_resident_mb"] = static_cast<double>(gpu_resident) / (1024.0 * 1024.0);
}

/// In-memory construction: compress already-decoded planar channels (numpy/Python and C++ buffer users), the
/// path `read` does not cover. Pixels are read and deinterleaved outside the timed region.
template <typename T, compressed::enums::codec Codec>
void bench_construct_mem(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto input_ptr = OIIO::ImageInput::open(image_path);
    if (!input_ptr) return;
    const OIIO::ImageSpec& spec = input_ptr->spec();
    const auto width = static_cast<size_t>(spec.width);
    const auto height = static_cast<size_t>(spec.height);
    std::vector<T> pixels(width * height * spec.nchannels);
    std::vector<std::vector<T>> channels(spec.nchannels, std::vector<T>(width * height));
    input_ptr->read_image(0, 0, 0, spec.nchannels, compressed::enums::get_type_desc<T>(), pixels.data());
    compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
    pixels = {};

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            std::vector<compressed::channel<T>> compressed_channels;
            compressed_channels.reserve(channels.size());
            for (const auto& channel : channels)
            {
                compressed_channels.emplace_back(
                    std::span<const T>(channel), width, height, Codec, s_clevel, s_block_size, s_chunk_size
                );
            }
            compressed_size = 0;
            for (const auto& channel : compressed_channels)
            {
                compressed_size += channel.compressed_bytes();
            }
            benchmark::DoNotOptimize(compressed_channels);
        }
    );
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// The image(vector<span>) constructor, which Python's Image(list of arrays) uses. Pixels are read and
/// deinterleaved outside the timed region.
template <typename T, compressed::enums::codec Codec>
void bench_construct_image_mem(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto input_ptr = OIIO::ImageInput::open(image_path);
    if (!input_ptr) return;
    const OIIO::ImageSpec& spec = input_ptr->spec();
    const auto width = static_cast<size_t>(spec.width);
    const auto height = static_cast<size_t>(spec.height);
    std::vector<T> pixels(width * height * spec.nchannels);
    std::vector<std::vector<T>> channels(spec.nchannels, std::vector<T>(width * height));
    input_ptr->read_image(0, 0, 0, spec.nchannels, compressed::enums::get_type_desc<T>(), pixels.data());
    compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
    pixels = {};
    std::vector<std::span<const T>> spans(channels.begin(), channels.end());

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            compressed::image<T> image(spans, width, height, {}, Codec, s_clevel, s_block_size, s_chunk_size);
            compressed_size = image.compressed_bytes();
            benchmark::DoNotOptimize(image);
        }
    );
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

/// Decompress a compressed image straight into device buffers (one per channel). Device buffers are allocated
/// outside the timed region; compare against iter_get_decompressed (into host vectors).
template <typename T, compressed::enums::codec Codec>
void bench_decompress_device(benchmark::State& state, const std::filesystem::path& image_path)
{
    if (!compressed::enums::is_gpu_codec(Codec) || !compressed::cuda::is_available()) return;
    auto image = compressed::image<T>::read(image_path, 0, Codec, s_clevel, s_block_size, s_chunk_size);
    const size_t count = image.width() * image.height();
    std::vector<compressed::cuda::cuda_device_buffer<T>> buffers;
    std::vector<compressed::cuda::device_span<T>> outputs;
    for (size_t i = 0; i < image.num_channels(); ++i)
    {
        buffers.push_back(compressed::cuda::make_device_buffer<T>(count));
        outputs.emplace_back(buffers.back().get(), count);
    }
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            image.get_decompressed(std::span<const compressed::cuda::device_span<T>>(outputs));
        }
    );
}

/// Decompress every channel into new host vectors: the plain `get_decompressed()` call and nothing else, so its
/// time is the decompression throughput to host (output allocation included, as a caller pays it).
/// iter_get_decompressed additionally writes every pixel inside the timed region.
template <typename T, compressed::enums::codec Codec>
void bench_decompress_host(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = compressed::image<T>::read(image_path, 0, Codec, s_clevel, s_block_size, s_chunk_size);
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            auto data = image.get_decompressed();
            benchmark::DoNotOptimize(data);
        }
    );
}

/// Compress planar channels that already live in device memory (uploaded outside the timed region); compare
/// against construct_image_mem (host memory).
template <typename T, compressed::enums::codec Codec>
void bench_construct_device(benchmark::State& state, const std::filesystem::path& image_path)
{
    if (!compressed::enums::is_gpu_codec(Codec) || !compressed::cuda::is_available()) return;
    auto input_ptr = OIIO::ImageInput::open(image_path);
    if (!input_ptr) return;
    const OIIO::ImageSpec& spec = input_ptr->spec();
    const auto width = static_cast<size_t>(spec.width);
    const auto height = static_cast<size_t>(spec.height);
    std::vector<T> pixels(width * height * spec.nchannels);
    std::vector<std::vector<T>> channels(spec.nchannels, std::vector<T>(width * height));
    input_ptr->read_image(0, 0, 0, spec.nchannels, compressed::enums::get_type_desc<T>(), pixels.data());
    compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);
    pixels = {};

    std::vector<compressed::cuda::cuda_device_buffer<T>> buffers;
    std::vector<compressed::cuda::device_span<const T>> inputs;
    for (const auto& channel : channels)
    {
        buffers.push_back(compressed::cuda::make_device_buffer<T>(channel.size()));
        compressed::cuda::cuda_api::instance().memcpy(
            buffers.back().get(), channel.data(), channel.size() * sizeof(T), cudaMemcpyHostToDevice
        );
        inputs.emplace_back(buffers.back().get(), channel.size());
    }
    channels = {};

    size_t compressed_size = 0;
    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            compressed::image<T> image(inputs, width, height, {}, Codec, s_clevel, s_block_size, s_chunk_size);
            compressed_size = image.compressed_bytes();
            benchmark::DoNotOptimize(image);
        }
    );
    state.counters["compressed_bytes"] = static_cast<double>(compressed_size);
}

template <typename T>
void bench_image_iteration_normal(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto input_ptr = OIIO::ImageInput::open(image_path);
    if (!input_ptr) return;
    const OIIO::ImageSpec& spec = input_ptr->spec();
    std::vector<T> pixels(static_cast<size_t>(spec.width) * spec.height * spec.nchannels);
    std::vector<std::vector<T>> channels(spec.nchannels, std::vector<T>(spec.width * spec.height));

    auto typedesc = compressed::enums::get_type_desc<T>();
    input_ptr->read_image(0, 0, 0, spec.nchannels, typedesc, static_cast<void*>(pixels.data()));
    compressed::image_algo::deinterleave(std::span<const T>(pixels), channels);


    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();

            for (auto& channel : channels)
            {
                std::for_each(
                    std::execution::par_unseq,
                    channel.begin(),
                    channel.end(),
                    [](auto& pixel)
                    {
                        pixel = static_cast<T>(25);
                    }
                );
            }
            benchmark::ClobberMemory();
        }
    );
}

template <typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = read_compressed<T>(image_path, Codec);

    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();

            for (auto& channel : image.channels())
            {
                for (auto chunk_span : channel)
                {
                    std::for_each(
                        std::execution::par_unseq,
                        chunk_span.begin(),
                        chunk_span.end(),
                        [](auto& pixel)
                        {
                            pixel = static_cast<T>(25);
                        }
                    );
                }
            }
            benchmark::ClobberMemory();
        }
    );
}

template <typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed_zip(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = read_compressed<T>(image_path, Codec);


    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();


            auto [channel_r, channel_g, channel_b] = image.channels(0, 1, 2);
            for (auto [chunk_r, chunk_g, chunk_b] : compressed::ranges::zip(channel_r, channel_g, channel_b))
            {
                auto gen = compressed::ranges::zip(chunk_r, chunk_g, chunk_b);
                std::for_each(
                    std::execution::par_unseq,
                    gen.begin(),
                    gen.end(),
                    [](auto pixels)
                    {
                        auto& [r, g, b] = pixels;
                        r = static_cast<T>(25);
                        g = static_cast<T>(25);
                        b = static_cast<T>(25);
                    }
                );
            }
            benchmark::ClobberMemory();
        }
    );
}

template <typename T, compressed::enums::codec Codec>
void bench_image_iteration_compressed_get_decompressed(benchmark::State& state, const std::filesystem::path& image_path)
{
    auto image = read_compressed<T>(image_path, Codec);


    bench_util::run_with_memory_sampling(
        state,
        [&]()
        {
            _COMPRESSED_PROFILE_FUNCTION();

            auto data = image.get_decompressed();
            for (auto& channel : data)
            {
                std::for_each(
                    std::execution::par_unseq,
                    channel.begin(),
                    channel.end(),
                    [](auto& pixel)
                    {
                        pixel = static_cast<T>(25);
                    }
                );
            }
            benchmark::ClobberMemory();
        }
    );
}

// ============================================================================
// PARAMETRIZATION & REGISTRATION
// ============================================================================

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
    compressed::enums::codec::cascaded_gpu
};

/// Helper template to register a single codec configuration
template <typename T, size_t CodecIdx>
void register_codec_benchmarks_for_type(const std::filesystem::path& image,
                                        const std::string& filename,
                                        std::string_view tname)
{
    constexpr auto codec = s_all_codecs[CodecIdx];
    const std::string_view cname = compressed::enums::to_string(codec);

    benchmark::RegisterBenchmark(
            std::format("read_compressed<{}_{}>/{}", tname, cname, filename),
            &bench_image_read_compressed<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
            std::format("construct_mem<{}_{}>/{}", tname, cname, filename),
            &bench_construct_mem<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
            std::format("construct_image_mem<{}_{}>/{}", tname, cname, filename),
            &bench_construct_image_mem<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
            std::format("decompress_host<{}_{}>/{}", tname, cname, filename),
            &bench_decompress_host<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    if (compressed::enums::is_gpu_codec(codec))
    {
        benchmark::RegisterBenchmark(
                std::format("decompress_device<{}_{}>/{}", tname, cname, filename),
                &bench_decompress_device<T, codec>,
                image
            )
            ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);
        benchmark::RegisterBenchmark(
                std::format("construct_device<{}_{}>/{}", tname, cname, filename),
                &bench_construct_device<T, codec>,
                image
            )
            ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);
    }

    benchmark::RegisterBenchmark(
            std::format("iter_chunked<{}_{}>/{}", tname, cname, filename),
            &bench_image_iteration_compressed<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
            std::format("iter_zip_rgb<{}_{}>/{}", tname, cname, filename),
            &bench_image_iteration_compressed_zip<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);
    benchmark::RegisterBenchmark(
            std::format("iter_get_decompressed<{}_{}>/{}", tname, cname, filename),
            &bench_image_iteration_compressed_get_decompressed<T, codec>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);
}

/// Unrolls the global codec array via index_sequence mapping
template <typename T, size_t... Is>
void register_benchmarks_for_type_impl(const std::filesystem::path& image, std::index_sequence<Is...>)
{
    const std::string filename = image.filename().string();
    const std::string_view tname = type_name<T>();
    //
    // // 1. Core Framework Overheads (Independent of Codecs - registered once per type)
    benchmark::RegisterBenchmark(
            std::format("read_oiio<{}>/{}", tname, filename),
            &bench_image_read_oiio<T>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    benchmark::RegisterBenchmark(
            std::format("iter_no_compression<{}>/{}", tname, filename),
            &bench_image_iteration_normal<T>,
            image
        )
        ->Unit(benchmark::kMillisecond)->Iterations(s_iterations);

    // Codec Dependent Framework Benchmarks (Fold-expanded across all indices)
    (register_codec_benchmarks_for_type<T, Is>(image, filename, tname), ...);
}

/// Master registration function parameterized over types and codecs
template <typename T>
void register_benchmarks_for_type(const std::filesystem::path& image)
{
    register_benchmarks_for_type_impl<T>(image, std::make_index_sequence<s_all_codecs.size()>());
}

/// Variadic template manager to expand types group
template <typename... Types>
void register_all_permutations(const std::vector<std::filesystem::path>& images)
{
    for (const auto& image : images)
    {
        // Fold expression expanding the target types sequentially
        (register_benchmarks_for_type<Types>(image), ...);
    }
}

// ============================================================================
// MAIN ENTRY POINT
// ============================================================================

auto main(int argc, char** argv) -> int
{
    cuda_memory_tracker::initialize();
    compressed::detail::Instrumentor::Get().BeginSession("Benchmarks");

    const auto images = get_images();

    register_all_permutations<uint8_t, uint16_t, uint32_t, Imath::half, float>(images);

    // Flush every result line so tools/ab_bench.py can attribute cpu/gpu utilisation samples per benchmark.
    std::cout << std::unitbuf;
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();

    compressed::detail::Instrumentor::Get().EndSession();
    return 0;
}
