/*
Entry point for the various compressors of nvcomp
*/

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <execution>
#include <format>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <nvcomp.h>
#include <nvcomp/cascaded.h>
#include <nvcomp/deflate.h>
#include <nvcomp/gdeflate.h>
#include <nvcomp/gzip.h>
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/zstd.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "compressed/constants.h"
#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/compressors/detail/lanes.h"
#include "compressed/cuda/compressors/detail/parent_cache.h"
#include "compressed/cuda/compressors/detail/util.h"
#include "compressed/cuda/gpu.h"
#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/pipeline/filter.h"
#include "compressed/cuda/plugins/cross.h"
#include "compressed/cuda/plugins/gather.h"
#include "compressed/cuda/plugins/layers.h"
#include "compressed/cuda/plugins/reduce.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief Sees the chunks of a compress batch on the device, between their upload and the filters.
        ///
        /// Called on the lane's thread (its `cudaStreamPerThread` orders the work) with input indices and, per index,
        /// the chunk in device memory (its padded `width` x `height`, row by row), or nullptr for a constant host chunk
        /// that never reaches the device. Work it enqueues must only read the chunks: the filters run after it in the
        /// same buffer. Lanes call it concurrently.
        using batch_tap =
            std::function<void(std::span<const size_t> indices, std::span<const std::byte* const> device_chunks)>;


        namespace detail
        {
            /// \brief Check that every non-empty output of a decompression holds exactly its chunk's elements: the
            /// decoders size their segments from the outputs, so a mismatch would decode garbage or overflow them.
            ///
            /// \throws std::invalid_argument if the counts or any size disagree.
            template<typename T, typename Output>
            void validate_outputs(std::span<const compressed_chunk<T>* const> chunks, std::span<const Output> outputs)
            {
                if (chunks.size() != outputs.size())
                {
                    throw std::invalid_argument(
                        std::format("decompress: {} chunks but {} outputs", chunks.size(), outputs.size()));
                }
                for (size_t i = 0; i < chunks.size(); ++i)
                {
                    if (!outputs[i].empty() && outputs[i].size() != chunks[i]->size())
                    {
                        throw std::invalid_argument(
                            std::format(
                                "decompress: output {} holds {} elements, its chunk {}",
                                i,
                                outputs[i].size(),
                                chunks[i]->size()));
                    }
                }
            }


            /// \brief base cuda-based compressor base that provides utility functions for the various compressor
            /// implementations
            ///
            /// Note: we use blosc2 terminology for a lot of these calls i.e. what nvcomp may call 'chunks' we call
            /// blocks
            ///		  as each unit we are compressing is already a chunk. This gives us the same 3D data structure where
            ///		  we cascade from channel -> chunks -> blocks. Unlike with blosc2 the blocks here are transparent to
            /// us 		  but we hide them from the call site
            ///
            /// When re-implementing this for different compression procedures, one needs to implement:
            ///
            /// - codec							<-- The codec associated with this compressor
            /// - default_compression_opts		<-- Default compression options
            /// - default_decompression_opts	<-- Default decompression options
            /// - get_temp_bytes				<-- The number of scratch bytes required for compression/decompression
            /// - block_max_compressed_size		<-- The max block size of a compressed block, given the compression opts
            /// - max_block_size				<-- The overall max (uncompressed) size a block may have.
            /// - compression_impl				<-- The implementation of the compression procedure
            /// - decompression_impl			<-- The implementation of the decompression procedure
            template<typename T>
            struct compressor
            {
                virtual std::vector<gpu_filter> get_default_filters() const
                {
                    // med predictor -> fold the sign (zigzag / signmag) -> hilbert reorder -> sparse bit planes.
                    // signmag keeps the trailing zero bits of residuals zero (data converted from a narrower type);
                    // zigzag is better where there are none. planepack (bit planes that leave out the planes a group of
                    // 8 residuals does not use) beats bitshuffle with every nvcomp codec: zstd +3%, lz4 / snappy /
                    // deflate / gdeflate +30..60%, and with it the 2D stages pay for every codec (+4..7% over delta).
                    using enum cuda::enums::filter;
                    std::vector<gpu_filter> filters;
                    if constexpr (!std::is_integral_v<T>)
                    {
                        filters.push_back(gpu_filter{fmap});
                    }
                    filters.push_back(gpu_filter{med});
                    if constexpr (sizeof(T) == 1 || (!std::is_integral_v<T> && sizeof(T) == 2))
                    {
                        filters.push_back(gpu_filter{zigzag});
                    }
                    else
                    {
                        filters.push_back(gpu_filter{signmag});
                    }
                    filters.push_back(gpu_filter{hilbert});
                    filters.push_back(gpu_filter{planepack});
                    return filters;
                }

                /// \brief The per-chunk variants of the default float pipeline, chosen by sampling host chunks
                /// (`sample_variant`). Each replaces `fmap` at the head by an elementwise involution:
                /// - f2h: float32 holding half data (full frames: Opel -4.7% / Monza -1.5% bytes on zstd, -12% / -6% on
                /// lz4);
                /// - q255 / q65535: integer images read as float or half, levels k * float(1 / N) become k, then
                ///   zigzag instead of signmag on float32 (integer residuals have no trailing zero bits to keep).
                enum class pipeline_variant : uint8_t
                {
                    none,
                    f2h,
                    q255,
                    q65535,
                };
                constexpr static size_t s_variant_count = 4;
                using variant_pipelines = std::array<std::optional<std::vector<gpu_filter>>, s_variant_count>;

                /// \brief The pipelines this call may take, indexed by pipeline_variant: [none] is `filters`, the
                /// others exist only if `filters` is the default float pipeline, their gpu_settings switch is on and
                /// every plugin they need is loaded (explicit filters are kept as given; all heads must run for a mixed
                /// batch).
                variant_pipelines variant_filters(const std::vector<gpu_filter>& filters) const
                {
                    variant_pipelines out;
                    out[0] = filters;
                    if constexpr (!std::is_integral_v<T>)
                    {
                        using enum cuda::enums::filter;
                        const auto same_types = [](const std::vector<gpu_filter>& a, const std::vector<gpu_filter>& b)
                        {
                            return std::ranges::equal(
                                a,
                                b,
                                [](const gpu_filter& x, const gpu_filter& y) { return x.type == y.type; });
                        };
                        if (filters.empty() || filters.front().type != fmap ||
                            !same_types(filters, this->get_default_filters()) || !filter::fmap::instance().available())
                        {
                            return out;
                        }
                        const auto& settings = get_gpu_settings();
                        const auto with_head = [&](const cuda::enums::filter head)
                        {
                            auto pipeline = filters;
                            pipeline.front().type = head;
                            for (auto& f : pipeline)
                            {
                                if (head != f2h && f.type == signmag)
                                {
                                    f.type = zigzag;
                                }
                            }
                            return pipeline;
                        };
                        if (std::is_same_v<T, float> && settings.f2h && filter::f2h::instance().available())
                        {
                            out[static_cast<size_t>(pipeline_variant::f2h)] = with_head(f2h);
                        }
                        if (settings.quant && filter::zigzag::instance().available())
                        {
                            if (filter::q255::instance().available())
                            {
                                out[static_cast<size_t>(pipeline_variant::q255)] = with_head(q255);
                            }
                            if (filter::q65535::instance().available())
                            {
                                out[static_cast<size_t>(pipeline_variant::q65535)] = with_head(q65535);
                            }
                        }
                    }
                    return out;
                }

                /// \brief The variant a pipeline is (from its head), for decoding cross-channel children.
                static pipeline_variant variant_of(const std::vector<gpu_filter>& filters)
                {
                    if (filters.empty())
                    {
                        return pipeline_variant::none;
                    }
                    switch (filters.front().type)
                    {
                    case cuda::enums::filter::f2h:
                        return pipeline_variant::f2h;
                    case cuda::enums::filter::q255:
                        return pipeline_variant::q255;
                    case cuda::enums::filter::q65535:
                        return pipeline_variant::q65535;
                    default:
                        return pipeline_variant::none;
                    }
                }

                /// \brief Whether `filters` is the default pipeline, the only one whose med is chosen per chunk
                /// (explicit filters are kept as given, as for f2h). Its variants (`variant_filters`) choose too: test
                /// the call's filters, before a variant replaces them. See cuda::predictor_choice_at.
                bool chooses_predictor(const std::vector<gpu_filter>& filters) const
                {
                    return std::ranges::equal(
                        filters,
                        this->get_default_filters(),
                        [](const gpu_filter& x, const gpu_filter& y) { return x.type == y.type; });
                }

                /// \brief The cross-channel prediction key of a variant (it predicts in the domain its head maps to).
                static int cross_key(const pipeline_variant variant)
                {
                    switch (variant)
                    {
                    case pipeline_variant::f2h:
                        return cross::s_key_f2h;
                    case pipeline_variant::q255:
                        return cross::s_key_q255;
                    case pipeline_variant::q65535:
                        return cross::s_key_q65535;
                    default:
                        return int{!std::is_integral_v<T>};
                    }
                }

                /// \brief Whether `pred` holds for 4096 elements of a host chunk in 256 runs of 16 (one cache line
                /// each, so the scan touches 16 KB of the chunk). The runs start at golden-ratio fractions of the
                /// chunk, which never align with its scanlines (evenly spaced runs of a tile all started in column 0
                /// and missed float columns). False for an empty chunk.
                template<typename Pred>
                static bool all_sampled(const pitched_span<const T>& data, Pred&& pred)
                {
                    constexpr size_t runs = 256;
                    constexpr size_t run_length = 16;
                    const size_t count = data.rows * data.row_elems;
                    for (size_t r = 0; r < runs; ++r)
                    {
                        const size_t start = static_cast<size_t>(
                            std::fmod(static_cast<double>(r) * 0.6180339887498949, 1.0) *
                            static_cast<double>(count - std::min(count, run_length)));
                        for (size_t i = start; i < std::min(count, start + run_length); ++i)
                        {
                            if (!pred(data.data[i / data.row_elems * data.pitch + i % data.row_elems]))
                            {
                                return false;
                            }
                        }
                    }
                    return count > 0;
                }

                /// \brief Whether a host chunk holds half data: every sampled element converts to half and back
                /// bit-exactly. A wrong guess only costs ratio (f2h is lossless on any data); accepting chunks where
                /// only most samples are half lost ratio (mosaics: 90% -1..5%, 50% -3..8%), so it takes all of them.
                static bool is_halfable(const pitched_span<const T>& data)
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
                        return all_sampled(
                            data,
                            [](const float value)
                            {
                                const float back = static_cast<float>(Imath::half(value));
                                return std::memcmp(&back, &value, sizeof(float)) == 0;
                            });
                    }
                    else
                    {
                        return false;
                    }
                }

                /// \brief Whether a host chunk holds an integer image read as float (the levels of the q<N> filters,
                /// plugins/common/quant.cuh): every sampled element is exactly float(k) * float(1 / N) (half: rounded
                /// to half; k <= 255 for half and N = 65535), and some is neither 0 nor 1 (black-and-white masks keep
                /// the default pipeline, which is as good there). A wrong guess only costs ratio (q<N> is lossless on
                /// any data).
                template<uint32_t N>
                static bool is_quantized(const pitched_span<const T>& data)
                {
                    if constexpr (!std::is_integral_v<T>)
                    {
                        constexpr uint32_t k_max = (sizeof(T) == 2 && N > 255) ? 255 : N;
                        bool inner = false;
                        const bool all = all_sampled(
                            data,
                            [&](const T value)
                            {
                                const auto f = static_cast<float>(value);
                                if (!(f >= 0.0f && f <= 1.0f))
                                {
                                    return false;
                                }
                                const auto k = static_cast<uint32_t>(std::lrint(static_cast<double>(f) * N));
                                const T level = static_cast<T>(static_cast<float>(k) * (1.0f / static_cast<float>(N)));
                                inner = inner || (k != 0 && k != N);
                                return k <= k_max && std::memcmp(&level, &value, sizeof(T)) == 0;
                            });
                        return all && inner;
                    }
                    else
                    {
                        return false;
                    }
                }

                /// \brief The variant a host chunk takes: f2h, q255, q65535 in that order, the first whose pipeline
                /// exists in `pipelines` and whose sample test passes; none otherwise.
                static pipeline_variant sample_variant(
                    const pitched_span<const T>& data,
                    const variant_pipelines& pipelines)
                {
                    const auto has = [&](const pipeline_variant v)
                    { return pipelines[static_cast<size_t>(v)].has_value(); };
                    if (has(pipeline_variant::f2h) && is_halfable(data))
                    {
                        return pipeline_variant::f2h;
                    }
                    if (has(pipeline_variant::q255) && is_quantized<255>(data))
                    {
                        return pipeline_variant::q255;
                    }
                    if (has(pipeline_variant::q65535) && is_quantized<65535>(data))
                    {
                        return pipeline_variant::q65535;
                    }
                    return pipeline_variant::none;
                }

                virtual ~compressor() = default;

                /// \brief The chunk of an empty input: no blocks, nothing to run on the gpu.
                static compressed_chunk<T> empty_chunk(
                    const nvcomp_context& context,
                    const std::vector<gpu_filter>& filters)
                {
                    return compressed_chunk<T>(
                        cuda_device_buffer_async<std::byte>{},
                        {},
                        {},
                        context,
                        filters,
                        std::nullopt,
                        0);
                }


                /// \brief Compress one host buffer: a batch of one (see compress_batch), so the same chunk.
                ///
                /// \param data     The input data buffer to compress (host memory).
                /// \param context  The compression context.
                /// \param _filters The filters to apply, the per-type defaults if not given.
                ///
                /// \throws std::runtime_error If any CUDA allocation, copy, kernel or nvcomp call fails.
                compressed_chunk<T> compress(
                    std::span<const T> data,
                    nvcomp_context context,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt) const
                {
                    const std::array<std::span<const T>, 1> inputs{data};
                    return std::move(this->compress_batch(
                                             std::span<const std::span<const T>>(inputs),
                                             std::move(context),
                                             0,
                                             std::move(_filters))
                                         .front());
                }


                /// \brief Compress several inputs (e.g. every channel of an image band) with batched nvcomp calls.
                ///
                /// Produces exactly the chunks `compress` would produce for each input - nvcomp compresses every
                /// block independently, so the bytes are identical - but launches one nvcomp call per sub-batch
                /// over all of its blocks, with one scratch buffer and one synchronization, instead of one call,
                /// one ~420 MB (zstd) scratch buffer and several synchronizations per input. A single input only
                /// has a few dozen blocks, far too few to fill a GPU.
                ///
                /// \param inputs          The buffers to compress (host memory).
                /// \param context         The compression context, shared by all inputs.
                /// \param max_batch_bytes Upper bound for the inputs combined into one nvcomp call, 0 for the
                ///                        codec's own `batch_bytes(block_size)`. Bounds the device memory of a call
                ///                        (about 2x this plus the worst-case output plus the codec scratch).
                /// \param _filters        The filters to apply, the per-type defaults if not given.
                /// \param groups          Colour groups among the inputs for cross-channel prediction (none: every
                ///                        chunk is independent). Members of a group always share one nvcomp call.
                ///
                /// \return One chunk per input, in input order.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const std::span<const T>> inputs,
                    nvcomp_context context,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt,
                    std::span<const chunk_group> groups = {},
                    const batch_tap& tap = {}) const
                {
                    std::vector<pitched_span<const T>> pitched;
                    pitched.reserve(inputs.size());
                    for (const auto& input : inputs)
                    {
                        pitched.push_back(pitched_span<const T>::contiguous(input.data(), input.size()));
                    }
                    return this->compress_batch(
                        std::span<const pitched_span<const T>>(pitched),
                        context,
                        max_batch_bytes,
                        std::move(_filters),
                        groups,
                        tap);
                }

                /// \brief Compress host chunks that are rectangles of larger buffers (e.g. the tiles of a tiled
                /// channel, cut from its scanlines in the upload copy), see the span overload and pitched_span.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const pitched_span<const T>> inputs,
                    nvcomp_context context,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt,
                    std::span<const chunk_group> groups = {},
                    const batch_tap& tap = {}) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<gpu_filter> filters = _filters.value_or(this->get_default_filters());
                    context.block_size = this->fit_block_size(context.block_size);
                    if (max_batch_bytes == 0)
                    {
                        max_batch_bytes =
                            get_gpu_settings().compress_batch_bytes.value_or(this->batch_bytes(context.block_size));
                    }
                    std::vector<compressed_chunk<T>> out(inputs.size());

                    // Empty inputs need no gpu work; constant ones are found inside the batches (see compress_group),
                    // where the scan overlaps the other lane's gpu work.
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (inputs[i].empty())
                        {
                            out[i] = empty_chunk(context, filters);
                            continue;
                        }
                        pending.push_back(i);
                    }

                    this->compress_groups(
                        inputs,
                        pending,
                        context,
                        filters,
                        max_batch_bytes,
                        out,
                        cudaMemcpyHostToDevice,
                        groups,
                        tap);
                    share_duplicates(out);
                    return out;
                }

                /// \brief Compress inputs that already live in device memory (e.g. render output) in batched calls.
                ///
                /// Same chunks as the host overload, except that the constant-chunk shortcut is not taken (the data
                /// is not host-readable); such chunks are compressed normally, stay tiny and decode identically.
                ///
                /// \param inputs  Device buffers to compress; they are only read.
                /// \param context The compression context, shared by all inputs.
                /// \param stream  If given, the inputs are read only after all work already enqueued on this stream
                ///                (e.g. the kernel producing them). Compression still returns once done: laying out
                ///                the output needs the compressed sizes on the host.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const device_span<const T>> inputs,
                    nvcomp_context context,
                    std::optional<cudaStream_t> stream = std::nullopt,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt,
                    std::span<const chunk_group> groups = {}) const
                {
                    std::vector<device_pitched_span<const T>> pitched;
                    pitched.reserve(inputs.size());
                    for (const auto& input : inputs)
                    {
                        pitched.push_back({pitched_span<const T>::contiguous(input.data(), input.size())});
                    }
                    return this->compress_batch(
                        std::span<const device_pitched_span<const T>>(pitched),
                        context,
                        stream,
                        max_batch_bytes,
                        std::move(_filters),
                        groups);
                }

                /// \brief Compress device chunks that are rectangles of larger device buffers, see the device_span
                /// overload and pitched_span.
                std::vector<compressed_chunk<T>> compress_batch(
                    std::span<const device_pitched_span<const T>> inputs,
                    nvcomp_context context,
                    std::optional<cudaStream_t> stream = std::nullopt,
                    size_t max_batch_bytes = 0,
                    std::optional<std::vector<gpu_filter>> _filters = std::nullopt,
                    std::span<const chunk_group> groups = {},
                    const batch_tap& tap = {}) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<gpu_filter> filters = _filters.value_or(this->get_default_filters());
                    context.block_size = this->fit_block_size(context.block_size);
                    if (max_batch_bytes == 0)
                    {
                        max_batch_bytes =
                            get_gpu_settings().compress_batch_bytes.value_or(this->batch_bytes(context.block_size));
                    }
                    device_guard guard(context.gpu_device);
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    // Views of device memory: only ever passed on as pointers, never dereferenced on the host.
                    std::vector<pitched_span<const T>> views(inputs.begin(), inputs.end());
                    std::vector<compressed_chunk<T>> out(inputs.size());
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (inputs[i].empty())
                        {
                            out[i] = empty_chunk(context, filters);
                        }
                        else
                        {
                            pending.push_back(i);
                        }
                    }
                    this->compress_groups(
                        views,
                        pending,
                        context,
                        filters,
                        max_batch_bytes,
                        out,
                        cudaMemcpyDeviceToDevice,
                        groups,
                        tap);
                    share_duplicates(out);
                    return out;
                }

                /// \brief Compress modified chunks back (channel iterator, `channel::set_chunk`) without losing the
                /// cross-channel gain: input i is predicted from one of `candidates[i]` (the current, unpredicted
                /// chunks of its colour group's other channels at the same index, may be null) where the construction's
                /// estimate (same 1% margin) says it pays, else compressed exactly like the host `compress_batch`.
                /// A predicted result's `parent` is the chosen candidate, so it stays decodable whatever later
                /// happens to that candidate's channel.
                std::vector<compressed_chunk<T>> compress_batch_against(
                    std::span<const std::span<const T>> inputs,
                    std::span<const std::array<std::shared_ptr<const compressed_chunk<T>>, 2>> candidates,
                    nvcomp_context context) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    auto& predictor = cross::instance();
                    // The usable candidates of each input, a missing second one repeating the first (its estimate is
                    // then never better); inputs without one are compressed as usual.
                    std::vector<size_t> tried;
                    std::vector<std::array<const compressed_chunk<T>*, 2>> use;
                    for (size_t i = 0; i < inputs.size() && predictor.available(); ++i)
                    {
                        std::vector<const compressed_chunk<T>*> usable;
                        for (const auto& c : candidates[i])
                        {
                            if (c && !c->parent && !c->reference && c->size() == inputs[i].size() && !inputs[i].empty())
                            {
                                usable.push_back(c.get());
                            }
                        }
                        // Constant inputs keep the constant shortcut of the host path.
                        if (!usable.empty() && !is_constant(inputs[i]))
                        {
                            tried.push_back(i);
                            use.push_back({usable.front(), usable.back()});
                        }
                    }
                    if (tried.empty())
                    {
                        return this->compress_batch(inputs, context);
                    }

                    // One device buffer: the tried inputs, then each candidate decoded once.
                    device_guard guard(context.gpu_device);
                    std::vector<size_t> offsets;
                    size_t total = 0;
                    for (const size_t i : tried)
                    {
                        offsets.push_back(total);
                        total += inputs[i].size_bytes();
                    }
                    std::unordered_map<const compressed_chunk<T>*, size_t> candidate_offset;
                    std::vector<const compressed_chunk<T>*> decode;
                    std::vector<size_t> table; // the cross plugin's groups: {input, candidate, candidate, bytes}
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        table.push_back(offsets[a]);
                        for (const auto* candidate : use[a])
                        {
                            auto [it, inserted] = candidate_offset.emplace(candidate, total);
                            if (inserted)
                            {
                                decode.push_back(candidate);
                                total += candidate->size() * sizeof(T);
                            }
                            table.push_back(it->second);
                        }
                        table.push_back(inputs[tried[a]].size_bytes());
                    }
                    auto buffer = make_device_buffer_async<std::byte>(total);
                    cuda_api::instance().stream_synchronize(
                        cudaStreamPerThread); // allocated before another thread writes it
                    // Candidates kept from an earlier decode or write-back (parent_cache) are copied; the others decode
                    // on another thread (its own stream) while this one copies the inputs up, and are kept afterwards.
                    auto& cache = parent_cache::instance();
                    const size_t batch = cache.begin_batch();
                    const size_t budget = get_gpu_settings().parent_cache_bytes;
                    std::vector<const compressed_chunk<T>*> missed;
                    std::vector<device_span<T>> decoded;
                    for (const auto* chunk : decode)
                    {
                        const device_span<T> target(
                            reinterpret_cast<T*>(buffer.get() + candidate_offset.at(chunk)),
                            chunk->size());
                        const auto found = chunk->cross_group
                                               ? cache.find(chunk->compressed_data, context.gpu_device, batch)
                                               : nullptr;
                        if (found)
                        {
                            cuda_api::instance().memcpy_async(
                                target.data(),
                                found->get(),
                                target.size_bytes(),
                                cudaMemcpyDeviceToDevice);
                            continue;
                        }
                        missed.push_back(chunk);
                        decoded.push_back(target);
                    }
                    auto decoding = std::async(
                        std::launch::async,
                        [&]()
                        {
                            this->decompress_batch(
                                std::span<const compressed_chunk<T>* const>(missed),
                                std::span<const device_span<T>>(decoded));
                        });
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        cuda_api::instance().memcpy_async(
                            buffer.get() + offsets[a],
                            inputs[tried[a]].data(),
                            inputs[tried[a]].size_bytes(),
                            cudaMemcpyHostToDevice);
                    }
                    decoding.get();

                    // Per input, like `select` for a group: the cheaper difference if it beats raw by 1%.
                    constexpr bool is_float = !std::is_integral_v<T>;
                    const auto sums = predictor.estimate(buffer.get(), table, context.row_stride, sizeof(T), is_float);
                    std::vector<int8_t> parents(tried.size() * 3, -1);
                    bool any = false;
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        const unsigned long long* sum = sums.data() + a * 6;
                        const int8_t p = sum[4] < sum[3] ? 2 : 1;
                        if (static_cast<double>(sum[p + 2]) < 0.99 * static_cast<double>(sum[0]))
                        {
                            parents[a * 3] = p;
                            any = true;
                        }
                    }
                    if (any)
                    {
                        auto device_parents =
                            cuda_device_buffer_async<int8_t>::from_host(std::span<const int8_t>(parents));
                        predictor.forward(
                            buffer.get(),
                            table,
                            device_parents.get(),
                            context.row_stride,
                            sizeof(T),
                            is_float);
                    }

                    // Every tried input is on the device by now, predicted or not: one call compresses them all.
                    std::vector<compressed_chunk<T>> out(inputs.size());
                    std::vector<device_span<const T>> views;
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        views.emplace_back(
                            reinterpret_cast<const T*>(buffer.get() + offsets[a]),
                            inputs[tried[a]].size());
                    }
                    auto chunks = this->compress_batch(std::span<const device_span<const T>>(views), context);

                    // Keep what the next write-backs and reads of the group will want: the decoded candidates and the
                    // unpredicted inputs (exactly their new chunks' values), published once the copies are done.
                    std::vector<std::pair<parent_cache::key, parent_cache::buffer>> to_keep;
                    const auto keep =
                        [&](const parent_cache::key& compressed, const std::byte* data, const size_t bytes)
                    {
                        if (budget != 0 && cache.has_room(compressed, bytes, batch, budget))
                        {
                            auto copy = make_device_buffer_async<std::byte>(bytes);
                            cuda_api::instance().memcpy_async(copy.get(), data, bytes, cudaMemcpyDeviceToDevice);
                            to_keep.emplace_back(
                                compressed,
                                std::make_shared<const cuda_device_buffer_async<std::byte>>(std::move(copy)));
                        }
                    };
                    for (size_t k = 0; k < missed.size(); ++k)
                    {
                        if (missed[k]->cross_group)
                        {
                            keep(
                                missed[k]->compressed_data,
                                reinterpret_cast<const std::byte*>(decoded[k].data()),
                                decoded[k].size_bytes());
                        }
                    }
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        if (parents[a * 3] < 0 && !chunks[a].constant_value)
                        {
                            keep(chunks[a].compressed_data, buffer.get() + offsets[a], inputs[tried[a]].size_bytes());
                        }
                    }
                    if (!to_keep.empty())
                    {
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        for (auto& [compressed, copy] : to_keep)
                        {
                            cache.insert(compressed, context.gpu_device, std::move(copy), batch, budget);
                        }
                    }

                    std::vector<char> is_tried(inputs.size(), 0);
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        if (parents[a * 3] > 0)
                        {
                            chunks[a].parent = use[a][static_cast<size_t>(parents[a * 3] - 1)]->share();
                        }
                        out[tried[a]] = std::move(chunks[a]);
                        is_tried[tried[a]] = 1;
                    }
                    std::vector<size_t> rest;
                    std::vector<std::span<const T>> rest_inputs;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (!is_tried[i])
                        {
                            rest.push_back(i);
                            rest_inputs.push_back(inputs[i]);
                        }
                    }
                    if (!rest.empty())
                    {
                        auto rest_chunks =
                            this->compress_batch(std::span<const std::span<const T>>(rest_inputs), context);
                        for (size_t k = 0; k < rest.size(); ++k)
                        {
                            out[rest[k]] = std::move(rest_chunks[k]);
                        }
                    }
                    return out;
                }


                /// \brief Decompress one chunk into a host buffer of exactly its size: a batch of one (see
                /// decompress_batch).
                ///
                /// \throws std::invalid_argument if `output` does not hold the chunk's size.
                /// \throws std::runtime_error on CUDA or nvcomp failure.
                void decompress(const compressed_chunk<T>& chunk, std::span<T> output) const
                {
                    const compressed_chunk<T>* one = &chunk;
                    this->decompress_batch(
                        std::span<const compressed_chunk<T>* const>(&one, 1),
                        std::span<const std::span<T>>(&output, 1));
                }

                /// \brief Decompress several chunks (e.g. every chunk of every channel of an image) in batched calls.
                ///
                /// Produces exactly what `decompress` would for each chunk, but runs one nvcomp call per sub-batch
                /// over all of its blocks - reading the compressed blocks straight from each chunk's device buffer -
                /// with one scratch buffer and one synchronization instead of one call and several syncs per chunk.
                /// Every chunk must have been compressed with this compressor's codec.
                ///
                /// \param chunks  The chunks to decompress.
                /// \param outputs One preallocated host span per chunk, each exactly the chunk's size.
                /// \param outputs_zeroed Every output already holds zero bytes (a freshly value-initialized vector):
                ///                       constant chunks whose value is all zero bits are then not written again.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const std::span<T>> outputs,
                    const bool outputs_zeroed = false) const
                {
                    std::vector<pitched_span<T>> pitched;
                    pitched.reserve(outputs.size());
                    for (const auto& output : outputs)
                    {
                        pitched.push_back(pitched_span<T>::contiguous(output.data(), output.size()));
                    }
                    this->decompress_batch(chunks, std::span<const pitched_span<T>>(pitched), outputs_zeroed);
                }

                /// \brief Decompress chunks into rectangles of larger host buffers (e.g. the tiles of a tiled channel,
                /// put back into its scanlines in the download copy), see the span overload and pitched_span.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const pitched_span<T>> outputs,
                    const bool outputs_zeroed = false) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    detail::validate_outputs(chunks, outputs);
                    std::vector<size_t> pending;
                    std::vector<size_t> constant;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i]->constant_value)
                        {
                            if (!(outputs_zeroed && zero_bits(*chunks[i]->constant_value)))
                            {
                                constant.push_back(i);
                            }
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }

                    // Constant chunks are filled on the host while the gpu decompresses the others.
                    auto fills = std::async(
                        std::launch::async,
                        [&]()
                        {
                            std::for_each(
                                std::execution::par,
                                constant.begin(),
                                constant.end(),
                                [&](const size_t i)
                                {
                                    const auto& output = outputs[i];
                                    for (size_t row = 0; row < output.rows; ++row)
                                    {
                                        T* line = output.data + row * output.pitch;
                                        std::fill(line, line + output.row_elems, chunks[i]->constant_value.value());
                                    }
                                });
                        });
                    try
                    {
                        this->decompress_groups(chunks, outputs, pending, cudaMemcpyDeviceToHost, true);
                    }
                    catch (...)
                    {
                        fills.wait(); // the fills reference `outputs`; never leave them running
                        throw;
                    }
                    fills.get();
                }

                /// \brief Decompress chunks straight into device memory, with no round trip through the host.
                ///
                /// \param chunks  The chunks to decompress, all compressed with this compressor's codec.
                /// \param outputs One device buffer per chunk, each exactly the chunk's size.
                /// \param stream  If given, the call is asynchronous: the work is ordered after everything already
                ///                enqueued on `stream`, and anything enqueued on `stream` afterwards sees the
                ///                finished outputs. Without it the call returns once the outputs are ready. Per-block
                ///                nvcomp statuses are only validated in the synchronous form.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const device_span<T>> outputs,
                    std::optional<cudaStream_t> stream = std::nullopt) const
                {
                    std::vector<device_pitched_span<T>> pitched;
                    pitched.reserve(outputs.size());
                    for (const auto& output : outputs)
                    {
                        pitched.push_back({pitched_span<T>::contiguous(output.data(), output.size())});
                    }
                    this->decompress_batch(chunks, std::span<const device_pitched_span<T>>(pitched), stream);
                }

                /// \brief Decompress chunks into rectangles of larger device buffers, see the device_span overload and
                /// pitched_span.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const device_pitched_span<T>> outputs,
                    std::optional<cudaStream_t> stream = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    detail::validate_outputs(chunks, outputs);
                    if (chunks.empty())
                    {
                        return;
                    }
                    device_guard guard(chunks.front()->context.gpu_device);
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    std::vector<pitched_span<T>> views(
                        outputs.begin(),
                        outputs.end()); // device memory, never dereferenced on the host
                    std::vector<size_t> pending;
                    std::vector<reduce_segment> fills;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i]->constant_value)
                        {
                            fills.push_back(fill_segment(outputs[i], chunks[i]->constant_value.value()));
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }
                    // Constant chunks: one reduce launch fills every rectangle (its source-less segments); per chunk a
                    // fill is up to ~20 copy calls (a tile's rows doubled), which made tiles twice as slow as bands.
                    if (reduce::instance().available())
                    {
                        reduce::instance().reduce4(fills, reduce_kind::nearest, sizeof(T));
                    }
                    else
                    {
                        for (size_t i = 0; i < chunks.size(); ++i)
                        {
                            if (chunks[i]->constant_value)
                            {
                                fill_device(outputs[i], chunks[i]->constant_value.value());
                            }
                        }
                    }
                    this->decompress_groups(chunks, views, pending, cudaMemcpyDeviceToDevice, !stream.has_value());
                    if (stream)
                    {
                        cuda_api::instance().stream_wait_stream(*stream, cudaStreamPerThread);
                    }
                    else
                    {
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                    }
                }

                /// \brief The codec associated with the compressor.
                [[nodiscard]] virtual NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept = 0;

                [[nodiscard]] virtual compression_options default_compression_opts() const noexcept = 0;

                [[nodiscard]] virtual decompression_options default_decompression_opts() const noexcept = 0;

                /// \brief The max block size allowed for a given compressor. Implementation defined.
                [[nodiscard]] virtual size_t max_block_size() const noexcept = 0;

                /// \brief Input bytes per batched nvcomp call (see compress_batch).
                ///
                /// Most codecs' scratch grows with the number of blocks in a call (deflate/gdeflate ~0.19 MB per
                /// 32 KB block, lz4 32 KB per block), so batches are kept small; codecs with a large fixed scratch
                /// (zstd) override this with a bigger batch. `block_size` is the call's (fitted) block size.
                [[nodiscard]] virtual size_t batch_bytes(size_t /*block_size*/) const noexcept
                {
                    return size_t{16} << 20;
                }

                /// \brief Whether the lanes of a batched compress call take turns with one nvcomp scratch buffer
                /// instead of holding one each (see shared_scratch).
                ///
                /// Pays where the codec's compression kernels fill the gpu on their own, so the lanes' kernels did
                /// not overlap anyway: zstd (its ~420 MB scratch once instead of twice, same time). deflate's kernels
                /// do overlap (sharing its scratch cost +4..15% time on full frames), and decompression kernels too.
                [[nodiscard]] virtual bool shares_compression_scratch() const noexcept
                {
                    return false;
                }

                /// \brief Fits the given `block_size` to be <= what the compressor allows.
                ///
                /// Additionally, ensures the block size aligns to T such that we can go back and forth from
                /// std::byte <-> T cleanly.
                [[nodiscard]] size_t fit_block_size(size_t block_size) const noexcept
                {
                    auto fitted = std::min(block_size, this->max_block_size());
                    fitted -= fitted % sizeof(T);
                    return fitted;
                };

            private:
                /// ##################################################################################
                /// Pure virtual function, dependent on compressor.
                /// ##################################################################################

                /// \brief Retrieve the number of temporary device bytes needed for the compression/decompression
                /// procedure
                ///
                /// \param block_size The block size of one of the sub-streams
                /// \param num_blocks The total number of blocks
                /// \param options	  The compression/decompression options for which to get the number of temporary
                ///					  bytes
                virtual size_t get_temp_bytes(
                    size_t block_size,
                    size_t num_blocks,
                    std::variant<compression_options, decompression_options> options) const = 0;

                /// \brief Retrieve the maximum size required for compressing a single block for the given options
                ///
                /// \param block_size The size of a single block
                /// \param options	  The compression options which are used for compression.
                virtual size_t block_max_compressed_size(size_t block_size, compression_options& options) const = 0;


                /// \brief Call the underlying compression implementation of the set of blocks.
                ///
                /// All memory allocation needs to happen before this point, as this assumes all of these buffers have
                /// been allocated and filled
                ///
                /// \param block_size				The overall block size, all blocks except for the last should have
                ///									this size.
                /// \param num_blocks				The overall number of blocks
                /// \param uncompressed_block_ptrs	The pointers to the start of each uncompressed block
                /// \param uncompressed_block_sizes	The size of each uncompressed block
                /// \param scratch_space			The scratch bytes used by the compressor during compression.
                /// \param compressed_block_ptrs	To be filled out by the implementation, the pointers to the start
                ///									of each (preallocated) compressed block
                /// \param compressed_block_sizes	To be filled out by the implementation, the sizes of the compressed
                ///									blocks.
                /// \param block_statuses			The statuses per compressed block, these live on the GPU and must be
                ///									copied back for introspection.
                /// \param options					The compression options to use, must be valid for the current
                ///									compressor.
                virtual void compression_impl(
                    size_t block_size,
                    size_t num_blocks,
                    const cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
                    const cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
                    cuda_device_buffer_async<std::byte>& scratch_space,
                    cuda_device_buffer_async<void*>& compressed_block_ptrs,
                    cuda_device_buffer_async<size_t>& compressed_block_sizes,
                    cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
                    const compression_options& options) const = 0;

                /// \brief Low-level device decompression implementation.
                ///
                /// This function should be implemented by the derived class for a specific
                /// compression algorithm (e.g., lz, zstd). It operates entirely on device
                /// memory and writes decompressed data into `uncompressed_block_ptrs`.
                ///
                /// \param num_blocks               The overall number of blocks
                /// \param compressed_block_ptrs    Device buffer containing pointers to compressed blocks.
                /// \param compressed_block_sizes   Device buffer containing sizes of compressed blocks.
                /// \param scratch_space            Temporary device buffer allocated for decompression.
                /// \param uncompressed_block_ptrs	The pointers to the start of each uncompressed block, filled out by
                ///									this function
                /// \param uncompressed_block_sizes	The size of each uncompressed block, filled out by this function.
                /// \param block_statuses			The statuses per compressed block, these live on the GPU and must be
                ///									copied back for introspection.
                /// \param options                  Algorithm-specific decompression options.
                virtual void decompression_impl(
                    size_t num_blocks,
                    const cuda_device_buffer_async<const void*>& compressed_block_ptrs,
                    const cuda_device_buffer_async<size_t>& compressed_block_sizes,
                    cuda_device_buffer_async<std::byte>& scratch_space,
                    cuda_device_buffer_async<void*>& uncompressed_block_ptrs,
                    cuda_device_buffer_async<size_t>& uncompressed_block_sizes,
                    cuda_device_buffer_async<nvcompStatus_t>& block_statuses,
                    const decompression_options& options) const = 0;

            private:
                /// ##################################################################################
                /// Generic functions across all compressors
                /// ##################################################################################


                /// \brief Validate all the errors per-block collected during compression/decompression and throw these
                ///		   as aggregated exception
                ///
                /// The statuses must already have been copied to the host after the stream was synchronized, as
                /// otherwise they are not yet guaranteed to be valid.
                ///
                /// \param statuses The per-block statuses, on the host.
                void validate_per_block_statuses(std::span<const nvcompStatus_t> statuses) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();

                    std::vector<std::string> error_messages;
                    for (size_t i = 0; i < statuses.size(); ++i)
                    {
                        if (statuses[i] != nvcompStatus_t::nvcompSuccess)
                        {
                            error_messages.emplace_back(
                                std::format(
                                    "block {} failed with nvcomp status: '{}'",
                                    i,
                                    cuda::util::status_t_to_string(statuses[i])));
                        }
                    }

                    if (!error_messages.empty())
                    {
                        std::string joined_errors;
                        joined_errors.reserve(error_messages.size() * 64);

                        for (size_t j = 0; j < error_messages.size(); ++j)
                        {
                            joined_errors += error_messages[j];
                            if (j + 1 < error_messages.size())
                            {
                                joined_errors += '\n';
                            }
                        }

                        throw std::runtime_error(
                            std::format(
                                "compression/decompression failed for {} out of {} blocks:\n{}",
                                error_messages.size(),
                                statuses.size(),
                                joined_errors));
                    }
                }


                /// \brief An nvcomp scratch buffer kept for the batches of one call, which lanes may share.
                ///
                /// Users take turns (ordered on the device by an event, enqueued under a host mutex), so lanes sharing
                /// one serialize their codec kernels but not their uploads, filters and downloads; see
                /// shares_compression_scratch. A lane with its own reuses it from batch to batch.
                class shared_scratch
                {
                public:
                    shared_scratch() = default;
                    shared_scratch(const shared_scratch&) = delete;
                    shared_scratch& operator=(const shared_scratch&) = delete;

                    ~shared_scratch()
                    {
                        if (m_done)
                        {
                            cuda_api::instance().event_destroy(m_done);
                        }
                    }

                    /// \brief Run `enqueue(buffer)` (which enqueues the kernels using it on the calling thread's
                    /// stream) with a buffer of at least `bytes`, after every earlier user's kernels.
                    template<typename Fn>
                    void use(const size_t bytes, Fn&& enqueue)
                    {
                        auto& api = cuda_api::instance();
                        std::lock_guard<std::mutex> lock(m_mutex);
                        if (m_done)
                        {
                            api.stream_wait_event(cudaStreamPerThread, m_done);
                        }
                        else
                        {
                            m_done = api.event_create();
                        }
                        if (m_buffer.size < bytes)
                        {
                            // Freed in this stream's order, which now follows the earlier users.
                            m_buffer = {};
                            m_buffer = make_device_buffer_async<std::byte>(bytes);
                        }
                        enqueue(m_buffer);
                        api.event_record(m_done, cudaStreamPerThread);
                    }

                private:
                    std::mutex m_mutex;
                    cuda_device_buffer_async<std::byte> m_buffer;
                    cudaEvent_t m_done = nullptr;
                };

                /// \brief Let chunks with identical compressed bytes share one device buffer.
                ///
                /// Compression is deterministic, so equal filters, block sizes and bytes mean equal data: repeated
                /// layers (e.g. V-Ray's cryptomatte copies) cost their bytes once. Candidates must match every block
                /// size, which almost nothing but a duplicate does; those are confirmed with a byte compare of host
                /// copies. Each alias stays a full chunk, so decoding is unchanged. Chunks predicted from another one
                /// and the chunks they are predicted from are left alone: cross-channel decode identifies a chunk by
                /// its bytes. Count shared bytes once (image::compressed_bytes does).
                static void share_duplicates(std::vector<compressed_chunk<T>>& chunks)
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::unordered_set<const void*> parents;
                    for (const auto& chunk : chunks)
                    {
                        for (const auto* link : {&chunk.parent, &chunk.reference})
                        {
                            if (*link)
                            {
                                parents.insert((*link)->compressed_data.get());
                            }
                        }
                    }
                    std::map<std::vector<size_t>, std::vector<size_t>> by_sizes;
                    std::map<size_t, std::vector<std::byte>> host_bytes;
                    auto bytes_of = [&](const size_t i) -> const std::vector<std::byte>&
                    {
                        auto [it, inserted] = host_bytes.try_emplace(i);
                        if (inserted)
                        {
                            it->second.resize(chunks[i].csize());
                            cuda_api::instance().memcpy(
                                it->second.data(),
                                chunks[i].compressed_data->get(),
                                it->second.size(),
                                cudaMemcpyDeviceToHost);
                        }
                        return it->second;
                    };
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i].csize() == 0 || chunks[i].parent || chunks[i].reference ||
                            parents.contains(chunks[i].compressed_data.get()))
                        {
                            continue;
                        }
                        auto& originals = by_sizes[chunks[i].compressed_block_sizes];
                        const auto original = std::find_if(
                            originals.begin(),
                            originals.end(),
                            [&](const size_t j)
                            {
                                return std::equal(
                                           chunks[i].filters.begin(),
                                           chunks[i].filters.end(),
                                           chunks[j].filters.begin(),
                                           chunks[j].filters.end(),
                                           [](const gpu_filter& x, const gpu_filter& y) { return x.type == y.type; }) &&
                                       bytes_of(i) == bytes_of(j);
                            });
                        if (original == originals.end())
                        {
                            originals.push_back(i);
                        }
                        else
                        {
                            chunks[i].compressed_data = chunks[*original].compressed_data;
                        }
                    }
                }

                /// \brief Split `pending` into sub-batches of at most `max_batch_bytes` and compress each in one call.
                void compress_groups(
                    std::span<const pitched_span<const T>> inputs,
                    const std::vector<size_t>& pending,
                    const nvcomp_context& context,
                    std::vector<gpu_filter>& filters,
                    const size_t max_batch_bytes,
                    std::vector<compressed_chunk<T>>& out,
                    const cudaMemcpyKind upload_kind,
                    std::span<const chunk_group> groups,
                    const batch_tap& tap) const
                {
                    // The members of a group go next to each other (at the first member's place) so that one batch
                    // holds them all, and so do the groups of a family (a beauty group and the layer groups that
                    // reference it); without the plugin there is nothing to group.
                    constexpr size_t none = static_cast<size_t>(-1);
                    std::vector<size_t> group_of;
                    std::vector<size_t> order = pending;
                    std::vector<char> glue;
                    if (!groups.empty() && cross::instance().available())
                    {
                        group_of.assign(inputs.size(), none);
                        for (size_t g = 0; g < groups.size(); ++g)
                        {
                            for (const size_t member : groups[g].chunks)
                            {
                                group_of.at(member) = g;
                            }
                        }
                        std::vector<char> is_pending(inputs.size(), 0);
                        for (const size_t i : pending)
                        {
                            is_pending[i] = 1;
                        }
                        std::vector<std::vector<size_t>> family(groups.size());
                        for (size_t g = 0; g < groups.size(); ++g)
                        {
                            family.at(groups[g].reference.value_or(g)).push_back(g);
                        }
                        std::vector<char> placed(inputs.size(), 0);
                        order.clear();
                        for (const size_t i : pending)
                        {
                            if (placed[i])
                            {
                                continue;
                            }
                            if (group_of[i] == none)
                            {
                                order.push_back(i);
                                glue.push_back(0);
                                placed[i] = 1;
                                continue;
                            }
                            for (const size_t g : family[groups[group_of[i]].reference.value_or(group_of[i])])
                            {
                                for (const size_t member : groups[g].chunks)
                                {
                                    if (is_pending[member] && !placed[member])
                                    {
                                        order.push_back(member);
                                        glue.push_back(1);
                                        placed[member] = 1;
                                    }
                                }
                            }
                            glue.back() = 0;
                        }
                    }
                    const auto batches =
                        split_batches(order, max_batch_bytes, [&](size_t i) { return inputs[i].size_bytes(); }, glue);
                    std::array<shared_scratch, 4>
                        scratch; // one per lane, or the first for all (see shares_compression_scratch)
                    const bool share = this->shares_compression_scratch();
                    run_lanes(
                        context.gpu_device,
                        batches.size(),
                        true,
                        [&](const size_t b, const size_t lane)
                        {
                            this->compress_group(
                                inputs,
                                batches[b],
                                context,
                                filters,
                                out,
                                upload_kind,
                                lane,
                                scratch[share ? 0 : lane % scratch.size()],
                                groups,
                                group_of,
                                tap);
                        });
                }

                /// \brief Split `pending` into 64 MB sub-batches and decompress each in one call.
                ///
                /// Decompression has no large fixed scratch (unlike zstd compression), so the batch bounds device
                /// memory (about 2x the batch plus scratch per lane). 64 MB: zstd 3.3 -> 19.5 GB/s into device memory
                /// with two lanes (16 MB left the gpu idle between calls; 256 MB no faster). The asynchronous form
                /// (`validate` off, ordered on a user stream) stays on the calling thread's stream.
                void decompress_groups(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const pitched_span<T>> outputs,
                    const std::vector<size_t>& pending,
                    const cudaMemcpyKind download_kind,
                    const bool validate) const
                {
                    const size_t max_batch_bytes = get_gpu_settings().decompress_batch_bytes;
                    if (pending.empty())
                    {
                        return;
                    }
                    if (std::ranges::none_of(
                            pending,
                            [&](const size_t i) { return chunks[i]->parent || chunks[i]->reference; }))
                    {
                        const auto batches =
                            split_batches(pending, max_batch_bytes, [&](size_t i) { return outputs[i].size_bytes(); });
                        std::array<shared_scratch, 4> scratch; // one per lane
                        run_lanes(
                            chunks[pending.front()]->context.gpu_device,
                            batches.size(),
                            validate,
                            [&](const size_t b, const size_t lane)
                            {
                                this->decompress_group(
                                    chunks,
                                    outputs,
                                    batches[b],
                                    download_kind,
                                    validate,
                                    lane,
                                    {},
                                    scratch[lane % scratch.size()]);
                            });
                        return;
                    }

                    // Cross-channel (`parent`) and cross-layer (`reference`) predicted chunks need their ancestors in
                    // the same batch. Those that were not requested are decoded into scratch (never written out);
                    // chunks are identified by their shared compressed bytes, so a requested chunk and a child's
                    // snapshot of it are decoded once.
                    std::vector<const compressed_chunk<T>*> all(chunks.begin(), chunks.end());
                    std::vector<pitched_span<T>> all_outputs(outputs.begin(), outputs.end());
                    std::vector<char> scratch(all.size(), 0);
                    std::unordered_map<const void*, size_t> index_of;
                    std::vector<size_t> entries = pending;
                    for (const size_t i : pending)
                    {
                        index_of.emplace(all[i]->compressed_data.get(), i);
                    }
                    // Union-find over the links: a family (connected chunks) always shares one batch.
                    std::unordered_map<size_t, size_t> link_of;
                    const auto root = [&](size_t i)
                    {
                        for (auto it = link_of.find(i); it != link_of.end(); it = link_of.find(i))
                        {
                            i = it->second;
                        }
                        return i;
                    };
                    for (size_t k = 0; k < entries.size(); ++k)
                    {
                        for (const auto* link : {&all[entries[k]]->parent, &all[entries[k]]->reference})
                        {
                            if (!*link)
                            {
                                continue;
                            }
                            auto [it, inserted] = index_of.emplace((*link)->compressed_data.get(), all.size());
                            if (inserted)
                            {
                                all.push_back(link->get());
                                // Scratch: sized like the chunk, never dereferenced on the host (see `scratch`).
                                all_outputs.push_back(pitched_span<T>::contiguous(nullptr, (*link)->size()));
                                scratch.push_back(1);
                                entries.push_back(it->second);
                            }
                            const size_t a = root(entries[k]);
                            const size_t b = root(it->second);
                            if (a != b)
                            {
                                link_of[a] = b;
                            }
                        }
                    }
                    // Order by family (the position of its first member) and glue families together so that a batch
                    // never splits one; the order inside a batch does not matter (decompress_group undoes the
                    // predictions only once every chunk of the batch is decoded).
                    std::unordered_map<size_t, size_t> family_rank;
                    for (const size_t e : entries)
                    {
                        family_rank.emplace(root(e), family_rank.size());
                    }
                    std::ranges::stable_sort(
                        entries,
                        [&](const size_t a, const size_t b) { return family_rank[root(a)] < family_rank[root(b)]; });
                    std::vector<char> glue(entries.size(), 0);
                    for (size_t k = 0; k + 1 < entries.size(); ++k)
                    {
                        glue[k] = root(entries[k]) == root(entries[k + 1]);
                    }
                    const auto batches = split_batches(
                        entries,
                        max_batch_bytes,
                        [&](size_t i) { return all_outputs[i].size_bytes(); },
                        glue);
                    std::array<shared_scratch, 4> shared; // one per lane
                    run_lanes(
                        all[entries.front()]->context.gpu_device,
                        batches.size(),
                        validate,
                        [&](const size_t b, const size_t lane)
                        {
                            this->decompress_group(
                                all,
                                all_outputs,
                                batches[b],
                                download_kind,
                                validate,
                                lane,
                                scratch,
                                shared[lane % shared.size()]);
                        });
                }

                /// \brief Whether every element of `data` equals the first, bitwise (NaN payloads, +0.0 vs -0.0).
                ///
                /// All elements equal the first exactly when each equals its successor, so the buffer is compared
                /// against itself shifted by one element: one vectorized memcmp (stopping at the first difference)
                /// instead of one call per element, which ran at ~2.3 GB/s per core and was a third of the compress
                /// cpu time on sparse frames.
                static bool is_constant(std::span<const T> data)
                {
                    return data.size() < 2 ||
                           std::memcmp(data.data(), data.data() + 1, (data.size() - 1) * sizeof(T)) == 0;
                }

                /// \brief Whether every element of the rectangle equals the first, bitwise (its padding repeats it).
                static bool is_constant(const pitched_span<const T>& data)
                {
                    for (size_t row = 0; row < data.rows; ++row)
                    {
                        const T* line = data.data + row * data.pitch;
                        if (std::memcmp(line, data.data, sizeof(T)) != 0 ||
                            !is_constant(std::span<const T>(line, data.row_elems)))
                        {
                            return false;
                        }
                    }
                    return true;
                }

                /// \brief Whether every byte of `value` is zero (bitwise: -0.0 is not).
                static bool zero_bits(const T& value)
                {
                    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
                    return std::all_of(bytes, bytes + sizeof(T), [](const unsigned char b) { return b == 0; });
                }

                /// \brief The reduce segment that fills the rectangle `dst` with `value` (see reduce_segment::src).
                static reduce_segment fill_segment(const pitched_span<T>& dst, const T& value)
                {
                    reduce_segment segment;
                    std::memcpy(&segment.src_pitch, &value, sizeof(T));
                    segment.dst = dst.data;
                    segment.dst_pitch = dst.pitch;
                    segment.width = static_cast<uint32_t>(dst.row_elems);
                    segment.height = static_cast<uint32_t>(dst.rows);
                    return segment;
                }

                /// \brief Fill `count` device elements with `value`.
                ///
                /// A memset when every byte of the value is the same (e.g. zero), otherwise one upload followed by
                /// doubling device-to-device copies (log2(count) calls, no kernel needed).
                static void fill_device(const pitched_span<T>& dst, const T& value)
                {
                    // The first row, then doubling copies of it (log2(rows) calls).
                    fill_device(dst.data, dst.row_elems, value);
                    for (size_t filled = 1; filled < dst.rows; filled *= 2)
                    {
                        cuda_api::instance().memcpy_2d_async(
                            dst.data + filled * dst.pitch,
                            dst.pitch * sizeof(T),
                            dst.data,
                            dst.pitch * sizeof(T),
                            dst.row_elems * sizeof(T),
                            std::min(filled, dst.rows - filled),
                            cudaMemcpyDeviceToDevice);
                    }
                }

                /// \brief Copy the device rectangle `in` into the chunk buffer `dst` (in.size() elements), filling the
                /// padding like the host staging does: the last column, then the last row, in doubling copies.
                static void copy_pitched_device(std::byte* dst, const pitched_span<const T>& in)
                {
                    auto& api = cuda_api::instance();
                    constexpr size_t e = sizeof(T);
                    const size_t row_bytes = in.width * e;
                    api.memcpy_2d_async(
                        dst,
                        row_bytes,
                        in.data,
                        in.pitch * e,
                        in.row_elems * e,
                        in.rows,
                        cudaMemcpyDeviceToDevice);
                    // Columns [row_elems - 1, row_elems - 1 + filled) all hold the last column.
                    for (size_t filled = 1; in.row_elems - 1 + filled < in.width; filled *= 2)
                    {
                        const size_t n = std::min(filled, in.width - (in.row_elems - 1 + filled));
                        api.memcpy_2d_async(
                            dst + (in.row_elems - 1 + filled) * e,
                            row_bytes,
                            dst + (in.row_elems - 1) * e,
                            row_bytes,
                            n * e,
                            in.rows,
                            cudaMemcpyDeviceToDevice);
                    }
                    for (size_t filled = 1; in.rows - 1 + filled < in.height; filled *= 2)
                    {
                        const size_t n = std::min(filled, in.height - (in.rows - 1 + filled));
                        api.memcpy_async(
                            dst + (in.rows - 1 + filled) * row_bytes,
                            dst + (in.rows - 1) * row_bytes,
                            n * row_bytes,
                            cudaMemcpyDeviceToDevice);
                    }
                }

                static void fill_device(T* dst, const size_t count, const T& value)
                {
                    if (count == 0)
                    {
                        return;
                    }
                    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
                    if (std::all_of(bytes, bytes + sizeof(T), [&](unsigned char b) { return b == bytes[0]; }))
                    {
                        cuda_api::instance().memset_async(dst, bytes[0], count * sizeof(T));
                        return;
                    }
                    cuda_api::instance().memcpy_async(dst, &value, sizeof(T), cudaMemcpyHostToDevice);
                    for (size_t filled = 1; filled < count; filled *= 2)
                    {
                        cuda_api::instance().memcpy_async(
                            dst + filled,
                            dst,
                            std::min(filled, count - filled) * sizeof(T),
                            cudaMemcpyDeviceToDevice);
                    }
                }

                /// \brief Compress `inputs[indices]` in one nvcomp call, writing the chunks to `out[indices]`.
                void compress_group(
                    std::span<const pitched_span<const T>> inputs,
                    std::span<const size_t> indices,
                    const nvcomp_context& context,
                    std::vector<gpu_filter>& filters,
                    std::vector<compressed_chunk<T>>& out,
                    const cudaMemcpyKind upload_kind,
                    const size_t lane,
                    shared_scratch& shared,
                    std::span<const chunk_group> groups = {},
                    const std::vector<size_t>& group_of = {},
                    const batch_tap& tap = {}) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    // The caller holds `lane`'s mutex (see detail::run_lanes), which bounds the batches in flight per
                    // device.
                    device_guard guard(context.gpu_device);

                    // Constant host inputs are stored as their value (the same short-cut as `compress`), checked here
                    // in parallel rather than up front so the scan overlaps the other lane's kernels.
                    // Float host chunks take a pipeline variant by sampling (`variants`, per live input: float32
                    // holding half data f2h, integer images read as float q255 / q65535; decided per colour group
                    // below). Device inputs are not sampled and keep the default pipeline.
                    const auto pipelines = upload_kind == cudaMemcpyHostToDevice ? this->variant_filters(filters)
                                                                                 : variant_pipelines{filters};
                    const bool sample =
                        std::ranges::count_if(pipelines, [](const auto& p) { return p.has_value(); }) > 1;
                    std::vector<pipeline_variant> variants;
                    std::vector<size_t> live;
                    if (upload_kind == cudaMemcpyHostToDevice)
                    {
                        std::vector<char> constant(indices.size());
                        std::vector<pipeline_variant> sampled(indices.size(), pipeline_variant::none);
                        std::vector<size_t> order(indices.size());
                        std::iota(order.begin(), order.end(), size_t{0});
                        std::for_each(
                            std::execution::par,
                            order.begin(),
                            order.end(),
                            [&](const size_t g)
                            {
                                constant[g] = is_constant(inputs[indices[g]]);
                                if (sample && !constant[g])
                                {
                                    sampled[g] = sample_variant(inputs[indices[g]], pipelines);
                                }
                            });
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            if (!constant[g])
                            {
                                live.push_back(indices[g]);
                                variants.push_back(sampled[g]);
                                continue;
                            }
                            const size_t num_bytes = data.size_bytes();
                            const size_t num_blocks = (num_bytes + context.block_size - 1) / context.block_size;
                            out[indices[g]] = compressed_chunk<T>(
                                cuda_device_buffer_async<std::byte>{},
                                std::vector<size_t>(num_blocks, 0),
                                this->generate_block_sizes(num_bytes, context.block_size, num_blocks),
                                context,
                                filters,
                                data.data[0]);
                        }
                        if (tap && live.size() != indices.size())
                        {
                            std::vector<size_t> constants;
                            for (size_t g = 0; g < indices.size(); ++g)
                            {
                                if (constant[g])
                                {
                                    constants.push_back(indices[g]);
                                }
                            }
                            const std::vector<const std::byte*> none(constants.size(), nullptr);
                            tap(constants, none);
                        }
                        indices = live;
                        if (indices.empty())
                        {
                            return;
                        }
                    }
                    variants.resize(indices.size(), pipeline_variant::none);
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    // Inputs sit back to back in one device buffer. 256-byte aligned offsets keep every block start
                    // aligned for nvcomp whatever the input sizes.
                    constexpr size_t alignment = 256;
                    std::vector<size_t> offsets(indices.size());
                    size_t total_bytes = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        offsets[g] = total_bytes;
                        total_bytes += (inputs[indices[g]].size_bytes() + alignment - 1) / alignment * alignment;
                    }

                    auto device_uncompressed = make_device_buffer_async<std::byte>(total_bytes);
                    cuda_device_buffer_async<std::byte> device_filtered;
                    if (!filters.empty())
                    {
                        device_filtered = make_device_buffer_async<std::byte>(total_bytes);
                    }
                    // Pageable inputs go up through the pinned staging slots; inputs that are already page-locked are
                    // copied by DMA straight from where they are.
                    // Rectangles (tiles) always go through the staging: the cut happens in its copies.
                    const bool staged = upload_kind == cudaMemcpyHostToDevice &&
                                        !std::all_of(
                                            indices.begin(),
                                            indices.end(),
                                            [&](const size_t i)
                                            {
                                                return inputs[i].is_contiguous() &&
                                                       cuda_api::instance().is_pinned_host_pointer(inputs[i].data);
                                            });
                    if (staged)
                    {
                        std::vector<pinned_staging::piece> pieces(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            pieces[g] = {
                                offsets[g],
                                reinterpret_cast<const std::byte*>(data.data),
                                data.size_bytes(),
                                layout_of(data)};
                        }
                        pinned_staging::for_lane(context.gpu_device, lane)
                            .upload(device_uncompressed.get(), total_bytes, pieces, cudaStreamPerThread);
                    }
                    else
                    {
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto data = inputs[indices[g]];
                            if (!data.is_contiguous())
                            {
                                // Device rectangles only: host ones are staged above.
                                copy_pitched_device(device_uncompressed.get() + offsets[g], data);
                                continue;
                            }
                            cuda_api::instance().memcpy_async(
                                device_uncompressed.get() + offsets[g],
                                data.data,
                                data.size_bytes(),
                                upload_kind);
                        }
                    }
                    if (tap)
                    {
                        // Before the filters, which overwrite the uploaded chunks (stream-ordered after this work).
                        std::vector<const std::byte*> uploaded(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            uploaded[g] = device_uncompressed.get() + offsets[g];
                        }
                        tap(indices, uploaded);
                    }
                    // Cross-channel prediction, in place on the raw batch before the per-chunk pipeline: for every
                    // group whose three chunks are all in this batch (constant ones were taken out above), the device
                    // picks the mode and rewrites the children. The chosen parents come back with the compressed sizes.
                    // A group takes a variant only if all its members do, and then predicts in that variant's domain
                    // (the key must match the pipeline: an fmap key would hand the f2h pipeline float differences).
                    std::vector<size_t> cross_groups;            // indices into `groups`
                    std::vector<size_t> cross_table;             // 4 per group: the 3 offsets and the length
                    std::vector<int8_t> cross_parents;           // 3 per group
                    std::vector<pipeline_variant> cross_variant; // per group: the domain it is predicted in
                    cuda_device_buffer_async<int8_t> device_parents;
                    // Cross-layer prediction (opt-in, chunk_group::reference) runs first, on the raw values of both the
                    // layer and the beauty; the colour stage then sees the differences (see
                    // plugins/cross/layers_kernels.cu).
                    std::vector<size_t> layer_groups; // indices into `groups`
                    std::vector<size_t> layer_table;  // 7 per group: the layer's 3 offsets, the beauty's 3, the length
                    std::vector<int8_t> layer_flags;  // 3 per group
                    cuda_device_buffer_async<int8_t> device_layer_flags;
                    if (!group_of.empty())
                    {
                        constexpr size_t none = static_cast<size_t>(-1);
                        std::vector<size_t> where(inputs.size(), none);
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            where[indices[g]] = g;
                        }
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const size_t group = group_of[indices[g]];
                            if (group == none || groups[group].chunks[0] != indices[g])
                            {
                                continue;
                            }
                            const auto& members = groups[group].chunks;
                            const size_t bytes = inputs[members[0]].size_bytes();
                            const bool complete = std::ranges::all_of(
                                members,
                                [&](const size_t m) { return where[m] != none && inputs[m].size_bytes() == bytes; });
                            if (!complete)
                            {
                                continue;
                            }
                            const pipeline_variant first = variants[where[members[0]]];
                            const pipeline_variant group_variant =
                                std::ranges::all_of(
                                    members,
                                    [&](const size_t m) { return variants[where[m]] == first; })
                                    ? first
                                    : pipeline_variant::none;
                            for (const size_t m : members)
                            {
                                variants[where[m]] = group_variant;
                            }
                            cross_variant.push_back(group_variant);
                            cross_groups.push_back(group);
                            for (const size_t m : members)
                            {
                                cross_table.push_back(offsets[where[m]]);
                            }
                            cross_table.push_back(bytes);
                            // Star modes by default: decoding one channel then pulls in at most one other.
                            const auto forced = groups[group].parents.value_or(
                                std::array<int8_t, 3>{cross::s_auto_star, cross::s_auto_star, cross::s_auto_star});
                            cross_parents.insert(cross_parents.end(), forced.begin(), forced.end());
                            if (const auto reference = groups[group].reference;
                                reference && layers::instance().available())
                            {
                                const auto& beauty = groups[*reference].chunks;
                                if (std::ranges::all_of(
                                        beauty,
                                        [&](const size_t m)
                                        { return where[m] != none && inputs[m].size_bytes() == bytes; }))
                                {
                                    layer_groups.push_back(group);
                                    for (const size_t m : members)
                                    {
                                        layer_table.push_back(offsets[where[m]]);
                                    }
                                    for (const size_t m : beauty)
                                    {
                                        layer_table.push_back(offsets[where[m]]);
                                    }
                                    layer_table.push_back(bytes);
                                }
                            }
                        }
                        if (!layer_groups.empty())
                        {
                            layer_flags.assign(layer_groups.size() * 3, 0);
                            device_layer_flags = make_device_buffer_async<int8_t>(layer_flags.size());
                            layers::instance().forward(
                                device_uncompressed.get(),
                                layer_table,
                                device_layer_flags.get(),
                                context.row_stride,
                                sizeof(T),
                                !std::is_integral_v<T>);
                        }
                        if (!cross_groups.empty())
                        {
                            // Sorted by variant: one forward call per key.
                            std::vector<size_t> by_key(cross_groups.size());
                            std::iota(by_key.begin(), by_key.end(), size_t{0});
                            std::ranges::stable_sort(by_key, {}, [&](const size_t a) { return cross_variant[a]; });
                            const auto old_groups = std::exchange(cross_groups, {});
                            const auto old_table = std::exchange(cross_table, {});
                            const auto old_parents = std::exchange(cross_parents, {});
                            for (const size_t a : by_key)
                            {
                                cross_groups.push_back(old_groups[a]);
                                cross_table.insert(
                                    cross_table.end(),
                                    old_table.begin() + a * 4,
                                    old_table.begin() + a * 4 + 4);
                                cross_parents.insert(
                                    cross_parents.end(),
                                    old_parents.begin() + a * 3,
                                    old_parents.begin() + a * 3 + 3);
                            }
                            device_parents =
                                cuda_device_buffer_async<int8_t>::from_host(std::span<const int8_t>(cross_parents));
                            const std::span<const size_t> table(cross_table);
                            for (size_t start = 0; start < by_key.size();)
                            {
                                const pipeline_variant variant = cross_variant[by_key[start]];
                                size_t end = start + 1;
                                while (end < by_key.size() && cross_variant[by_key[end]] == variant)
                                {
                                    ++end;
                                }
                                cross::instance().forward(
                                    device_uncompressed.get(),
                                    table.subspan(start * 4, (end - start) * 4),
                                    device_parents.get() + start * 3,
                                    context.row_stride,
                                    sizeof(T),
                                    cross_key(variant));
                                start = end;
                            }
                        }
                    }

                    // Every input is a segment of the batch buffer: one launch per filter covers them all, and the
                    // pipeline ping-pongs the whole batch, so every result lands in the same buffer.
                    std::byte* source = device_uncompressed.get();
                    std::vector<size_t> lengths(indices.size());
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        lengths[g] = inputs[indices[g]].size_bytes();
                    }
                    const auto pipeline_of = [&](const size_t g) -> const std::vector<gpu_filter>&
                    { return *pipelines[static_cast<size_t>(variants[g])]; };
                    std::optional<segment_table> table;
                    // The default pipeline chooses each chunk's predictor on the device; the modes come back with the
                    // compressed sizes.
                    cuda_device_buffer_async<int8_t> device_modes;
                    std::vector<int8_t> modes(indices.size(), 0);
                    if (!filters.empty())
                    {
                        table.emplace(offsets, lengths);
                        if (this->chooses_predictor(filters))
                        {
                            device_modes = make_device_buffer_async<int8_t>(indices.size());
                        }
                        // The variants differ from the default only in elementwise stages (head, fold): see
                        // apply_forward_pipelines. One pipeline for the whole batch (the common case) is the fused
                        // predictor-choice launch of the default pipeline.
                        std::vector<const std::vector<gpu_filter>*> per_input(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            per_input[g] = &pipeline_of(g);
                        }
                        source = static_cast<std::byte*>(cuda::apply_forward_pipelines<T>(
                            per_input,
                            device_uncompressed.get(),
                            device_filtered.get(),
                            *table,
                            context.row_stride,
                            device_modes.get()));
                    }

                    // One block list over every input; blocks never straddle two inputs.
                    std::vector<std::vector<size_t>> block_sizes(indices.size());
                    std::vector<size_t> first_block(indices.size());
                    std::vector<void*> host_block_ptrs;
                    std::vector<size_t> host_block_bytes;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        first_block[g] = host_block_ptrs.size();
                        const size_t num_bytes = lengths[g];
                        const size_t num_blocks = (num_bytes + context.block_size - 1) / context.block_size;
                        block_sizes[g] = this->generate_block_sizes(num_bytes, context.block_size, num_blocks);
                        for (size_t j = 0; j < num_blocks; ++j)
                        {
                            host_block_ptrs.push_back(source + offsets[g] + j * context.block_size);
                            host_block_bytes.push_back(block_sizes[g][j]);
                        }
                    }
                    const size_t total_blocks = host_block_ptrs.size();

                    auto options = context.comp_options;
                    const size_t max_compressed = this->block_max_compressed_size(context.block_size, options);
                    auto temp_compressed = make_device_buffer_async<std::byte>(total_blocks * max_compressed);
                    std::vector<void*> host_compressed_ptrs(total_blocks);
                    for (size_t k = 0; k < total_blocks; ++k)
                    {
                        host_compressed_ptrs[k] = temp_compressed.get() + k * max_compressed;
                    }

                    auto device_block_ptrs = cuda_device_buffer_async<void*>::from_host(host_block_ptrs);
                    auto device_block_bytes = cuda_device_buffer_async<size_t>::from_host(host_block_bytes);

                    // planepack shortens the data and lays the blocks out over the packed stream on the device
                    // (stream-ordered after the uploads above): nothing waits for the packed lengths before the nvcomp
                    // call, the block sizes come back with the compressed sizes.
                    bool packed = false;
                    if (cuda::ends_in_planepack(filters))
                    {
                        std::byte* target =
                            source == device_uncompressed.get() ? device_filtered.get() : device_uncompressed.get();
                        packed = cuda::pack_forward<T>(
                            source,
                            target,
                            *table,
                            context.block_size,
                            first_block,
                            device_block_ptrs.get(),
                            device_block_bytes.get());
                        if (packed)
                        {
                            source = target;
                        }
                    }

                    // Release whichever buffer the filters (and planepack) did not end in before the nvcomp call;
                    // stream-ordered, so this is safe with the filter kernels still in flight and frees a whole batch
                    // of device memory.
                    if (!filters.empty())
                    {
                        if (source == device_uncompressed.get())
                        {
                            device_filtered = {};
                        }
                        else
                        {
                            device_uncompressed = {};
                        }
                    }

                    auto device_compressed_ptrs = cuda_device_buffer_async<void*>::from_host(host_compressed_ptrs);
                    auto device_compressed_bytes = make_device_buffer_async<size_t>(total_blocks);
                    auto device_statuses = make_device_buffer_async<nvcompStatus_t>(total_blocks);

                    shared.use(
                        this->get_temp_bytes(context.block_size, total_blocks, context.comp_options),
                        [&](cuda_device_buffer_async<std::byte>& scratch)
                        {
                            this->compression_impl(
                                context.block_size,
                                total_blocks,
                                device_block_ptrs,
                                device_block_bytes,
                                scratch,
                                device_compressed_ptrs,
                                device_compressed_bytes,
                                device_statuses,
                                context.comp_options);
                        });
                    // The input is no longer needed (stream-ordered after the kernels): its memory is free for the
                    // fitted chunk buffers below rather than adding to the peak.
                    device_uncompressed = {};
                    device_filtered = {};

                    std::vector<size_t> host_compressed_bytes(total_blocks);
                    std::vector<nvcompStatus_t> host_statuses(total_blocks);
                    device_compressed_bytes.to_host(std::span<size_t>(host_compressed_bytes));
                    device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));
                    if (!cross_groups.empty())
                    {
                        device_parents.to_host(std::span<int8_t>(cross_parents));
                    }
                    if (packed)
                    {
                        device_block_bytes.to_host(std::span<size_t>(host_block_bytes));
                    }
                    if (!layer_groups.empty())
                    {
                        device_layer_flags.to_host(std::span<int8_t>(layer_flags));
                    }
                    if (device_modes.get() != nullptr)
                    {
                        device_modes.to_host(std::span<int8_t>(modes));
                    }
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                    this->validate_per_block_statuses(host_statuses);

                    // Compact each input's blocks into its own tightly sized buffer, as `compress` does, with all the
                    // block copies of the batch in one gather kernel (one call per block cost ~8 us of host time each).
                    std::vector<std::byte*> copy_dsts;
                    std::vector<const std::byte*> copy_srcs;
                    std::vector<size_t> copy_sizes;
                    copy_dsts.reserve(total_blocks);
                    copy_srcs.reserve(total_blocks);
                    copy_sizes.reserve(total_blocks);
                    size_t block = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const size_t num_blocks = block_sizes[g].size();
                        std::vector<size_t> sizes(
                            host_compressed_bytes.begin() + static_cast<std::ptrdiff_t>(block),
                            host_compressed_bytes.begin() + static_cast<std::ptrdiff_t>(block + num_blocks));
                        std::copy_n(
                            host_block_bytes.begin() + static_cast<std::ptrdiff_t>(block),
                            num_blocks,
                            block_sizes[g].begin());
                        const bool shrunk =
                            std::accumulate(block_sizes[g].begin(), block_sizes[g].end(), size_t{0}) != lengths[g];
                        const size_t fitted_bytes = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
                        auto fitted = make_device_buffer_async<std::byte>(fitted_bytes);
                        size_t dst = 0;
                        for (size_t j = 0; j < num_blocks; ++j)
                        {
                            if (sizes[j] != 0)
                            {
                                copy_dsts.push_back(fitted.get() + dst);
                                copy_srcs.push_back(temp_compressed.get() + (block + j) * max_compressed);
                                copy_sizes.push_back(sizes[j]);
                            }
                            dst += sizes[j];
                        }
                        out[indices[g]] = compressed_chunk<T>(
                            std::move(fitted),
                            std::move(sizes),
                            std::move(block_sizes[g]),
                            context,
                            cuda::chosen_pipeline(
                                pipeline_of(g),
                                context.row_stride,
                                static_cast<cuda::predictor>(modes[g])),
                            std::nullopt,
                            shrunk ? lengths[g] : 0);
                        block += num_blocks;
                    }
                    gather::instance().copy(copy_dsts, copy_srcs, copy_sizes);

                    // Link the children to snapshots of their parents, parents first so that a depth-2 child's parent
                    // already carries its own.
                    for (int depth = 1; depth <= 2; ++depth)
                    {
                        for (size_t a = 0; a < cross_groups.size(); ++a)
                        {
                            const auto& members = groups[cross_groups[a]].chunks;
                            const int8_t* parents = cross_parents.data() + a * 3;
                            for (size_t c = 0; c < 3; ++c)
                            {
                                const int8_t p = parents[c];
                                if (p >= 0 && (parents[p] < 0 ? 1 : 2) == depth)
                                {
                                    out[members[c]].parent = out[members[static_cast<size_t>(p)]].share();
                                }
                                out[members[c]].cross_group = parents[0] >= 0 || parents[1] >= 0 || parents[2] >= 0;
                            }
                        }
                    }
                    // Then the layer members to snapshots of the beauty's (which carry their colour parents). Colour
                    // snapshots taken above lack their chunk's reference on purpose: a colour child is rebuilt from its
                    // parent's values before the layer stage is undone, so it never needs the parent's reference.
                    for (size_t a = 0; a < layer_groups.size(); ++a)
                    {
                        const auto& group = groups[layer_groups[a]];
                        for (size_t c = 0; c < 3; ++c)
                        {
                            if (layer_flags[a * 3 + c] != 0)
                            {
                                out[group.chunks[c]].reference = out[groups[*group.reference].chunks[c]].share();
                            }
                        }
                    }
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                }


                /// \brief Decompress `chunks[indices]` into `outputs[indices]` with one nvcomp call.
                void decompress_group(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const pitched_span<T>> outputs,
                    std::span<const size_t> indices,
                    const cudaMemcpyKind download_kind,
                    const bool validate,
                    const size_t lane,
                    std::span<const char> scratch_outputs,
                    shared_scratch& shared) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    const auto same_pipeline = [](const compressed_chunk<T>& a, const compressed_chunk<T>& b)
                    {
                        return a.context.row_stride == b.context.row_stride &&
                               std::ranges::equal(
                                   a.filters,
                                   b.filters,
                                   [](const gpu_filter& x, const gpu_filter& y) { return x.type == y.type; });
                    };
                    // Chunks sharing a pipeline go next to each other: the backward filters launch once per run of
                    // them (below), and nothing else depends on the order within a batch. Stable, so a batch of one
                    // pipeline keeps its order. Scratch chunks (ancestors nobody asked for) go after every requested
                    // one, so a host download stops before them: interleaved, they doubled the bytes sent down.
                    const auto is_scratch_index = [&](const size_t i)
                    { return !scratch_outputs.empty() && scratch_outputs[i] != 0; };
                    std::vector<size_t> pipeline_of(indices.size());
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        pipeline_of[g] = g;
                        for (size_t h = 0; h < g; ++h)
                        {
                            if (pipeline_of[h] == h && same_pipeline(*chunks[indices[h]], *chunks[indices[g]]))
                            {
                                pipeline_of[g] = h;
                                break;
                            }
                        }
                    }
                    // Parents an earlier batch kept (parent_cache) are copied instead of decoded: they go after the
                    // decoded chunks of their kind, outside the filter runs. Synchronous calls only (see the cache).
                    auto& cache = parent_cache::instance();
                    const size_t batch = validate ? cache.begin_batch() : 0;
                    const auto keepable = [&](const compressed_chunk<T>& chunk)
                    { return validate && chunk.cross_group && !chunk.parent && !chunk.reference; };
                    std::vector<parent_cache::buffer> found(indices.size());
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        if (const auto& chunk = *chunks[indices[g]]; keepable(chunk))
                        {
                            found[g] = cache.find(chunk.compressed_data, chunk.context.gpu_device, batch);
                        }
                    }
                    std::vector<size_t> by_pipeline(indices.size());
                    std::iota(by_pipeline.begin(), by_pipeline.end(), size_t{0});
                    std::ranges::stable_sort(
                        by_pipeline,
                        {},
                        [&](const size_t g)
                        { return std::tuple{is_scratch_index(indices[g]), found[g] != nullptr, pipeline_of[g]}; });
                    std::vector<size_t> sorted_indices;
                    std::vector<parent_cache::buffer> kept;
                    sorted_indices.reserve(indices.size());
                    for (const size_t g : by_pipeline)
                    {
                        sorted_indices.push_back(indices[g]);
                        kept.push_back(std::move(found[g]));
                    }
                    indices = sorted_indices;
                    const nvcomp_context& context = chunks[indices.front()]->context;
                    device_guard guard(context.gpu_device);
                    cuda_api::instance().set_mem_pool_size(context.gpu_device);

                    // Outputs sit back to back in one device buffer at 256-byte aligned offsets.
                    constexpr size_t alignment = 256;
                    std::vector<size_t> offsets(indices.size());
                    size_t total_bytes = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        offsets[g] = total_bytes;
                        total_bytes += (outputs[indices[g]].size_bytes() + alignment - 1) / alignment * alignment;
                    }
                    auto device_output = make_device_buffer_async<std::byte>(total_bytes);

                    // One block list over every chunk; the compressed blocks are read in place from device memory.
                    std::vector<const void*> host_compressed_ptrs;
                    std::vector<size_t> host_compressed_bytes;
                    std::vector<void*> host_uncompressed_ptrs;
                    std::vector<size_t> host_uncompressed_bytes;
                    size_t max_block_size = 0;
                    bool any_filters = false;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        if (kept[g])
                        {
                            continue;
                        }
                        const auto& chunk = *chunks[indices[g]];
                        const std::byte* compressed = chunk.compressed_data->get();
                        std::byte* uncompressed = device_output.get() + offsets[g];
                        for (size_t j = 0; j < chunk.compressed_block_sizes.size(); ++j)
                        {
                            host_compressed_ptrs.push_back(compressed);
                            host_compressed_bytes.push_back(chunk.compressed_block_sizes[j]);
                            host_uncompressed_ptrs.push_back(uncompressed);
                            host_uncompressed_bytes.push_back(chunk.uncompressed_block_sizes[j]);
                            compressed += chunk.compressed_block_sizes[j];
                            uncompressed += chunk.uncompressed_block_sizes[j];
                        }
                        max_block_size = std::max(max_block_size, chunk.context.block_size);
                        any_filters = any_filters || !chunk.filters.empty();
                    }
                    const size_t total_blocks = host_compressed_ptrs.size();

                    cuda_device_buffer_async<nvcompStatus_t> device_statuses;
                    if (total_blocks != 0) // else every chunk was kept
                    {
                        auto device_compressed_ptrs =
                            cuda_device_buffer_async<const void*>::from_host(host_compressed_ptrs);
                        auto device_compressed_bytes =
                            cuda_device_buffer_async<size_t>::from_host(host_compressed_bytes);
                        auto device_uncompressed_ptrs =
                            cuda_device_buffer_async<void*>::from_host(host_uncompressed_ptrs);
                        auto device_uncompressed_bytes =
                            cuda_device_buffer_async<size_t>::from_host(host_uncompressed_bytes);
                        device_statuses = make_device_buffer_async<nvcompStatus_t>(total_blocks);
                        shared.use(
                            this->get_temp_bytes(max_block_size, total_blocks, context.decomp_options),
                            [&](cuda_device_buffer_async<std::byte>& scratch)
                            {
                                this->decompression_impl(
                                    total_blocks,
                                    device_compressed_ptrs,
                                    device_compressed_bytes,
                                    scratch,
                                    device_uncompressed_ptrs,
                                    device_uncompressed_bytes,
                                    device_statuses,
                                    context.decomp_options);
                            });
                    }

                    // Every chunk records its own filters. A run of consecutive chunks sharing a pipeline and scanline
                    // width (normally the whole batch) is the segments of one backward pipeline call, i.e. one launch
                    // per filter. Runs, not groups: a segmented scan covers everything between its first and last
                    // segment. Each run's result lands in either buffer (ping-pong).
                    cuda_device_buffer_async<std::byte> device_unfiltered;
                    if (any_filters)
                    {
                        device_unfiltered = make_device_buffer_async<std::byte>(total_bytes);
                    }
                    std::vector<const std::byte*> results(indices.size());
                    const std::byte* last_base = device_output.get();
                    for (size_t g = 0; g < indices.size();)
                    {
                        if (kept[g])
                        {
                            ++g;
                            continue;
                        }
                        const auto& chunk = *chunks[indices[g]];
                        size_t end = g + 1;
                        while (end < indices.size() && !kept[end] && same_pipeline(*chunks[indices[end]], chunk))
                        {
                            ++end;
                        }
                        const std::byte* base = device_output.get();
                        if (!chunk.filters.empty())
                        {
                            std::vector<size_t> run_lengths;
                            for (size_t h = g; h < end; ++h)
                            {
                                run_lengths.push_back(outputs[indices[h]].size_bytes());
                            }
                            const segment_table table(
                                std::vector<size_t>(offsets.begin() + g, offsets.begin() + end),
                                std::move(run_lengths));
                            std::byte* source = device_output.get();
                            std::byte* target = device_unfiltered.get();
                            if (cuda::ends_in_planepack(chunk.filters))
                            {
                                // Chunks stored unpacked restore their own length and are copied through.
                                std::vector<size_t> packed_lengths;
                                for (size_t h = g; h < end; ++h)
                                {
                                    packed_lengths.push_back(chunks[indices[h]]->block_bytes());
                                }
                                if (cuda::unpack_backward<T>(source, target, table, packed_lengths) == target)
                                {
                                    std::swap(source, target);
                                }
                            }
                            base = static_cast<const std::byte*>(cuda::apply_backward_pipeline<T>(
                                chunk.filters,
                                source,
                                target,
                                table,
                                chunk.context.row_stride));
                        }
                        for (size_t h = g; h < end; ++h)
                        {
                            results[h] = base + offsets[h];
                        }
                        last_base = base;
                        g = end;
                    }
                    // Kept parents land in the buffer the decoded chunks ended in (one download window); decoded
                    // scratch parents are kept for the next batches, published once this one has synchronized.
                    std::vector<std::pair<size_t, parent_cache::buffer>> to_keep;
                    const size_t budget = get_gpu_settings().parent_cache_bytes;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const size_t bytes = outputs[indices[g]].size_bytes();
                        if (kept[g])
                        {
                            results[g] = last_base + offsets[g];
                            cuda_api::instance().memcpy_async(
                                const_cast<std::byte*>(results[g]),
                                kept[g]->get(),
                                bytes,
                                cudaMemcpyDeviceToDevice);
                        }
                        else if (
                            budget != 0 && is_scratch_index(indices[g]) && keepable(*chunks[indices[g]]) &&
                            cache.has_room(chunks[indices[g]]->compressed_data, bytes, batch, budget))
                        {
                            auto copy = make_device_buffer_async<std::byte>(bytes);
                            cuda_api::instance().memcpy_async(copy.get(), results[g], bytes, cudaMemcpyDeviceToDevice);
                            to_keep.emplace_back(
                                g,
                                std::make_shared<const cuda_device_buffer_async<std::byte>>(std::move(copy)));
                        }
                    }

                    // Cross-channel predicted chunks: rebuilt from their parents (in this batch, see
                    // decompress_groups) once every pipeline is undone, one launch per depth, parents first; then
                    // cross-layer predicted ones from their references.
                    if (!scratch_outputs.empty())
                    {
                        std::unordered_map<const void*, size_t> position;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            position.emplace(chunks[indices[g]]->compressed_data.get(), g);
                        }
                        // Per depth and variant: children of f2h / q chunks were predicted in that variant's domain.
                        std::array<std::vector<std::array<size_t, 3>>, 2 * s_variant_count> links;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto* chunk = chunks[indices[g]];
                            if (!chunk->parent)
                            {
                                continue;
                            }
                            const auto& grandparent = chunk->parent->parent;
                            const size_t depth = grandparent ? 1 : 0;
                            if (grandparent && grandparent->parent)
                            {
                                throw std::runtime_error(
                                    "compressed: cross-channel chains deeper than 2 are not supported");
                            }
                            const size_t p = position.at(chunk->parent->compressed_data.get());
                            links[depth * s_variant_count + static_cast<size_t>(variant_of(chunk->filters))].push_back(
                                {reinterpret_cast<size_t>(results[g]),
                                 reinterpret_cast<size_t>(results[p]),
                                 outputs[indices[g]].size_bytes()});
                        }
                        for (size_t level = 0; level < links.size(); ++level)
                        {
                            cross::instance().backward(
                                links[level],
                                sizeof(T),
                                cross_key(static_cast<pipeline_variant>(level % s_variant_count)));
                        }
                        // Then cross-layer prediction: a reference is a beauty chunk, never predicted from a layer, and
                        // complete now; the cross plugin's backward is the same addition.
                        std::vector<std::array<size_t, 3>> layer_links;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto* chunk = chunks[indices[g]];
                            if (chunk->reference)
                            {
                                layer_links.push_back(
                                    {reinterpret_cast<size_t>(results[g]),
                                     reinterpret_cast<size_t>(
                                         results[position.at(chunk->reference->compressed_data.get())]),
                                     outputs[indices[g]].size_bytes()});
                            }
                        }
                        cross::instance().backward(layer_links, sizeof(T), !std::is_integral_v<T>);
                    }

                    // Pageable host outputs go down through the pinned staging slots, one DMA per window when every
                    // result landed in the same buffer (the ping-pong ends in the same one for equal filter counts).
                    // Outputs that are already page-locked are written by DMA directly.
                    const std::byte* result_base = results.front() - offsets.front();
                    bool one_buffer = true;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        one_buffer = one_buffer && results[g] - offsets[g] == result_base;
                    }
                    const bool pinned_outputs =
                        download_kind == cudaMemcpyDeviceToHost &&
                        std::all_of(
                            indices.begin(),
                            indices.end(),
                            [&](const size_t i)
                            {
                                return is_scratch_index(i) ||
                                       (outputs[i].is_contiguous() &&
                                        cuda_api::instance().is_pinned_host_pointer(outputs[i].data));
                            });
                    const auto is_scratch = [&](const size_t g) { return is_scratch_index(indices[g]); };
                    if (download_kind == cudaMemcpyDeviceToHost && one_buffer && !pinned_outputs)
                    {
                        std::vector<pinned_staging::out_piece> pieces;
                        size_t download_bytes = 0; // the scratch chunks sit after this (see the sort above)
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto output = outputs[indices[g]];
                            if (!is_scratch(g))
                            {
                                pieces.push_back(
                                    {offsets[g],
                                     reinterpret_cast<std::byte*>(output.data),
                                     output.size_bytes(),
                                     layout_of(output)});
                                download_bytes = offsets[g] + output.size_bytes();
                            }
                        }
                        pinned_staging::for_lane(context.gpu_device, lane)
                            .download(result_base, download_bytes, pieces, cudaStreamPerThread);
                    }
                    else
                    {
                        // Device rectangles (tiles) go out as one gather_2d launch instead of a cudaMemcpy2DAsync
                        // per tile (lz4 / snappy decode into device memory ~10% faster) or a batched memcpy per row.
                        std::vector<size_t> rects;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto output = outputs[indices[g]];
                            if (is_scratch(g))
                            {
                                continue;
                            }
                            if (output.is_contiguous())
                            {
                                cuda_api::instance().memcpy_async(
                                    static_cast<void*>(output.data),
                                    results[g],
                                    output.size_bytes(),
                                    download_kind);
                                continue;
                            }
                            if (download_kind != cudaMemcpyDeviceToDevice)
                            {
                                cuda_api::instance().memcpy_2d_async(
                                    output.data,
                                    output.pitch * sizeof(T),
                                    results[g],
                                    output.width * sizeof(T),
                                    output.row_elems * sizeof(T),
                                    output.rows,
                                    download_kind);
                                continue;
                            }
                            rects.insert(
                                rects.end(),
                                {reinterpret_cast<size_t>(output.data),
                                 reinterpret_cast<size_t>(results[g]),
                                 output.pitch * sizeof(T),
                                 output.width * sizeof(T),
                                 output.row_elems * sizeof(T),
                                 output.rows});
                        }
                        gather::instance().copy_2d(rects);
                    }

                    // The asynchronous (user stream) form cannot wait for the statuses; the temporaries are freed
                    // stream-ordered, so returning early is safe.
                    if (validate)
                    {
                        std::vector<nvcompStatus_t> host_statuses(total_blocks);
                        if (total_blocks != 0)
                        {
                            device_statuses.to_host(std::span<nvcompStatus_t>(host_statuses));
                        }
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        this->validate_per_block_statuses(host_statuses);
                        for (auto& [g, copy] : to_keep)
                        {
                            const auto& chunk = *chunks[indices[g]];
                            cache.insert(
                                chunk.compressed_data,
                                chunk.context.gpu_device,
                                std::move(copy),
                                batch,
                                budget);
                        }
                    }
                }


                /// \brief The staging layout of a chunk: none (0) when it is contiguous.
                template<typename U>
                static pinned_staging::pitch2d layout_of(const pitched_span<U>& chunk)
                {
                    if (chunk.is_contiguous())
                    {
                        return {};
                    }
                    return {
                        chunk.row_elems * sizeof(T),
                        chunk.rows,
                        chunk.pitch * sizeof(T),
                        chunk.width * sizeof(T),
                        sizeof(T)};
                }

                /// \brief Compute a vector of all the block sizes of the uncompressed data.
                ///
                /// All elements will be == to `block_size` except the last element which will be the mod.
                ///
                /// \param num_bytes The total uncompressed bytes
                /// \param block_size The block size, already fitted to fit within
                /// \param num_blocks The number of blocks to generate.
                std::vector<size_t> generate_block_sizes(
                    const size_t num_bytes,
                    const size_t block_size,
                    const size_t num_blocks) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    std::vector<size_t> out(num_blocks, block_size);
                    if (!out.empty())
                    {
                        out[out.size() - 1] = num_bytes - (block_size * (num_blocks - 1));
                    }
                    return out;
                }
            };
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
