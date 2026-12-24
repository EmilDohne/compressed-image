/*
The base class of all gpu compressors. It moves chunks between the host and the device, predicts and filters them and
splits them into the blocks that nvcomp compresses. The derived classes add the codec (see nvcomp_compressor.h).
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
#include "compressed/cuda/compressors/detail/shared_scratch.h"
#include "compressed/cuda/gpu.h"
#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/pipeline/filter.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/cross.h"
#include "compressed/cuda/plugins/gather.h"
#include "compressed/cuda/plugins/layers.h"
#include "compressed/cuda/plugins/reduce.h"
#include "compressed/detail/half.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief A function that is called with the chunks of a batch after they were uploaded.
        ///
        /// It is called with the indices of the inputs and each chunk in device memory including its padding, or a
        /// nullptr for a constant chunk as these are not uploaded. It may enqueue work that reads the chunks on
        /// `cudaStreamPerThread`. It can be called from several threads at once.
        using batch_tap =
            std::function<void(std::span<const size_t> indices, std::span<const std::byte* const> device_chunks)>;


        namespace detail
        {
            /// \brief Check that every output has the size of its chunk. Empty outputs are skipped.
            ///
            /// \throws std::invalid_argument if the counts or any size do not match.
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
                                "decompress: output {} holds {} elements but its chunk holds {}",
                                i,
                                outputs[i].size(),
                                chunks[i]->size()));
                    }
                }
            }


            /// \brief The base class of the gpu compressors.
            ///
            /// The naming follows blosc2: a channel holds chunks, which are split into blocks. nvcomp calls the blocks
            /// chunks. How a chunk is split is not visible to the caller.
            ///
            /// A derived class implements:
            ///
            /// codec
            ///     The codec of the compressor.
            /// default_compression_opts, default_decompression_opts
            ///     The options of the codec.
            /// max_block_size
            ///     The largest block the codec can compress.
            /// compress_scratch_bytes, decompress_scratch_bytes, max_compressed_bytes
            ///     The device memory a call needs.
            /// compress_blocks, decompress_blocks
            ///     The calls to the codec.
            ///
            /// \tparam T The element type of the chunks.
            template<typename T>
            struct compressor
            {
                /// \brief The filters that are applied if the caller does not pass any.
                ///
                /// The values are predicted from their neighbours and stored as the bit planes of the differences.
                virtual std::vector<gpu_filter> get_default_filters() const
                {
                    using enum cuda::enums::filter;
                    std::vector<gpu_filter> filters;
                    if constexpr (!std::is_integral_v<T>)
                    {
                        filters.push_back(gpu_filter{fmap});
                    }
                    filters.push_back(gpu_filter{med});
                    // The differences have trailing zero bits if the data was converted from a smaller type. signmag
                    // keeps these and zigzag does not, which is better if there are none.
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

                /// \brief Pipelines for floating point data that was converted from another type. They use another
                /// first filter than the default pipeline.
                enum class pipeline_variant : uint8_t
                {
                    /// The default pipeline.
                    none,
                    /// For float data that was converted from half.
                    f2h,
                    /// For data that was converted from uint8_t.
                    q255,
                    /// For data that was converted from uint16_t.
                    q65535,
                };
                constexpr static size_t s_variant_count = 4;
                using variant_pipelines = std::array<std::optional<std::vector<gpu_filter>>, s_variant_count>;

                /// \brief The pipelines that can be used for a chunk, indexed by pipeline_variant.
                ///
                /// The variants are only set if `filters` are the default ones, their plugins are available and they
                /// are enabled in the gpu_settings.
                variant_pipelines variant_filters(const std::vector<gpu_filter>& filters) const
                {
                    variant_pipelines out;
                    out[0] = filters;
                    if constexpr (!std::is_integral_v<T>)
                    {
                        using enum cuda::enums::filter;
                        if (filters.empty() || filters.front().type != fmap || filters != this->get_default_filters() ||
                            !cuda::filter::fmap::instance().available())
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
                        if constexpr (std::is_same_v<T, float>)
                        {
                            if (settings.f2h && cuda::filter::f2h::instance().available())
                            {
                                out[static_cast<size_t>(pipeline_variant::f2h)] = with_head(f2h);
                            }
                        }
                        if (settings.quant && cuda::filter::zigzag::instance().available())
                        {
                            if (cuda::filter::q255::instance().available())
                            {
                                out[static_cast<size_t>(pipeline_variant::q255)] = with_head(q255);
                            }
                            if (cuda::filter::q65535::instance().available())
                            {
                                out[static_cast<size_t>(pipeline_variant::q65535)] = with_head(q65535);
                            }
                        }
                    }
                    return out;
                }

                /// \brief The variant of a pipeline.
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

                /// \brief Whether the predictor may be chosen per chunk (see cuda::predictor_choice_at), which is only
                /// the case for the default filters.
                bool chooses_predictor(const std::vector<gpu_filter>& filters) const
                {
                    return filters == this->get_default_filters();
                }

                /// \brief The domain in which the chunks of a variant are predicted from each other, which is that of
                /// the first filter of its pipeline.
                [[nodiscard]] static constexpr abi::prediction_domain domain_of(const pipeline_variant variant) noexcept
                {
                    switch (variant)
                    {
                    case pipeline_variant::f2h:
                        return abi::prediction_domain::f2h;
                    case pipeline_variant::q255:
                        return abi::prediction_domain::q255;
                    case pipeline_variant::q65535:
                        return abi::prediction_domain::q65535;
                    default:
                        return std::is_integral_v<T> ? abi::prediction_domain::integer : abi::prediction_domain::fmap;
                    }
                }

                /// \brief Whether `pred` holds for 4096 elements of a chunk.
                ///
                /// These are 256 runs of 16 elements. Their distances are multiples of the golden ratio so that they do
                /// not all start in the same column.
                ///
                /// \return False for an empty chunk.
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

                /// \brief Whether all sampled elements of a chunk can be converted to half and back without a loss.
                static bool is_halfable(const pitched_span<const T>& data)
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
                        return compressor::all_sampled(
                            data,
                            [](const float value)
                            {
                                const float back = NAMESPACE_COMPRESSED_IMAGE::detail::half_to_float(
                                    NAMESPACE_COMPRESSED_IMAGE::detail::float_to_half(value));
                                return std::memcmp(&back, &value, sizeof(float)) == 0;
                            });
                    }
                    else
                    {
                        return false;
                    }
                }

                /// \brief Whether a chunk was converted from integers with a maximum of N.
                ///
                /// All sampled elements have to be float(k) * float(1 / N) for some integer k, which is limited to 255
                /// for half. This is false if all of them are 0 or 1.
                template<uint32_t N>
                static bool is_quantized(const pitched_span<const T>& data)
                {
                    if constexpr (!std::is_integral_v<T>)
                    {
                        constexpr uint32_t k_max = (sizeof(T) == 2 && N > 255) ? 255 : N;
                        bool inner = false;
                        const bool all = compressor::all_sampled(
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

                /// \brief Choose the variant for a chunk by its content.
                ///
                /// \param data      The chunk, in host memory.
                /// \param pipelines The pipelines to choose from.
                static pipeline_variant sample_variant(
                    const pitched_span<const T>& data,
                    const variant_pipelines& pipelines)
                {
                    const auto has = [&](const pipeline_variant v)
                    { return pipelines[static_cast<size_t>(v)].has_value(); };
                    if (has(pipeline_variant::f2h) && compressor::is_halfable(data))
                    {
                        return pipeline_variant::f2h;
                    }
                    if (has(pipeline_variant::q255) && compressor::template is_quantized<255>(data))
                    {
                        return pipeline_variant::q255;
                    }
                    if (has(pipeline_variant::q65535) && compressor::template is_quantized<65535>(data))
                    {
                        return pipeline_variant::q65535;
                    }
                    return pipeline_variant::none;
                }

                virtual ~compressor() = default;

                /// \brief The chunk of an empty input, which has no blocks.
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

                /// \brief Compress a single buffer.
                ///
                /// \param data     The buffer to compress (host memory).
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

                /// \brief Compress several buffers, e.g. every channel of an image.
                ///
                /// This gives the same chunks as compressing them one by one, but is a lot faster as a single buffer
                /// has too few blocks to use the whole gpu.
                ///
                /// \param inputs          The buffers to compress (host memory).
                /// \param context         The compression context, shared by all inputs.
                /// \param max_batch_bytes The bytes to compress at once, 0 for the default of the codec. This also
                ///                        limits the device memory, which is about twice as large plus that of the
                ///                        codec.
                /// \param _filters        The filters to apply, the per-type defaults if not given.
                /// \param groups          The inputs that may be predicted from each other.
                /// \param tap             If set, a function to call with the uploaded chunks.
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

                /// \brief Compress rectangles of larger buffers, e.g. the tiles of a channel. See pitched_span.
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

                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (inputs[i].empty())
                        {
                            out[i] = compressor::empty_chunk(context, filters);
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
                    compressor::share_duplicates(out);
                    return out;
                }

                /// \brief Compress several buffers in device memory, e.g. the output of a renderer.
                ///
                /// This does not detect constant chunks as the overload for host memory does, so these are compressed
                /// like any other.
                ///
                /// \param inputs          The buffers to compress (device memory).
                /// \param context         The compression context, shared by all inputs.
                /// \param stream          If given, the inputs are read after the work already enqueued on this stream.
                ///                        The call still waits until the compression is done.
                /// \param max_batch_bytes The bytes to compress at once, 0 for the default of the codec.
                /// \param _filters        The filters to apply, the per-type defaults if not given.
                /// \param groups          The inputs that may be predicted from each other.
                ///
                /// \return One chunk per input, in input order.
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

                /// \brief Compress rectangles of larger buffers in device memory. See pitched_span.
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
                        cuda::stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    // These still point to device memory and must not be read on the host.
                    std::vector<pitched_span<const T>> views(inputs.begin(), inputs.end());
                    std::vector<compressed_chunk<T>> out(inputs.size());
                    std::vector<size_t> pending;
                    for (size_t i = 0; i < inputs.size(); ++i)
                    {
                        if (inputs[i].empty())
                        {
                            out[i] = compressor::empty_chunk(context, filters);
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
                    compressor::share_duplicates(out);
                    return out;
                }

                /// \brief Compress modified chunks, each of which may be predicted from an existing chunk.
                ///
                /// A chunk is only predicted if that makes it smaller. It then keeps the other chunk alive, so it can
                /// still be decompressed if that is replaced in its channel.
                ///
                /// \param inputs     The chunks to compress (host memory).
                /// \param candidates The chunks each input may be predicted from, which can be null.
                /// \param context    The compression context, shared by all inputs.
                ///
                /// \return One chunk per input, in input order.
                std::vector<compressed_chunk<T>> compress_batch_against(
                    std::span<const std::span<const T>> inputs,
                    std::span<const std::array<std::shared_ptr<const compressed_chunk<T>>, 2>> candidates,
                    nvcomp_context context) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    auto& predictor = cross::instance();
                    // Find the inputs that have a candidate. If there is only one it is tried twice.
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
                        if (!usable.empty() && !compressor::is_constant(inputs[i]))
                        {
                            tried.push_back(i);
                            use.push_back({usable.front(), usable.back()});
                        }
                    }
                    if (tried.empty())
                    {
                        return this->compress_batch(inputs, context);
                    }

                    // Place the inputs and candidates into one buffer.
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
                    // Every input forms a group with its two candidates.
                    std::vector<abi::channel_group> trials(tried.size());
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        trials[a].channels[0] = offsets[a];
                        trials[a].length = inputs[tried[a]].size_bytes();
                        for (size_t k = 0; k < use[a].size(); ++k)
                        {
                            auto [it, inserted] = candidate_offset.emplace(use[a][k], total);
                            if (inserted)
                            {
                                decode.push_back(use[a][k]);
                                total += use[a][k]->size() * sizeof(T);
                            }
                            trials[a].channels[k + 1] = it->second;
                        }
                    }
                    auto buffer = make_device_buffer_async<std::byte>(total);
                    // Another thread writes to the buffer, so wait until it is allocated.
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);

                    // Get the candidates from the cache and decompress the others on another thread during the upload.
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

                    // Predict the inputs for which the difference to a candidate is at least 1% smaller.
                    const prediction_layout layout{
                        context.row_stride,
                        sizeof(T),
                        compressor::domain_of(pipeline_variant::none)};
                    const auto costs = predictor.estimate(buffer.get(), trials, layout);
                    std::vector<int8_t> parents(tried.size() * 3, -1);
                    bool any = false;
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        // The differences of the input to the first and to the second candidate.
                        const auto& differences = costs[a].differences;
                        const int8_t p = differences[1] < differences[0] ? 2 : 1;
                        if (static_cast<double>(differences[p - 1]) < 0.99 * static_cast<double>(costs[a].channels[0]))
                        {
                            parents[a * 3] = p;
                            any = true;
                        }
                    }
                    if (any)
                    {
                        auto device_parents = cuda_device_buffer_async<int8_t>::from_host(parents);
                        predictor.forward(buffer.get(), trials, device_parents.get(), layout);
                    }

                    std::vector<compressed_chunk<T>> out(inputs.size());
                    std::vector<device_span<const T>> views;
                    for (size_t a = 0; a < tried.size(); ++a)
                    {
                        views.emplace_back(
                            reinterpret_cast<const T*>(buffer.get() + offsets[a]),
                            inputs[tried[a]].size());
                    }
                    auto chunks = this->compress_batch(std::span<const device_span<const T>>(views), context);

                    // Keep the candidates and the inputs others may be predicted from for the next call.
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

                /// \brief Decompress a single chunk into host memory.
                ///
                /// \param chunk  The chunk to decompress.
                /// \param output A buffer of the size of the chunk.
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

                /// \brief Decompress several chunks into host memory, e.g. all chunks of an image.
                ///
                /// This is a lot faster than decompressing them one by one.
                ///
                /// \param chunks         The chunks to decompress, which must have the codec of this compressor.
                /// \param outputs        A buffer of the size of the chunk for each chunk.
                /// \param outputs_zeroed Whether the outputs are filled with zeros, in which case chunks of zeros are
                ///                       skipped.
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

                /// \brief Decompress chunks into rectangles of larger buffers, e.g. the tiles of a channel. See
                /// pitched_span.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const pitched_span<T>> outputs,
                    const bool outputs_zeroed = false) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    cuda::detail::validate_outputs(chunks, outputs);
                    std::vector<size_t> pending;
                    std::vector<size_t> constant;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i]->constant_value)
                        {
                            if (!(outputs_zeroed && compressor::zero_bits(*chunks[i]->constant_value)))
                            {
                                constant.push_back(i);
                            }
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }

                    // Fill the constant chunks while the gpu decompresses the others.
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
                        // The task writes to the outputs, so it has to be done before they go out of scope.
                        fills.wait();
                        throw;
                    }
                    fills.get();
                }

                /// \brief Decompress several chunks into device memory.
                ///
                /// \param chunks  The chunks to decompress, which must have the codec of this compressor.
                /// \param outputs A buffer of the size of the chunk for each chunk.
                /// \param stream  If given, the work is enqueued on this stream and the call returns without waiting
                ///                for it. Blocks that fail to decompress are only reported without a stream.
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

                /// \brief Decompress chunks into rectangles of larger buffers in device memory. See pitched_span.
                void decompress_batch(
                    std::span<const compressed_chunk<T>* const> chunks,
                    std::span<const device_pitched_span<T>> outputs,
                    std::optional<cudaStream_t> stream = std::nullopt) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    cuda::detail::validate_outputs(chunks, outputs);
                    if (chunks.empty())
                    {
                        return;
                    }
                    device_guard guard(chunks.front()->context.gpu_device);
                    if (stream)
                    {
                        cuda::stream_wait_stream(cudaStreamPerThread, *stream);
                    }

                    // These still point to device memory and must not be accessed on the host.
                    std::vector<pitched_span<T>> views(outputs.begin(), outputs.end());
                    std::vector<size_t> pending;
                    std::vector<abi::reduce_segment> fills;
                    for (size_t i = 0; i < chunks.size(); ++i)
                    {
                        if (chunks[i]->constant_value)
                        {
                            fills.push_back(compressor::fill_segment(outputs[i], chunks[i]->constant_value.value()));
                        }
                        else if (!outputs[i].empty())
                        {
                            pending.push_back(i);
                        }
                    }
                    // The reduce plugin can fill all constant chunks at once.
                    if (reduce::instance().available())
                    {
                        reduce::instance().reduce4(fills, abi::reduce_kind::nearest, sizeof(T));
                    }
                    else
                    {
                        for (size_t i = 0; i < chunks.size(); ++i)
                        {
                            if (chunks[i]->constant_value)
                            {
                                compressor::fill_device(outputs[i], chunks[i]->constant_value.value());
                            }
                        }
                    }
                    this->decompress_groups(chunks, views, pending, cudaMemcpyDeviceToDevice, !stream.has_value());
                    if (stream)
                    {
                        cuda::stream_wait_stream(*stream, cudaStreamPerThread);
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

                /// \brief The bytes to compress at once for a given block size.
                ///
                /// The device memory most codecs need grows with the number of blocks, so this is small by default.
                [[nodiscard]] virtual size_t batch_bytes(size_t /*block_size*/) const noexcept
                {
                    return size_t{16} << 20;
                }

                /// \brief Whether all lanes share the temporary memory of the codec when compressing (see
                /// shared_scratch).
                ///
                /// Their calls to the codec cannot overlap then, so this is only useful if one of them already uses the
                /// whole gpu.
                [[nodiscard]] virtual bool shares_compression_scratch() const noexcept
                {
                    return false;
                }

                /// \brief Limit `block_size` to what the codec allows and round it down to a multiple of the size of T.
                [[nodiscard]] size_t fit_block_size(size_t block_size) const noexcept
                {
                    auto fitted = std::min(block_size, this->max_block_size());
                    fitted -= fitted % sizeof(T);
                    return fitted;
                }

            private:
                // ##########################################################################
                // The calls to the codec, implemented by the derived class
                // ##########################################################################

                /// \brief The scratch memory needed to compress `num_blocks` blocks of `block_size` bytes, in bytes.
                [[nodiscard]] virtual size_t compress_scratch_bytes(
                    size_t num_blocks,
                    size_t block_size,
                    const compression_options& options) const = 0;

                /// \brief The scratch memory needed to decompress `num_blocks` blocks of `block_size` bytes, in bytes.
                [[nodiscard]] virtual size_t decompress_scratch_bytes(
                    size_t num_blocks,
                    size_t block_size,
                    const decompression_options& options) const = 0;

                /// \brief The largest size a block of `block_size` bytes may compress to.
                [[nodiscard]] virtual size_t max_compressed_bytes(size_t block_size, const compression_options& options)
                    const = 0;

                /// \brief Enqueue the compression of a batch of blocks on the stream of the calling thread.
                virtual void compress_blocks(const nvcomp_compress_batch& batch, const compression_options& options)
                    const = 0;

                /// \brief Enqueue the decompression of a batch of blocks on the stream of the calling thread.
                virtual void decompress_blocks(
                    const nvcomp_decompress_batch& batch,
                    const decompression_options& options) const = 0;

                // ##########################################################################
                // Shared by all codecs
                // ##########################################################################

                /// \brief Throw a std::runtime_error listing the blocks that failed, if any.
                ///
                /// \param statuses The status of each block, on the host.
                static void validate_block_statuses(std::span<const nvcompStatus_t> statuses)
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    size_t failed = 0;
                    std::string messages;
                    for (size_t i = 0; i < statuses.size(); ++i)
                    {
                        if (statuses[i] != nvcompStatus_t::nvcompSuccess)
                        {
                            ++failed;
                            messages += std::format(
                                "\nblock {} failed with nvcomp status: '{}'",
                                i,
                                cuda::detail::to_string(statuses[i]));
                        }
                    }

                    if (failed != 0)
                    {
                        throw std::runtime_error(
                            std::format(
                                "compression/decompression failed for {} out of {} blocks:{}",
                                failed,
                                statuses.size(),
                                messages));
                    }
                }

                /// \brief Let chunks with the same compressed data share one buffer, e.g. those of repeated layers.
                ///
                /// The data is only downloaded and compared if all block sizes are the same. This skips chunks that are
                /// predicted from others and the chunks they are predicted from, as these are identified by their
                /// buffer when decompressing.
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
                            { return chunks[i].filters == chunks[j].filters && bytes_of(i) == bytes_of(j); });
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

                /// \brief Compress the inputs `pending` in batches of at most `max_batch_bytes`.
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
                    // Chunks that are predicted from each other have to be in the same batch. Place them next to each
                    // other and mark all but the last one so that they are not split.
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
                    // Either one for each lane or only the first one for all of them.
                    std::array<shared_scratch, s_max_lanes> scratch;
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

                /// \brief Decompress the chunks `pending` in batches of `gpu_settings::decompress_batch_bytes`.
                ///
                /// \param validate Whether to wait for the result and check it. If this is not set, all work is
                ///                 enqueued on the stream of the calling thread.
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
                        std::array<shared_scratch, s_max_lanes> scratch;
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

                    // Chunks need those they are predicted from to be in the same batch, so add any that were not
                    // requested. A chunk is identified by its compressed data, so none is decompressed twice.
                    std::vector<const compressed_chunk<T>*> all(chunks.begin(), chunks.end());
                    std::vector<pitched_span<T>> all_outputs(outputs.begin(), outputs.end());
                    std::vector<char> scratch(all.size(), 0);
                    std::unordered_map<const void*, size_t> index_of;
                    std::vector<size_t> entries = pending;
                    for (const size_t i : pending)
                    {
                        index_of.emplace(all[i]->compressed_data.get(), i);
                    }
                    // Find the chunks that are connected (a family) with a union-find.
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
                                // This has no output, only its size is used.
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
                    // Place the chunks of a family next to each other and mark all but the last one so that they are
                    // not split.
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
                    std::array<shared_scratch, s_max_lanes> shared;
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

                /// \brief Whether all elements of `data` are the same bit by bit.
                static bool is_constant(std::span<const T> data)
                {
                    // Compare every element with the next one, which is a single memcmp.
                    return data.size() < 2 ||
                           std::memcmp(data.data(), data.data() + 1, (data.size() - 1) * sizeof(T)) == 0;
                }

                /// \brief Whether all elements of the rectangle are the same bit by bit.
                static bool is_constant(const pitched_span<const T>& data)
                {
                    for (size_t row = 0; row < data.rows; ++row)
                    {
                        const T* line = data.data + row * data.pitch;
                        if (std::memcmp(line, data.data, sizeof(T)) != 0 ||
                            !compressor::is_constant(std::span<const T>(line, data.row_elems)))
                        {
                            return false;
                        }
                    }
                    return true;
                }

                /// \brief Whether every byte of `value` is zero, which is not the case for -0.0.
                static bool zero_bits(const T& value)
                {
                    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
                    return std::all_of(bytes, bytes + sizeof(T), [](const unsigned char b) { return b == 0; });
                }

                /// \brief A segment for the reduce plugin that fills a rectangle with `value`, see
                /// abi::reduce_segment::src.
                static abi::reduce_segment fill_segment(const pitched_span<T>& dst, const T& value)
                {
                    abi::reduce_segment segment;
                    std::memcpy(&segment.src_pitch, &value, sizeof(T));
                    segment.dst = dst.data;
                    segment.dst_pitch = dst.pitch;
                    segment.width = static_cast<uint32_t>(dst.row_elems);
                    segment.height = static_cast<uint32_t>(dst.rows);
                    return segment;
                }

                /// \brief Fill a rectangle in device memory with `value`.
                static void fill_device(const pitched_span<T>& dst, const T& value)
                {
                    // Fill the first row and double the rows with every copy.
                    compressor::fill_device(dst.data, dst.row_elems, value);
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

                /// \brief Copy a rectangle in device memory to a chunk and fill its padding by repeating the last
                /// column and row.
                static void copy_pitched_device(std::byte* dst, const pitched_span<const T>& in)
                {
                    auto& api = cuda_api::instance();
                    constexpr size_t elem_bytes = sizeof(T);
                    const size_t row_bytes = in.width * elem_bytes;
                    api.memcpy_2d_async(
                        dst,
                        row_bytes,
                        in.data,
                        in.pitch * elem_bytes,
                        in.row_elems * elem_bytes,
                        in.rows,
                        cudaMemcpyDeviceToDevice);
                    // Double the padding with every copy.
                    for (size_t filled = 1; in.row_elems - 1 + filled < in.width; filled *= 2)
                    {
                        const size_t n = std::min(filled, in.width - (in.row_elems - 1 + filled));
                        api.memcpy_2d_async(
                            dst + (in.row_elems - 1 + filled) * elem_bytes,
                            row_bytes,
                            dst + (in.row_elems - 1) * elem_bytes,
                            row_bytes,
                            n * elem_bytes,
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

                /// \brief Fill `count` elements in device memory with `value`.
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

                /// \brief Compress the inputs `indices` at once and write the chunks to the same indices of `out`.
                ///
                /// The caller has to hold the mutex of the lane, see detail::run_lanes.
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
                    device_guard guard(context.gpu_device);

                    // Only store the value of constant inputs and choose the variant of all others. This is not
                    // possible for inputs in device memory.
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
                                constant[g] = compressor::is_constant(inputs[indices[g]]);
                                if (sample && !constant[g])
                                {
                                    sampled[g] = compressor::sample_variant(inputs[indices[g]], pipelines);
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

                    // Place all inputs into one buffer. The offsets are aligned as nvcomp needs that for its blocks.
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

                    // Page-locked inputs can be uploaded directly. All others are copied to page-locked memory first,
                    // which also cuts out the rectangles.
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
                                compressor::layout_of(data)};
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
                                compressor::copy_pitched_device(device_uncompressed.get() + offsets[g], data);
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
                        // The filters overwrite the uploaded chunks, so this has to come first.
                        std::vector<const std::byte*> uploaded(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            uploaded[g] = device_uncompressed.get() + offsets[g];
                        }
                        tap(indices, uploaded);
                    }

                    // Predict the channels of a group from each other if none of its chunks is constant. The gpu
                    // chooses which of them to predict. Their differences depend on the first filter, so all chunks of
                    // a group need the same variant.
                    //
                    // The indices into `groups`, their description for the plugin, the parents of their three chunks
                    // and their variant.
                    std::vector<size_t> cross_groups;
                    std::vector<abi::channel_group> cross_table;
                    std::vector<int8_t> cross_parents;
                    std::vector<pipeline_variant> cross_variant;
                    cuda_device_buffer_async<int8_t> device_parents;

                    // The same for the prediction of a layer from the beauty, which is done before that.
                    std::vector<size_t> layer_groups;
                    std::vector<abi::layer_group> layer_table;
                    std::vector<int8_t> layer_flags;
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
                            auto& cross_entry = cross_table.emplace_back();
                            cross_entry.length = bytes;
                            for (size_t c = 0; c < members.size(); ++c)
                            {
                                cross_entry.channels[c] = offsets[where[members[c]]];
                            }
                            // By default at most one other chunk is needed to decompress one.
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
                                    auto& layer_entry = layer_table.emplace_back();
                                    layer_entry.length = bytes;
                                    for (size_t c = 0; c < members.size(); ++c)
                                    {
                                        layer_entry.channels[c] = offsets[where[members[c]]];
                                        layer_entry.beauty[c] = offsets[where[beauty[c]]];
                                    }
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
                                prediction_layout{
                                    context.row_stride,
                                    sizeof(T),
                                    compressor::domain_of(pipeline_variant::none)});
                        }
                        if (!cross_groups.empty())
                        {
                            // Sort the groups by their variant as these are predicted together.
                            std::vector<size_t> by_key(cross_groups.size());
                            std::iota(by_key.begin(), by_key.end(), size_t{0});
                            std::ranges::stable_sort(by_key, {}, [&](const size_t a) { return cross_variant[a]; });
                            const auto old_groups = std::exchange(cross_groups, {});
                            const auto old_table = std::exchange(cross_table, {});
                            const auto old_parents = std::exchange(cross_parents, {});
                            for (const size_t a : by_key)
                            {
                                cross_groups.push_back(old_groups[a]);
                                cross_table.push_back(old_table[a]);
                                cross_parents.insert(
                                    cross_parents.end(),
                                    old_parents.begin() + a * 3,
                                    old_parents.begin() + a * 3 + 3);
                            }
                            device_parents = cuda_device_buffer_async<int8_t>::from_host(cross_parents);
                            const std::span<const abi::channel_group> table(cross_table);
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
                                    table.subspan(start, end - start),
                                    device_parents.get() + start * 3,
                                    prediction_layout{context.row_stride, sizeof(T), compressor::domain_of(variant)});
                                start = end;
                            }
                        }
                    }

                    // Filter all inputs at once.
                    std::byte* source = device_uncompressed.get();
                    std::vector<size_t> lengths(indices.size());
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        lengths[g] = inputs[indices[g]].size_bytes();
                    }
                    const auto pipeline_of = [&](const size_t g) -> const std::vector<gpu_filter>&
                    { return *pipelines[static_cast<size_t>(variants[g])]; };
                    std::optional<segment_table> table;
                    cuda_device_buffer_async<abi::predictor> device_modes;
                    std::vector<abi::predictor> modes(indices.size(), abi::predictor::med);
                    if (!filters.empty())
                    {
                        table.emplace(offsets, lengths);
                        if (this->chooses_predictor(filters))
                        {
                            device_modes = make_device_buffer_async<abi::predictor>(indices.size());
                        }
                        std::vector<const std::vector<gpu_filter>*> per_input(indices.size());
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            per_input[g] = &pipeline_of(g);
                        }
                        source = cuda::apply_forward_pipelines<T>(
                            per_input,
                            device_uncompressed.get(),
                            device_filtered.get(),
                            *table,
                            context.row_stride,
                            device_modes.get());
                    }

                    // Split every input into blocks.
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

                    const size_t max_compressed = this->max_compressed_bytes(context.block_size, context.comp_options);
                    auto temp_compressed = make_device_buffer_async<std::byte>(total_blocks * max_compressed);
                    std::vector<void*> host_compressed_ptrs(total_blocks);
                    for (size_t k = 0; k < total_blocks; ++k)
                    {
                        host_compressed_ptrs[k] = temp_compressed.get() + k * max_compressed;
                    }

                    auto device_block_ptrs = cuda_device_buffer_async<void*>::from_host(host_block_ptrs);
                    auto device_block_bytes = cuda_device_buffer_async<size_t>::from_host(host_block_bytes);

                    // planepack makes the data smaller, so it sets the pointers and sizes of the blocks on the device.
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

                    // Free the buffer that does not hold the result before allocating those for nvcomp. This happens in
                    // the order of the stream, so after the filters are done.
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
                        this->compress_scratch_bytes(total_blocks, context.block_size, context.comp_options),
                        [&](cuda_device_buffer_async<std::byte>& scratch)
                        {
                            this->compress_blocks(
                                nvcomp_compress_batch{
                                    .num_blocks = total_blocks,
                                    .block_size = context.block_size,
                                    .uncompressed_ptrs = device_block_ptrs.get(),
                                    .uncompressed_sizes = device_block_bytes.get(),
                                    .scratch = scratch.get_raw(),
                                    .scratch_bytes = scratch.bytes(),
                                    .compressed_ptrs = device_compressed_ptrs.get(),
                                    .compressed_sizes = device_compressed_bytes.get(),
                                    .statuses = device_statuses.get(),
                                },
                                context.comp_options);
                        });
                    // Free the input as well before allocating the compressed chunks.
                    device_uncompressed = {};
                    device_filtered = {};

                    std::vector<size_t> host_compressed_bytes(total_blocks);
                    std::vector<nvcompStatus_t> host_statuses(total_blocks);
                    device_compressed_bytes.to_host(host_compressed_bytes);
                    device_statuses.to_host(host_statuses);
                    if (!cross_groups.empty())
                    {
                        device_parents.to_host(cross_parents);
                    }
                    if (packed)
                    {
                        device_block_bytes.to_host(host_block_bytes);
                    }
                    if (!layer_groups.empty())
                    {
                        device_layer_flags.to_host(layer_flags);
                    }
                    if (device_modes.get() != nullptr)
                    {
                        device_modes.to_host(modes);
                    }
                    cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                    compressor::validate_block_statuses(host_statuses);

                    // Copy the blocks of each input to a buffer of the right size.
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
                            cuda::chosen_pipeline(pipeline_of(g), context.row_stride, modes[g]),
                            std::nullopt,
                            shrunk ? lengths[g] : 0);
                        block += num_blocks;
                    }
                    gather::instance().copy(copy_dsts, copy_srcs, copy_sizes);

                    // Set the parents of the predicted chunks, beginning with those that others are predicted from.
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
                    // The references to the beauty are set last. A parent does not need one as the prediction between
                    // the channels is reverted first.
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

                /// \brief Decompress the chunks `indices` at once and write them to the same indices of `outputs`.
                ///
                /// The caller has to hold the mutex of the lane, see detail::run_lanes.
                ///
                /// \param scratch_outputs Whether a chunk has no output and is only needed for others, may be empty.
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
                    { return a.context.row_stride == b.context.row_stride && a.filters == b.filters; };
                    // Sort the chunks by their pipeline, as those with the same one are filtered together. The ones
                    // without an output are last so that they are not downloaded.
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
                    // Chunks that are in the cache do not have to be decompressed and come after the others. The cache
                    // cannot be used without waiting for the result.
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

                    // Place all outputs into one buffer.
                    constexpr size_t alignment = 256;
                    std::vector<size_t> offsets(indices.size());
                    size_t total_bytes = 0;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        offsets[g] = total_bytes;
                        total_bytes += (outputs[indices[g]].size_bytes() + alignment - 1) / alignment * alignment;
                    }
                    auto device_output = make_device_buffer_async<std::byte>(total_bytes);

                    // Collect the blocks of all chunks.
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
                    if (total_blocks != 0)
                    {
                        auto device_compressed_ptrs =
                            cuda_device_buffer_async<const void*>::from_host(host_compressed_ptrs);
                        auto device_compressed_bytes =
                            cuda_device_buffer_async<size_t>::from_host(host_compressed_bytes);
                        auto device_uncompressed_ptrs =
                            cuda_device_buffer_async<void*>::from_host(host_uncompressed_ptrs);
                        auto device_uncompressed_bytes =
                            cuda_device_buffer_async<size_t>::from_host(host_uncompressed_bytes);
                        auto device_decompressed_bytes = make_device_buffer_async<size_t>(total_blocks);
                        device_statuses = make_device_buffer_async<nvcompStatus_t>(total_blocks);
                        shared.use(
                            this->decompress_scratch_bytes(total_blocks, max_block_size, context.decomp_options),
                            [&](cuda_device_buffer_async<std::byte>& scratch)
                            {
                                this->decompress_blocks(
                                    nvcomp_decompress_batch{
                                        .num_blocks = total_blocks,
                                        .compressed_ptrs = device_compressed_ptrs.get(),
                                        .compressed_sizes = device_compressed_bytes.get(),
                                        .scratch = scratch.get_raw(),
                                        .scratch_bytes = scratch.bytes(),
                                        .uncompressed_ptrs = device_uncompressed_ptrs.get(),
                                        .uncompressed_sizes = device_uncompressed_bytes.get(),
                                        .decompressed_sizes = device_decompressed_bytes.get(),
                                        .statuses = device_statuses.get(),
                                    },
                                    context.decomp_options);
                            });
                    }

                    // Revert the filters for each run of chunks with the same pipeline. The result can be in either
                    // buffer.
                    cuda_device_buffer_async<std::byte> device_unfiltered;
                    if (any_filters)
                    {
                        device_unfiltered = make_device_buffer_async<std::byte>(total_bytes);
                    }
                    std::vector<std::byte*> results(indices.size());
                    std::byte* last_base = device_output.get();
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
                        std::byte* base = device_output.get();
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
                            base = cuda::apply_backward_pipeline<T>(
                                chunk.filters,
                                source,
                                target,
                                table,
                                chunk.context.row_stride);
                        }
                        for (size_t h = g; h < end; ++h)
                        {
                            results[h] = base + offsets[h];
                        }
                        last_base = base;
                        g = end;
                    }
                    // Copy the chunks from the cache and add those that were decompressed for others to it.
                    std::vector<std::pair<size_t, parent_cache::buffer>> to_keep;
                    const size_t budget = get_gpu_settings().parent_cache_bytes;
                    for (size_t g = 0; g < indices.size(); ++g)
                    {
                        const size_t bytes = outputs[indices[g]].size_bytes();
                        if (kept[g])
                        {
                            results[g] = last_base + offsets[g];
                            cuda_api::instance()
                                .memcpy_async(results[g], kept[g]->get(), bytes, cudaMemcpyDeviceToDevice);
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

                    // Revert the prediction between the channels, beginning with the chunks that others are predicted
                    // from.
                    if (!scratch_outputs.empty())
                    {
                        std::unordered_map<const void*, size_t> position;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            position.emplace(chunks[indices[g]]->compressed_data.get(), g);
                        }
                        // The predicted chunks for each depth and variant.
                        std::array<std::vector<abi::chunk_link>, 2 * s_variant_count> links;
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
                                    "A chunk can depend on at most two others to be decompressed.");
                            }
                            const size_t p = position.at(chunk->parent->compressed_data.get());
                            links[depth * s_variant_count + static_cast<size_t>(compressor::variant_of(chunk->filters))]
                                .push_back({results[g], results[p], outputs[indices[g]].size_bytes()});
                        }
                        for (size_t level = 0; level < links.size(); ++level)
                        {
                            cross::instance().backward(
                                links[level],
                                sizeof(T),
                                compressor::domain_of(static_cast<pipeline_variant>(level % s_variant_count)));
                        }

                        // Then revert the prediction from the beauty, which is the same operation.
                        std::vector<abi::chunk_link> layer_links;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto* chunk = chunks[indices[g]];
                            if (chunk->reference)
                            {
                                layer_links.push_back(
                                    {results[g],
                                     results[position.at(chunk->reference->compressed_data.get())],
                                     outputs[indices[g]].size_bytes()});
                            }
                        }
                        cross::instance().backward(
                            layer_links,
                            sizeof(T),
                            compressor::domain_of(pipeline_variant::none));
                    }

                    // Page-locked outputs can be written directly. All others are downloaded to page-locked memory
                    // first, which needs all results to be in the same buffer.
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
                        size_t download_bytes = 0;
                        for (size_t g = 0; g < indices.size(); ++g)
                        {
                            const auto output = outputs[indices[g]];
                            if (!is_scratch(g))
                            {
                                pieces.push_back(
                                    {offsets[g],
                                     reinterpret_cast<std::byte*>(output.data),
                                     output.size_bytes(),
                                     compressor::layout_of(output)});
                                download_bytes = offsets[g] + output.size_bytes();
                            }
                        }
                        pinned_staging::for_lane(context.gpu_device, lane)
                            .download(result_base, download_bytes, pieces, cudaStreamPerThread);
                    }
                    else
                    {
                        // Rectangles in device memory are all copied at once.
                        std::vector<abi::copy_rectangle> rects;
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
                            rects.push_back(
                                abi::copy_rectangle{
                                    .dst = reinterpret_cast<std::byte*>(output.data),
                                    .src = results[g],
                                    .dst_pitch = output.pitch * sizeof(T),
                                    .src_pitch = output.width * sizeof(T),
                                    .row_bytes = output.row_elems * sizeof(T),
                                    .rows = output.rows,
                                });
                        }
                        gather::instance().copy_2d(rects);
                    }

                    // It is safe to return without waiting as the buffers are freed in the order of the stream.
                    if (validate)
                    {
                        std::vector<nvcompStatus_t> host_statuses(total_blocks);
                        if (total_blocks != 0)
                        {
                            device_statuses.to_host(host_statuses);
                        }
                        cuda_api::instance().stream_synchronize(cudaStreamPerThread);
                        compressor::validate_block_statuses(host_statuses);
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

                /// \brief The rows of a chunk for copying it, empty if it is contiguous.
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

                /// \brief The size of each block when splitting `num_bytes` into blocks of `block_size` bytes.
                ///
                /// All of them are the same except for the last one, which holds the rest.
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
