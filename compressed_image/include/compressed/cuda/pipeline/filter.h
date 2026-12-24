/*
Runs the filter pipelines on the device.

This header file includes the following:

segment_table
    The chunks of a batch buffer. A filter processes all of them in one launch.

apply_forward_pipelines, apply_backward_pipeline
    Run all stages except planepack before the compression and after the decompression.

pack_forward, unpack_backward
    Run planepack, which changes the length of the chunks and therefore is not a stage like the others.

chosen_pipeline
    The filters a chunk was processed with if the device chose its predictor.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compressed/cuda/hooks/cuda_hook.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/filters.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/logger.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The chunks of a batch buffer, on the host and on the device.
        ///
        /// Every filter treats a segment like a buffer of its own. The segments have to cover the buffer from the first
        /// to the last one except for padding between them, which the filters may overwrite.
        class segment_table
        {
        public:
            /// \brief Upload the table on the stream of the calling thread.
            ///
            /// \param offsets The byte offset of each segment in ascending order.
            /// \param lengths The length of each segment in bytes.
            segment_table(std::vector<size_t> offsets, std::vector<size_t> lengths)
                : m_base(offsets.empty() ? 0 : offsets.front())
                , m_lengths(std::move(lengths))
            {
                for (size_t i = 0; i < offsets.size(); ++i)
                {
                    offsets[i] -= m_base;
                    m_max_length = std::max(m_max_length, m_lengths[i]);
                    m_span = std::max(m_span, offsets[i] + m_lengths[i]);
                }
                m_device_offsets = cuda_device_buffer_async<size_t>::from_host(offsets);
                m_device_lengths = cuda_device_buffer_async<size_t>::from_host(m_lengths);
            }

            /// \brief The number of segments.
            [[nodiscard]] size_t size() const noexcept
            {
                return m_lengths.size();
            }

            /// \brief The byte offset of the first segment, which the offsets of `device` are relative to.
            [[nodiscard]] size_t base() const noexcept
            {
                return m_base;
            }

            /// \brief The length of each segment in bytes.
            [[nodiscard]] const std::vector<size_t>& lengths() const noexcept
            {
                return m_lengths;
            }

            /// \brief The table to pass to a filter together with the buffers from `base` on.
            [[nodiscard]] abi::device_segments device() const noexcept
            {
                return {
                    .offsets = m_device_offsets.get(),
                    .lengths = m_device_lengths.get(),
                    .count = this->size(),
                    .max_length = m_max_length,
                    .span = m_span,
                };
            }

        private:
            size_t m_base = 0;
            std::vector<size_t> m_lengths;
            cuda_device_buffer_async<size_t> m_device_offsets;
            cuda_device_buffer_async<size_t> m_device_lengths;
            size_t m_max_length = 0;
            size_t m_span = 0;
        };


        namespace detail
        {
            enum class direction
            {
                forward,
                backward,
            };

            /// \brief What all stages of a pipeline have in common.
            struct pipeline_context
            {
                const segment_table& segments;
                /// The size of an element in bytes.
                size_t typesize;
                /// The row width in elements, 0 if it is unknown.
                size_t row_stride;
                cudaStream_t stream;

                /// \brief The arguments of a filter processing all segments.
                [[nodiscard]] abi::filter_batch batch(const std::byte* input, std::byte* output) const noexcept
                {
                    return {
                        .input = input + segments.base(),
                        .output = output + segments.base(),
                        .segments = segments.device(),
                        .typesize = typesize,
                        .row_stride = row_stride,
                        .stream = stream,
                    };
                }
            };

            /// \brief The two buffers a pipeline alternates between.
            struct buffer_pair
            {
                /// The buffer holding the data.
                std::byte* current;
                /// The buffer the next stage writes to.
                std::byte* other;

                void swap() noexcept
                {
                    std::swap(current, other);
                }
            };

            /// \brief Whether `filter` would not change a segment of `length` bytes.
            [[nodiscard]] inline bool is_identity(
                const gpu_filter& filter,
                const size_t length,
                const pipeline_context& context)
            {
                switch (filter.type)
                {
                case cuda::enums::filter::hilbert:
                    // A curve through less than two rows is the row itself.
                    return context.row_stride == 0 || length / context.typesize / context.row_stride < 2;
                case cuda::enums::filter::med:
                case cuda::enums::filter::med2:
                    return context.row_stride == 0;
                default:
                    return false;
                }
            }

            /// \brief Whether the pipeline runs `filter`, false if it changes nothing or if it is planepack.
            [[nodiscard]] inline bool is_stage(const gpu_filter& filter, const pipeline_context& context)
            {
                return filter.type != cuda::enums::filter::planepack &&
                       !std::ranges::all_of(
                           context.segments.lengths(),
                           [&](const size_t length) { return is_identity(filter, length, context); });
            }

            /// \brief Run one filter over all segments.
            ///
            /// \return False if the plugin of the filter is not loaded, which is logged. `output` is not written then.
            ///
            /// \throws std::invalid_argument if a segment is not a whole number of elements.
            [[nodiscard]] inline bool apply_filter(
                const gpu_filter& filter,
                const direction _direction,
                const std::byte* input,
                std::byte* output,
                const pipeline_context& context)
            {
                if (std::ranges::any_of(
                        context.segments.lengths(),
                        [&](const size_t length) { return length % context.typesize != 0; }))
                {
                    throw std::invalid_argument(
                        std::format(
                            "The {} filter got a chunk that is not a whole number of {}-byte elements.",
                            cuda::enums::to_string(filter.type),
                            context.typesize));
                }

                return with_plugin(
                    filter,
                    [&](const auto& plugin)
                    {
                        if (!plugin.available())
                        {
                            NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                                std::format(
                                    "CUDA {} filter unavailable, likely because of a missing shared library. Skipping "
                                    "this filter{}.",
                                    cuda::enums::to_string(filter.type),
                                    _direction == direction::forward ? "" : " in backward pipeline"));
                            return false;
                        }

                        if (_direction == direction::forward)
                        {
                            plugin.forward(context.batch(input, output));
                        }
                        else
                        {
                            plugin.backward(context.batch(input, output));
                        }
                        return true;
                    });
            }

            /// \brief Run one filter forward over the segments from `first` up to `last`.
            ///
            /// \param lengths Replaces the lengths of all segments of the table if it is not a nullptr.
            ///
            /// \throws std::runtime_error if the plugin of the filter is not loaded.
            inline void apply_filter_to_slice(
                const gpu_filter& filter,
                const std::byte* input,
                std::byte* output,
                const pipeline_context& context,
                const size_t first,
                const size_t last,
                const size_t* lengths = nullptr)
            {
                auto batch = context.batch(input, output);
                batch.segments.offsets += first;
                batch.segments.lengths = (lengths ? lengths : batch.segments.lengths) + first;
                batch.segments.count = last - first;

                const bool available = with_plugin(
                    filter,
                    [&](const auto& plugin)
                    {
                        if (plugin.available())
                        {
                            plugin.forward(batch);
                        }
                        return plugin.available();
                    });
                if (!available)
                {
                    throw std::runtime_error(
                        std::format(
                            "The {} filter is not available but its chunks cannot be compressed without it.",
                            cuda::enums::to_string(filter.type)));
                }
            }

            /// \brief Call `fn(filter, first, last)` for every run of segments that have the same filter at `stage`.
            template<typename Fn>
            void for_each_run(std::span<const std::vector<gpu_filter>* const> pipelines, const size_t stage, Fn&& fn)
            {
                for (size_t first = 0; first < pipelines.size();)
                {
                    const gpu_filter filter = (*pipelines[first])[stage];
                    size_t last = first + 1;
                    while (last < pipelines.size() && (*pipelines[last])[stage] == filter)
                    {
                        ++last;
                    }
                    fn(filter, first, last);
                    first = last;
                }
            }
        } // namespace detail


        // ##########################################################################
        // Choice of the predictor
        // ##########################################################################

        /// \brief The position of the `med` in a pipeline whose predictor the device can choose for every chunk.
        ///
        /// \return Nullopt if there is no `med` followed by a sign fold, if the row width is unknown or if the plugin
        ///         is not loaded.
        [[nodiscard]] inline std::optional<size_t> predictor_choice_at(
            const std::vector<gpu_filter>& filters,
            const size_t row_stride)
        {
            if (row_stride == 0 || !cuda::filter::med_select::instance().available())
            {
                return std::nullopt;
            }

            const auto is_choice = [](const gpu_filter& filter, const gpu_filter& next)
            {
                return filter.type == cuda::enums::filter::med &&
                       (next.type == cuda::enums::filter::zigzag || next.type == cuda::enums::filter::signmag);
            };
            const auto it = std::ranges::adjacent_find(filters, is_choice);
            if (it == filters.end())
            {
                return std::nullopt;
            }
            return static_cast<size_t>(std::distance(filters.begin(), it));
        }

        /// \brief The filters a chunk was processed with after the device chose its predictor.
        [[nodiscard]] inline std::vector<gpu_filter> chosen_pipeline(
            std::vector<gpu_filter> filters,
            const size_t row_stride,
            const abi::predictor predictor)
        {
            const auto position = predictor_choice_at(filters, row_stride);
            if (!position || predictor == abi::predictor::med)
            {
                return filters;
            }

            const auto med = filters.begin() + static_cast<std::ptrdiff_t>(*position);
            if (predictor == abi::predictor::none)
            {
                // Without a prediction there are no signs to fold either.
                filters.erase(med, med + 2);
            }
            else
            {
                med->type = cuda::enums::filter::med2;
            }
            return filters;
        }


        // ##########################################################################
        // The pipelines
        // ##########################################################################

        /// \brief Run the forward pipeline of every chunk of a batch.
        ///
        /// Stages that all chunks have in common are a single launch.
        ///
        /// \param pipelines  The filters of each segment. They may only differ in filters that process the elements
        ///                   independently of each other.
        /// \param input      The buffer holding the segments, which is overwritten.
        /// \param output     A second buffer of the same size.
        /// \param segments   The chunks.
        /// \param row_stride The row width in elements, 0 if it is unknown.
        /// \param predictors One entry per segment in device memory to have the device choose the predictor of each
        ///                   chunk (see chosen_pipeline). A nullptr runs the filters as they are.
        /// \param stream     The stream to enqueue the work on.
        ///
        /// \tparam T The element type of the chunks.
        ///
        /// \return The buffer holding the filtered segments, either `input` or `output`.
        ///
        /// \throws std::invalid_argument if the pipelines have different lengths.
        template<typename T>
        [[nodiscard]] std::byte* apply_forward_pipelines(
            std::span<const std::vector<gpu_filter>* const> pipelines,
            std::byte* input,
            std::byte* output,
            const segment_table& segments,
            const size_t row_stride,
            abi::predictor* predictors,
            const cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto& front = *pipelines.front();
            if (!std::ranges::all_of(pipelines, [&](const auto* pipeline) { return pipeline->size() == front.size(); }))
            {
                throw std::invalid_argument("The pipelines of a batch may only differ in single stages.");
            }

            const auto choice_at = predictors ? predictor_choice_at(front, row_stride) : std::nullopt;
            if (predictors && !choice_at)
            {
                cuda_api::instance().memset_async(
                    predictors,
                    static_cast<int>(abi::predictor::med),
                    segments.size() * sizeof(abi::predictor),
                    stream);
            }

            const cuda::detail::pipeline_context context{segments, sizeof(T), row_stride, stream};
            cuda::detail::buffer_pair buffers{input, output};
            for (size_t stage = 0; stage < front.size(); ++stage)
            {
                if (stage == choice_at)
                {
                    auto sums = make_device_buffer_async<unsigned long long>(segments.size() * 3, stream);
                    auto fold_lengths = make_device_buffer_async<size_t>(segments.size(), stream);
                    cuda::filter::med_select::instance().forward(
                        context.batch(buffers.current, buffers.other),
                        abi::predictor_choice{
                            .sums = sums.get(),
                            .modes = predictors,
                            .fold_lengths = fold_lengths.get(),
                        });

                    // The sign folds move the predicted segments back, the others never left the buffer.
                    ++stage;
                    cuda::detail::for_each_run(
                        pipelines,
                        stage,
                        [&](const gpu_filter& fold, const size_t first, const size_t last)
                        {
                            cuda::detail::apply_filter_to_slice(
                                fold,
                                buffers.other,
                                buffers.current,
                                context,
                                first,
                                last,
                                fold_lengths.get());
                        });
                    continue;
                }

                const gpu_filter filter = front[stage];
                const bool shared =
                    std::ranges::all_of(pipelines, [&](const auto* pipeline) { return (*pipeline)[stage] == filter; });
                if (!shared)
                {
                    cuda::detail::for_each_run(
                        pipelines,
                        stage,
                        [&](const gpu_filter& run_filter, const size_t first, const size_t last)
                        {
                            cuda::detail::apply_filter_to_slice(
                                run_filter,
                                buffers.current,
                                buffers.other,
                                context,
                                first,
                                last);
                        });
                    buffers.swap();
                }
                else if (
                    cuda::detail::is_stage(filter, context) && cuda::detail::apply_filter(
                                                                   filter,
                                                                   cuda::detail::direction::forward,
                                                                   buffers.current,
                                                                   buffers.other,
                                                                   context))
                {
                    buffers.swap();
                }
            }
            return buffers.current;
        }


        /// \brief Undo the pipeline of chunks that were all processed with the same filters.
        ///
        /// \param filters    The filters in the order they were applied in.
        /// \param input      The buffer holding the segments, which is overwritten.
        /// \param output     A second buffer of the same size.
        /// \param segments   The chunks.
        /// \param row_stride The row width in elements, 0 if it is unknown.
        /// \param stream     The stream to enqueue the work on.
        ///
        /// \tparam T The element type of the chunks.
        ///
        /// \return The buffer holding the restored segments, either `input` or `output`.
        template<typename T>
        [[nodiscard]] std::byte* apply_backward_pipeline(
            const std::vector<gpu_filter>& filters,
            std::byte* input,
            std::byte* output,
            const segment_table& segments,
            const size_t row_stride = 0,
            const cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const cuda::detail::pipeline_context context{segments, sizeof(T), row_stride, stream};
            cuda::detail::buffer_pair buffers{input, output};
            for (auto it = filters.rbegin(); it != filters.rend(); ++it)
            {
                if (cuda::detail::is_stage(*it, context) && cuda::detail::apply_filter(
                                                                *it,
                                                                cuda::detail::direction::backward,
                                                                buffers.current,
                                                                buffers.other,
                                                                context))
                {
                    buffers.swap();
                }
            }
            return buffers.current;
        }


        // ##########################################################################
        // planepack
        // ##########################################################################

        /// \brief Whether the last filter is planepack.
        ///
        /// \throws std::invalid_argument if planepack is any other filter.
        [[nodiscard]] inline bool ends_in_planepack(const std::vector<gpu_filter>& filters)
        {
            const auto it = std::ranges::find(filters, cuda::enums::filter::planepack, &gpu_filter::type);
            if (it == filters.end())
            {
                return false;
            }
            if (std::next(it) != filters.end())
            {
                throw std::invalid_argument("planepack must be the last filter of a pipeline");
            }
            return true;
        }

        /// \brief Pack every chunk of a batch and lay out its blocks over the packed data.
        ///
        /// Everything happens on the stream of the calling thread without the host waiting for the packed lengths. A
        /// chunk keeps its number of blocks, which are equal parts of the packed data. A chunk that would not get
        /// shorter is copied as it is.
        ///
        /// \param input       The buffer holding the filtered segments.
        /// \param output      The buffer to write the packed segments to, at the same offsets.
        /// \param segments    The chunks.
        /// \param block_size  The largest size of a block in bytes.
        /// \param first_block The index of the first block of each segment, on the host.
        /// \param block_ptrs  The start of each block in device memory, overwritten.
        /// \param block_bytes The size of each block in device memory, overwritten.
        ///
        /// \tparam T The element type of the chunks.
        ///
        /// \return False if the plugin is not loaded, which is logged. Nothing is written then.
        template<typename T>
        [[nodiscard]] bool pack_forward(
            const std::byte* input,
            std::byte* output,
            const segment_table& segments,
            const size_t block_size,
            std::span<const size_t> first_block,
            void** block_ptrs,
            size_t* block_bytes)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto& plugin = cuda::filter::planepack::instance();
            if (!plugin.available())
            {
                NAMESPACE_COMPRESSED_IMAGE::get_logger()->warn(
                    "CUDA planepack filter unavailable, likely because of a missing shared library. "
                    "Skipping this filter.");
                return false;
            }

            const auto device_first_block = cuda_device_buffer_async<size_t>::from_host(first_block);
            auto packed_lengths = make_device_buffer_async<size_t>(segments.size());
            const cuda::detail::pipeline_context context{segments, sizeof(T), 0, cudaStreamPerThread};
            plugin.pack(
                context.batch(input, output),
                abi::packed_blocks{
                    .block_size = block_size,
                    .first_block = device_first_block.get(),
                    .block_ptrs = block_ptrs,
                    .block_bytes = block_bytes,
                    .packed_lengths = packed_lengths.get(),
                });
            return true;
        }

        /// \brief Undo pack_forward.
        ///
        /// \param input          The buffer holding the packed segments.
        /// \param output         The buffer to write the restored segments to, at the same offsets.
        /// \param segments       The chunks with their unpacked lengths.
        /// \param packed_lengths The length of each packed segment in bytes, on the host.
        ///
        /// \tparam T The element type of the chunks.
        ///
        /// \return The buffer holding the restored segments, which is `input` if none of them was packed.
        ///
        /// \throws std::runtime_error if the plugin is not loaded.
        template<typename T>
        [[nodiscard]] std::byte* unpack_backward(
            std::byte* input,
            std::byte* output,
            const segment_table& segments,
            const std::vector<size_t>& packed_lengths)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (packed_lengths == segments.lengths())
            {
                return input;
            }

            const auto& plugin = cuda::filter::planepack::instance();
            if (!plugin.available())
            {
                throw std::runtime_error(
                    "Data packed with planepack needs the planepack plugin to decompress, but it is not loaded.");
            }

            const auto device_packed_lengths = cuda_device_buffer_async<size_t>::from_host(packed_lengths);
            const cuda::detail::pipeline_context context{segments, sizeof(T), 0, cudaStreamPerThread};
            plugin.unpack(context.batch(input, output), device_packed_lengths.get());
            return output;
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
