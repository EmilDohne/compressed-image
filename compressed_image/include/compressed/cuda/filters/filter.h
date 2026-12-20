#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "compressed/macros.h"
#include "compressed/cuda/memory.h"
#include "compressed/cuda/filters/enums.h"
#include "compressed/cuda/filters/struct.h"
#include "compressed/cuda/filters/util.h"
#include "compressed/cuda/filters/bytedelta.h"
#include "compressed/cuda/filters/delta.h"
#include "compressed/cuda/filters/xordelta.h"
#include "compressed/cuda/filters/shuffle.h"
#include "compressed/cuda/filters/fmap.h"
#include "compressed/cuda/filters/zigzag.h"
#include "compressed/cuda/filters/signmag.h"
#include "compressed/cuda/filters/bitshuffle.h"
#include "compressed/cuda/filters/med.h"
#include "compressed/cuda/filters/med2.h"
#include "compressed/cuda/filters/hilbert.h"
#include "compressed/cuda/filters/planepack.h"
#include "compressed/cuda/filters/f2h.h"
#include "compressed/cuda/filters/quant.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        /// \brief The chunks of a batch buffer, filtered together with one launch per filter.
        ///
        /// Segment i is lengths[i] bytes at byte offsets[i] (ascending) of the pipeline's buffers; every filter treats
        /// each segment exactly like a buffer of its own, so the bytes equal those of one pipeline call per chunk. The
        /// segments must tile the range from the first offset to the end of the last segment, apart from padding
        /// between them: the backward scans of the delta filters run over that whole range and write into the
        /// padding. The table is uploaded once (on cudaStreamPerThread) and shared by every filter of the pipeline.
        class segment_table
        {
        public:
            segment_table(std::vector<size_t> offsets, std::vector<size_t> lengths)
                : m_offsets(std::move(offsets)), m_lengths(std::move(lengths))
            {
                // The plugins see the buffers from the first segment on (offsets relative to it), so a scan never
                // touches data in front of the table.
                m_base = m_offsets.empty() ? 0 : m_offsets.front();
                std::vector<size_t> relative(m_offsets.size());
                for (size_t i = 0; i < m_offsets.size(); ++i)
                {
                    relative[i] = m_offsets[i] - m_base;
                    m_max_length = std::max(m_max_length, m_lengths[i]);
                    m_span = std::max(m_span, relative[i] + m_lengths[i]);
                }
                m_device_offsets = cuda_device_buffer_async<size_t>::from_host(std::span<const size_t>(relative));
                m_device_lengths = cuda_device_buffer_async<size_t>::from_host(std::span<const size_t>(m_lengths));
            }

            [[nodiscard]] size_t size() const noexcept
            {
                return m_offsets.size();
            }

            /// \brief Byte offset of the first segment; device() offsets are relative to it.
            [[nodiscard]] size_t base() const noexcept
            {
                return m_base;
            }

            [[nodiscard]] const std::vector<size_t>& offsets() const noexcept
            {
                return m_offsets;
            }

            [[nodiscard]] const std::vector<size_t>& lengths() const noexcept
            {
                return m_lengths;
            }

            [[nodiscard]] detail::device_segments device() const noexcept
            {
                return {m_device_offsets.get(), m_device_lengths.get(), m_offsets.size(), m_max_length, m_span};
            }

        private:
            std::vector<size_t> m_offsets;
            std::vector<size_t> m_lengths;
            cuda_device_buffer_async<size_t> m_device_offsets;
            cuda_device_buffer_async<size_t> m_device_lengths;
            size_t m_base = 0;
            size_t m_max_length = 0;
            size_t m_span = 0;
        };


        namespace detail
        {
            /// \brief Call `fn(plugin_instance)` for the plugin implementing `filter`.
            template <typename Fn>
            [[nodiscard]] bool with_plugin(const gpu_filter& filter, Fn&& fn)
            {
                switch (filter.type)
                {
                case enums::filter::bytedelta:
                    return fn(filter::bytedelta::instance());
                case enums::filter::delta:
                    return fn(filter::delta::instance());
                case enums::filter::xordelta:
                    return fn(filter::xordelta::instance());
                case enums::filter::shuffle:
                    return fn(filter::shuffle::instance());
                case enums::filter::fmap:
                    return fn(filter::fmap::instance());
                case enums::filter::zigzag:
                    return fn(filter::zigzag::instance());
                case enums::filter::signmag:
                    return fn(filter::signmag::instance());
                case enums::filter::bitshuffle:
                    return fn(filter::bitshuffle::instance());
                case enums::filter::med:
                    return fn(filter::med::instance());
                case enums::filter::hilbert:
                    return fn(filter::hilbert::instance());
                case enums::filter::f2h:
                    return fn(filter::f2h::instance());
                case enums::filter::med2:
                    return fn(filter::med2::instance());
                case enums::filter::q255:
                    return fn(filter::q255::instance());
                case enums::filter::q65535:
                    return fn(filter::q65535::instance());
                case enums::filter::planepack:
                    // Not a length-preserving filter: the compressor runs it (pack_forward / unpack_backward).
                    get_logger()->critical("planepack must be the last filter and is applied by the compressor");
                    return false;
                }
                get_logger()->critical(std::format("Unknown filter type: {}", enums::to_string(filter.type)));
                return false;
            }

            /// \brief Whether `filter` leaves a buffer of this layout unchanged, so it need not run at all.
            ///
            /// hilbert leaves a chunk of fewer than two rows in place, med / med2 pass data of unknown width through. Both are the identity in either direction, so skipping them writes the same bytes as
            /// running them (which used to cost one device-to-device copy per chunk).
            [[nodiscard]] inline bool is_identity(const gpu_filter& filter,
                                                  const size_t length,
                                                  const size_t type_size,
                                                  const size_t row_stride)
            {
                if (filter.type == enums::filter::hilbert)
                {
                    return row_stride == 0 || length / type_size / row_stride < 2;
                }
                if (filter.type == enums::filter::med || filter.type == enums::filter::med2)
                {
                    return row_stride == 0;
                }
                return false;
            }

            template <typename Plugin>
            [[nodiscard]] bool plugin_available(const Plugin& inst, const bool forward)
            {
                if (inst.available())
                {
                    return true;
                }
                get_logger()->warn(std::format(
                    "CUDA {} filter unavailable, likely because of a missing shared library. Skipping this filter{}.",
                    enums::to_string(Plugin::filter_type()),
                    forward ? "" : " in backward pipeline"
                ));
                return false;
            }

            /// \brief Run one filter forward or backward on one buffer; false (logged) if its plugin is not loaded.
            [[nodiscard]] inline bool apply_filter(const gpu_filter& filter,
                                                   const bool forward,
                                                   const uint8_t* input,
                                                   uint8_t* output,
                                                   const size_t length,
                                                   const size_t type_size,
                                                   const size_t row_stride,
                                                   const cudaStream_t stream)
            {
                return with_plugin(filter, [&](const auto& inst)
                {
                    if (!plugin_available(inst, forward))
                    {
                        return false;
                    }
                    if (forward)
                    {
                        inst.forward(input, output, length, type_size, row_stride, stream);
                    }
                    else
                    {
                        inst.backward(input, output, length, type_size, row_stride, stream);
                    }
                    return true;
                });
            }

            /// \brief Run one filter over every segment of `table`, in one launch if the plugin supports it.
            [[nodiscard]] inline bool apply_filter(const gpu_filter& filter,
                                                   const bool forward,
                                                   const uint8_t* input,
                                                   uint8_t* output,
                                                   const segment_table& table,
                                                   const size_t type_size,
                                                   const size_t row_stride,
                                                   const cudaStream_t stream)
            {
                return with_plugin(filter, [&](const auto& inst)
                {
                    if (!plugin_available(inst, forward))
                    {
                        return false;
                    }
                    const uint8_t* first_input = input + table.base();
                    uint8_t* first_output = output + table.base();
                    const bool batched = forward
                        ? inst.forward_segments(first_input, first_output, table.device(), type_size, row_stride, stream)
                        : inst.backward_segments(first_input, first_output, table.device(), type_size, row_stride, stream);
                    if (batched)
                    {
                        return true;
                    }
                    // A plugin that predates the segmented entry points: one call per segment.
                    for (size_t i = 0; i < table.size(); ++i)
                    {
                        const size_t offset = table.offsets()[i];
                        if (forward)
                        {
                            inst.forward(input + offset, output + offset, table.lengths()[i], type_size, row_stride, stream);
                        }
                        else
                        {
                            inst.backward(input + offset, output + offset, table.lengths()[i], type_size, row_stride, stream);
                        }
                    }
                    return true;
                });
            }

            [[nodiscard]] inline bool is_identity(const gpu_filter& filter,
                                                  const segment_table& table,
                                                  const size_t type_size,
                                                  const size_t row_stride)
            {
                return std::all_of(table.lengths().begin(), table.lengths().end(), [&](const size_t length)
                {
                    return is_identity(filter, length, type_size, row_stride);
                });
            }
        }


        namespace detail
        {
            /// \brief Run `filters` in the given order and direction, ping-ponging between the two buffers.
            ///
            /// No temporary buffer and no copies: each successful filter writes into the buffer that is not holding
            /// the current data. `a` holds the input and is clobbered. `layout` is the buffer length (one chunk) or a
            /// segment_table (every chunk of a batch, one launch per filter).
            ///
            /// \return whichever of `a` / `b` holds the final result (`a` if no filter ran).
            template <typename T, typename It, typename Layout>
            void* ping_pong(It begin,
                            It end,
                            const bool forward,
                            void* a,
                            void* b,
                            const Layout& layout,
                            const size_t row_stride,
                            const cudaStream_t stream)
            {
                void* src = a;
                void* dst = b;
                for (auto it = begin; it != end; ++it)
                {
                    if (it->type == enums::filter::planepack || is_identity(*it, layout, sizeof(T), row_stride))
                    {
                        continue;
                    }
                    // Filters that fail to load are skipped (logged inside `apply_filter`); the data stays where it is.
                    if (apply_filter(*it, forward, static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), layout,
                                     sizeof(T), row_stride, stream))
                    {
                        std::swap(src, dst);
                    }
                }
                return src;
            }
        }


        /// \brief Apply the forward filter pipeline.
        ///
        /// \param filters The pipeline, in forward order.
        /// \param input  Device buffer holding the data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        /// \param length Bytes in either buffer.
        /// \param row_stride Scanline width in elements for the 2D filters, 0 if unknown.
        /// \param stream The stream the filter kernels are enqueued on.
        ///
        /// \return The buffer (`input` or `output`) that holds the filtered data.
        template <typename T>
        void* apply_forward_pipeline(const std::vector<gpu_filter>& filters,
                                     void* input,
                                     void* output,
                                     size_t length,
                                     size_t row_stride = 0,
                                     cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.begin(), filters.end(), true, input, output, length, row_stride, stream);
        }

        /// \brief Apply the forward filter pipeline to every segment (chunk) of a batch buffer, one launch per filter.
        ///
        /// Writes exactly the bytes one apply_forward_pipeline call per segment would; every segment shares
        /// `row_stride`. Returns the buffer (`input` or `output`) that holds the filtered data of every segment.
        template <typename T>
        void* apply_forward_pipeline(const std::vector<gpu_filter>& filters,
                                     void* input,
                                     void* output,
                                     const segment_table& segments,
                                     size_t row_stride = 0,
                                     cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.begin(), filters.end(), true, input, output, segments, row_stride,
                                        stream);
        }


        // ##########################################################################
        // Per-chunk predictor choice: med, none or med2
        // ##########################################################################

        /// \brief The predictor a chunk took in place of the pipeline's `med` (see med::select).
        enum class predictor : int8_t
        {
            med = 0,  ///< the pipeline as given
            none = 1, ///< med and the sign fold after it dropped: the values go straight to the next stage
            med2 = 2, ///< med over the 2x2 phases (camera mosaics)
        };

        /// \brief Position of the `med` the per-chunk choice replaces: a med followed by a sign fold (zigzag /
        /// signmag), with a known width and the med plugin's choice and med2 entry points loaded. nullopt otherwise.
        inline std::optional<size_t> predictor_choice_at(const std::vector<gpu_filter>& filters, const size_t row_stride)
        {
            if (row_stride == 0 || !filter::med::instance().can_select() || !filter::med2::instance().available())
            {
                return std::nullopt;
            }
            for (size_t i = 0; i + 1 < filters.size(); ++i)
            {
                if (filters[i].type == enums::filter::med
                    && (filters[i + 1].type == enums::filter::zigzag || filters[i + 1].type == enums::filter::signmag))
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        /// \brief The filter list a chunk records for `mode` (`filters` itself for med).
        inline std::vector<gpu_filter> chosen_pipeline(std::vector<gpu_filter> filters, const size_t row_stride,
                                                       const predictor mode)
        {
            const auto at = predictor_choice_at(filters, row_stride);
            if (!at || mode == predictor::med)
            {
                return filters;
            }
            if (mode == predictor::none)
            {
                filters.erase(filters.begin() + static_cast<std::ptrdiff_t>(*at),
                              filters.begin() + static_cast<std::ptrdiff_t>(*at + 2));
            }
            else
            {
                filters[*at].type = enums::filter::med2;
            }
            return filters;
        }

        /// \brief The segmented forward pipeline with the predictor chosen per segment on the device.
        ///
        /// Where predictor_choice_at finds a place, med::select_forward estimates every segment from the data reaching
        /// med, writes its mode to `modes` (device, one per segment, read back with the compressed sizes) and runs the
        /// chosen med / med2 forward; the sign fold then runs over the predicted segments only (the others have length
        /// 0 in its table), so segments without a predictor never move and land in the same buffer as the rest. Each segment
        /// gets the bytes chosen_pipeline(filters, row_stride, mode) writes on its own. Elsewhere `modes` is filled
        /// with med and this is apply_forward_pipeline. Returns the buffer (`input` or `output`) holding the result.
        template <typename T>
        void* apply_forward_pipeline(const std::vector<gpu_filter>& filters,
                                     void* input,
                                     void* output,
                                     const segment_table& segments,
                                     const size_t row_stride,
                                     int8_t* modes,
                                     const cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto at = predictor_choice_at(filters, row_stride);
            if (!at)
            {
                cuda_api::instance().memset_async(modes, 0, segments.size());
                return apply_forward_pipeline<T>(filters, input, output, segments, row_stride, stream);
            }
            void* src = detail::ping_pong<T>(filters.begin(), filters.begin() + static_cast<std::ptrdiff_t>(*at), true,
                                             input, output, segments, row_stride, stream);
            void* dst = src == input ? output : input;
            const size_t count = segments.size();
            // One scratch buffer: 3 estimate sums, then the fold's length table.
            auto scratch = make_device_buffer_async<size_t>(count * 4);
            auto* src_bytes = static_cast<uint8_t*>(src) + segments.base();
            auto* dst_bytes = static_cast<uint8_t*>(dst) + segments.base();
            auto folded_segments = segments.device();
            folded_segments.lengths = scratch.get() + count * 3;
            static_assert(sizeof(size_t) == sizeof(unsigned long long));
            filter::med::instance().select_forward(src_bytes, dst_bytes, segments.device(), sizeof(T), row_stride,
                                                   reinterpret_cast<unsigned long long*>(scratch.get()), modes,
                                                   scratch.get() + count * 3, stream);
            const bool folded = detail::with_plugin(filters[*at + 1], [&](const auto& fold)
            {
                return fold.available() && fold.forward_segments(dst_bytes, src_bytes, folded_segments, sizeof(T),
                                                                 row_stride, stream);
            });
            if (!folded)
            {
                throw std::runtime_error("The sign fold after med is unavailable for the predictor choice.");
            }
            return detail::ping_pong<T>(filters.begin() + static_cast<std::ptrdiff_t>(*at + 2), filters.end(), true,
                                        src, dst, segments, row_stride, stream);
        }


        namespace detail
        {
            /// \brief Run one elementwise filter forward over segments [first, last) of `table`, in one launch: the
            /// device table sliced (`lengths` replaces its lengths if given, e.g. the fold table of the predictor choice).
            inline void apply_slice(const gpu_filter& filter, const void* input, void* output, const segment_table& table,
                                    const size_t first, const size_t last, const size_t* lengths, const size_t type_size,
                                    const size_t row_stride, const cudaStream_t stream)
            {
                auto slice = table.device();
                slice.offsets += first;
                slice.lengths = (lengths ? lengths : slice.lengths) + first;
                slice.count = last - first;
                const bool done = with_plugin(filter, [&](const auto& inst)
                {
                    return inst.available() && inst.forward_segments(
                        static_cast<const uint8_t*>(input) + table.base(), static_cast<uint8_t*>(output) + table.base(),
                        slice, type_size, row_stride, stream);
                });
                if (!done)
                {
                    throw std::runtime_error(std::format("The {} filter (segmented) is unavailable for a mixed batch.",
                                                         enums::to_string(filter.type)));
                }
            }
        }

        /// \brief The segmented forward pipeline where segment s takes `pipelines[s]`, all of which differ only in
        /// elementwise stages (the per-chunk variants: the head before med and the sign fold after it).
        ///
        /// One pipeline for every segment is the single-pipeline call (with the predictor choice if `modes`). Otherwise
        /// stage by stage: a stage all segments share is one launch over the table, one that differs one launch per
        /// run of segments sharing it; with `modes` (device, one per segment) med is chosen per segment in one select
        /// launch as in the single-pipeline call, and the folds run per run over its fold table. Each segment gets
        /// the bytes its own pipeline writes on its own (chosen_pipeline for its mode). Returns `input` or `output`.
        template <typename T>
        void* apply_forward_pipelines(std::span<const std::vector<gpu_filter>* const> pipelines,
                                      void* input,
                                      void* output,
                                      const segment_table& segments,
                                      const size_t row_stride,
                                      int8_t* modes,
                                      const cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            const auto& first = *pipelines.front();
            const bool uniform = std::ranges::all_of(pipelines, [&](const auto* p)
            {
                return std::ranges::equal(*p, first, [](const gpu_filter& a, const gpu_filter& b) { return a.type == b.type; });
            });
            if (uniform)
            {
                return modes ? apply_forward_pipeline<T>(first, input, output, segments, row_stride, modes, stream)
                             : apply_forward_pipeline<T>(first, input, output, segments, row_stride, stream);
            }
            if (!std::ranges::all_of(pipelines, [&](const auto* p) { return p->size() == first.size(); }))
            {
                throw std::invalid_argument("apply_forward_pipelines: the pipelines must differ in single stages only");
            }
            const auto at = modes ? predictor_choice_at(first, row_stride) : std::nullopt;
            if (modes && !at)
            {
                cuda_api::instance().memset_async(modes, 0, segments.size());
            }
            const size_t count = segments.size();
            // Each run of segments whose filter at `stage` is the same.
            const auto for_each_run = [&](const size_t stage, auto&& fn)
            {
                for (size_t start = 0; start < count;)
                {
                    size_t end = start + 1;
                    while (end < count && (*pipelines[end])[stage].type == (*pipelines[start])[stage].type)
                    {
                        ++end;
                    }
                    fn((*pipelines[start])[stage], start, end);
                    start = end;
                }
            };
            void* src = input;
            void* dst = output;
            for (size_t stage = 0; stage < first.size(); ++stage)
            {
                if (at && stage == *at)
                {
                    // med chosen per segment (same position in every pipeline), then the folds over the predicted
                    // segments only, back into `src`: segments without a predictor never move (see the overload above).
                    auto scratch = make_device_buffer_async<size_t>(count * 4);
                    static_assert(sizeof(size_t) == sizeof(unsigned long long));
                    filter::med::instance().select_forward(
                        static_cast<uint8_t*>(src) + segments.base(), static_cast<uint8_t*>(dst) + segments.base(),
                        segments.device(), sizeof(T), row_stride, reinterpret_cast<unsigned long long*>(scratch.get()),
                        modes, scratch.get() + count * 3, stream);
                    for_each_run(stage + 1, [&](const gpu_filter& fold, const size_t start, const size_t end)
                    {
                        detail::apply_slice(fold, dst, src, segments, start, end, scratch.get() + count * 3, sizeof(T),
                                            row_stride, stream);
                    });
                    ++stage;
                    continue;
                }
                const bool common = std::ranges::all_of(pipelines, [&](const auto* p)
                {
                    return (*p)[stage].type == first[stage].type;
                });
                if (common)
                {
                    if (detail::ping_pong<T>(first.begin() + static_cast<std::ptrdiff_t>(stage),
                                             first.begin() + static_cast<std::ptrdiff_t>(stage + 1), true, src, dst,
                                             segments, row_stride, stream) == dst)
                    {
                        std::swap(src, dst);
                    }
                    continue;
                }
                // A differing stage is elementwise (never an identity), so every run moves to `dst`.
                for_each_run(stage, [&](const gpu_filter& filter, const size_t start, const size_t end)
                {
                    detail::apply_slice(filter, src, dst, segments, start, end, nullptr, sizeof(T), row_stride, stream);
                });
                std::swap(src, dst);
            }
            return src;
        }


        /// \brief Apply the backward filter pipeline (filters in reverse order).
        ///
        /// \param filters The pipeline, in forward order (it is run in reverse).
        /// \param input  Device buffer holding the filtered data; it is used as scratch and clobbered.
        /// \param output Device buffer of the same size.
        /// \param length Bytes in either buffer.
        /// \param row_stride Scanline width in elements for the 2D filters, 0 if unknown.
        /// \param stream The stream the filter kernels are enqueued on.
        ///
        /// \return The buffer (`input` or `output`) that holds the unfiltered data.
        template <typename T>
        void* apply_backward_pipeline(const std::vector<gpu_filter>& filters,
                                      void* input,
                                      void* output,
                                      size_t length,
                                      size_t row_stride = 0,
                                      cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.rbegin(), filters.rend(), false, input, output, length, row_stride,
                                        stream);
        }

        /// \brief Apply the backward filter pipeline to every segment (chunk) of a batch buffer, one launch per filter.
        ///
        /// The inverse of the segmented apply_forward_pipeline; returns the buffer (`input` or `output`) that holds
        /// the unfiltered data of every segment.
        template <typename T>
        void* apply_backward_pipeline(const std::vector<gpu_filter>& filters,
                                      void* input,
                                      void* output,
                                      const segment_table& segments,
                                      size_t row_stride = 0,
                                      cudaStream_t stream = cudaStreamPerThread)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            return detail::ping_pong<T>(filters.rbegin(), filters.rend(), false, input, output, segments, row_stride,
                                        stream);
        }


        // ##########################################################################
        // planepack: the length-changing last stage, run by the compressors around the nvcomp call
        // ##########################################################################

        /// \brief Whether `filters` ends in planepack. planepack anywhere else is an error.
        inline bool ends_in_planepack(const std::vector<gpu_filter>& filters)
        {
            for (size_t i = 0; i + 1 < filters.size(); ++i)
            {
                if (filters[i].type == enums::filter::planepack)
                {
                    throw std::invalid_argument("planepack must be the last filter of a pipeline");
                }
            }
            return !filters.empty() && filters.back().type == enums::filter::planepack;
        }

        /// \brief Pack every segment of `input` into `output` (same offsets) and lay out its codec blocks, on the
        /// device and asynchronously on cudaStreamPerThread: the host never waits for the packed lengths.
        ///
        /// Segment s keeps its ceil(length / block_size) blocks, entries `first_block[s]...` (host) of `block_ptrs` /
        /// `block_bytes` (device, the nvcomp call's arrays, overwritten). They cut its packed stream into equal parts,
        /// so the blocks of one chunk sit back to back. A segment that would not shrink is stored as is with the plain
        /// block layout (a chunk's block bytes add up to its packed length). Returns false without the plugin
        /// (logged): nothing is packed or written.
        template <typename T>
        bool pack_forward(const std::byte* input,
                          std::byte* output,
                          const segment_table& segments,
                          const size_t block_size,
                          std::span<const size_t> first_block,
                          void** block_ptrs,
                          size_t* block_bytes)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            auto& inst = filter::planepack::instance();
            if (!inst.available())
            {
                get_logger()->warn("CUDA planepack filter unavailable, likely because of a missing shared library. "
                                   "Skipping this filter.");
                return false;
            }
            auto device_first_block = cuda_device_buffer_async<size_t>::from_host(first_block);
            auto packed_lengths = make_device_buffer_async<size_t>(segments.size());
            inst.pack(reinterpret_cast<const uint8_t*>(input + segments.base()),
                      reinterpret_cast<uint8_t*>(output + segments.base()),
                      segments.device(), sizeof(T), packed_lengths.get(), block_size, device_first_block.get(),
                      block_ptrs, block_bytes, cudaStreamPerThread);
            return true;
        }

        /// \brief The inverse of pack_forward: `segments` holds the unpacked lengths, `packed_lengths` the lengths the
        /// codec restored. Returns the buffer holding the unpacked data (`input` if no segment was packed).
        template <typename T>
        std::byte* unpack_backward(std::byte* input,
                                   std::byte* output,
                                   const segment_table& segments,
                                   const std::vector<size_t>& packed_lengths)
        {
            _COMPRESSED_PROFILE_FUNCTION();
            if (packed_lengths == segments.lengths())
            {
                return input;
            }
            auto& inst = filter::planepack::instance();
            if (!inst.available())
            {
                throw std::runtime_error("Data packed with planepack needs the planepack plugin to decompress, but it "
                                         "is not loaded.");
            }
            auto device_packed = cuda_device_buffer_async<size_t>::from_host(std::span<const size_t>(packed_lengths));
            inst.unpack(reinterpret_cast<const uint8_t*>(input + segments.base()),
                        reinterpret_cast<uint8_t*>(output + segments.base()),
                        segments.device(), sizeof(T), device_packed.get(), cudaStreamPerThread);
            return output;
        }
    }
}
