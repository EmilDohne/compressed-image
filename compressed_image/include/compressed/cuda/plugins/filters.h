#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "compressed/cuda/plugins/plugin.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/logger.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        // ##########################################################################
        // The filter registry
        // ##########################################################################

        namespace enums
        {
            /// \brief Every GPU filter. The order is the row order of `s_filters`.
            enum class filter
            {
                bytedelta,
                delta,
                xordelta,
                shuffle,
                fmap,
                zigzag,
                signmag,
                bitshuffle,
                med,
                hilbert,
                planepack,
                f2h,
                med2,
                q255,
                q65535,
            };

            /// \brief A filter's name (also the prefix of its plugin entry points, `run_<name>_*`) and the plugin
            /// library exporting it (`compressed_<library>_plugin`).
            struct filter_info
            {
                filter type;
                std::string_view name;
                std::string_view library;
            };

            /// \brief The filters and their plugins. For full documentation inspect the filter code itself.
            inline constexpr std::array s_filters{
                // Per-lane byte delta over already shuffled data (needs `shuffle` before it).
                filter_info{filter::bytedelta, "bytedelta", "bytedelta"},
                // Two's-complement delta of whole elements against the left neighbour.
                filter_info{filter::delta, "delta", "delta"},
                // XOR of whole elements against the left neighbour.
                filter_info{filter::xordelta, "xordelta", "xordelta"},
                // Byte shuffle: byte k of every element into lane k.
                filter_info{filter::shuffle, "shuffle", "shuffle"},
                // Monotonic IEEE-754 order map (typesize 2/4/8): integer order = numeric order.
                // Runs first in the float pipelines.
                filter_info{filter::fmap, "fmap", "fmap"},
                // Signed residuals to unsigned: 0, -1, 1, -2 ... -> 0, 1, 2, 3 ...
                filter_info{filter::zigzag, "zigzag", "zigzag"},
                // Signed residuals to sign-magnitude (|r| << 1 | sign): keeps trailing zero bits zero.
                filter_info{filter::signmag, "signmag", "signmag"},
                // Bit planes over the chunk (plane k = bit k of every element); the tail past full 32-element groups
                // is copied.
                filter_info{filter::bitshuffle, "bitshuffle", "bitshuffle"},
                // Residuals against the 2D median edge detector (MED / LOCO-I) over 128-column strips, row_stride as
                // the width. Passes the data through when row_stride is 0.
                filter_info{filter::med, "med", "med"},
                // Reorder along Cerveny's generalized Hilbert curve exploiting spatial relationship.
                filter_info{filter::hilbert, "hilbert", "hilbert"},
                // Sparse bit planes: changes the length, so the compressors run it around the nvcomp call
                // (pack_forward / unpack_backward in filter.h). always the last filter.
                filter_info{filter::planepack, "planepack", "planepack"},
                // Specialized filter that transforms halfs that are stored as floats back into halfs.
                filter_info{filter::f2h, "f2h", "f2h"},
                // MED over the four phases of a 2x2 pattern (Bayer mosaics), chosen per chunk in place of med.
                filter_info{filter::med2, "med2", "med"},
                // Integer levels k / 255 and k / 65535 (OpenImageIO's uint8 / uint16 as float) swapped with the codes
                // k (an involution, typesize 2/4). Replaces fmap at the head of the float pipeline for such chunks.
                filter_info{filter::q255, "q255", "quant"},
                filter_info{filter::q65535, "q65535", "quant"},
            };

            static_assert(
                []
                {
                    for (size_t i = 0; i < s_filters.size(); ++i)
                    {
                        if (static_cast<size_t>(s_filters[i].type) != i)
                        {
                            return false;
                        }
                    }
                    return true;
                }(),
                "s_filters must list every filter in enum order");

            constexpr std::string_view to_string(const filter _filter)
            {
                const auto index = static_cast<size_t>(_filter);
                return index < s_filters.size() ? s_filters[index].name : "unknown";
            }
        } // namespace enums

        /// \brief One stage of a GPU filter pipeline.
        struct gpu_filter
        {
            enums::filter type;
        };


        namespace detail
        {
            /// \brief Signature of the segmented entry points (`run_<name>_{forward,backward}_segments`).
            ///
            /// One launch filters every segment (chunk) of a batch buffer: segment s is lengths[s] bytes at byte
            /// offsets[s] of both buffers (a whole number of elements) and is filtered exactly like a buffer of its
            /// own. See plugins/common/segments.cuh.
            using segmented_filter_function_t = cudaError_t (*)(
                const uint8_t* /* device_input_ptr */,
                uint8_t* /* device_output_ptr */,
                const size_t* /* device offsets (bytes, ascending) */,
                const size_t* /* device lengths (bytes) */,
                size_t /* count */,
                size_t /* max_length: the longest segment (bytes) */,
                size_t /* span: where the last segment ends (bytes) */,
                size_t /* type_size */,
                size_t /* row_stride (elements), shared by every segment; 0 = unknown (the 2D filters pass through) */,
                cudaStream_t /* stream */
            );

            /// \brief A segment table in device memory, the arguments of a segmented entry point.
            struct device_segments
            {
                const size_t* offsets = nullptr;
                const size_t* lengths = nullptr;
                size_t count = 0;
                size_t max_length = 0;
                size_t span = 0;
            };
        } // namespace detail


        // ##########################################################################
        // The filter plugins
        // ##########################################################################

        namespace filter
        {
            /// \brief The plugin hook of filter `F`: its entry points `run_<name>_{forward,backward}_segments`
            /// from plugin `compressed_<library>_plugin` (see enums::s_filters), plus med's per-chunk predictor choice.
            template<enums::filter F>
            class plugin_filter final : public detail::plugin_library
            {
            public:
                static constexpr enums::filter filter_type() noexcept
                {
                    return F;
                }

                static plugin_filter& instance()
                {
                    static plugin_filter inst;
                    return inst;
                }

                /// \brief Run the filter over every segment of a batch buffer in one launch (see
                /// detail::segmented_filter_function_t).
                void forward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    const size_t typesize,
                    const size_t row_stride,
                    const cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    this->call(
                        m_forward_segments,
                        entry("forward_segments"),
                        d_input,
                        d_output,
                        segments.offsets,
                        segments.lengths,
                        segments.count,
                        segments.max_length,
                        segments.span,
                        typesize,
                        row_stride,
                        stream);
                }

                /// \brief The backward filter over every segment of a batch buffer, see forward_segments.
                void backward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    const size_t typesize,
                    const size_t row_stride,
                    const cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    this->call(
                        m_backward_segments,
                        entry("backward_segments"),
                        d_input,
                        d_output,
                        segments.offsets,
                        segments.lengths,
                        segments.count,
                        segments.max_length,
                        segments.span,
                        typesize,
                        row_stride,
                        stream);
                }

                /// \brief med's per-chunk predictor choice in one launch (run_med_select_forward_segments): estimates
                /// med / none / med2 for every segment into `sums` (3 per segment), writes the choice to `modes` and
                /// the length the sign fold after it runs over to `fold_lengths` (0 for none), and runs the chosen
                /// forward.
                void select_forward(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    const size_t typesize,
                    const size_t row_stride,
                    unsigned long long* sums,
                    int8_t* modes,
                    size_t* fold_lengths,
                    const cudaStream_t stream) const
                    requires(F == enums::filter::med)
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    this->call(
                        m_select,
                        "run_med_select_forward_segments",
                        d_input,
                        d_output,
                        segments.offsets,
                        segments.lengths,
                        segments.count,
                        segments.max_length,
                        typesize,
                        row_stride,
                        sums,
                        modes,
                        fold_lengths,
                        stream);
                }

            private:
                using select_function_t = cudaError_t (*)(
                    const uint8_t*,
                    uint8_t*,
                    const size_t*,
                    const size_t*,
                    size_t,
                    size_t,
                    size_t,
                    size_t,
                    unsigned long long*,
                    int8_t*,
                    size_t*,
                    cudaStream_t);

                plugin_filter()
                    : plugin_library(enums::s_filters[static_cast<size_t>(F)].library)
                {
                    if (!this->available())
                    {
                        return;
                    }
                    m_forward_segments = this->symbol<detail::segmented_filter_function_t>(entry("forward_segments"));
                    m_backward_segments = this->symbol<detail::segmented_filter_function_t>(entry("backward_segments"));
                    if constexpr (F == enums::filter::med)
                    {
                        m_select = this->symbol<select_function_t>("run_med_select_forward_segments");
                    }
                }

                static std::string entry(const std::string_view suffix)
                {
                    return std::format("run_{}_{}", enums::to_string(F), suffix);
                }

                detail::segmented_filter_function_t m_forward_segments = nullptr;
                detail::segmented_filter_function_t m_backward_segments = nullptr;
                select_function_t m_select = nullptr;
            };


            // ##########################################################################
            // Plugin classes/aliases
            // ##########################################################################

            using bytedelta = plugin_filter<enums::filter::bytedelta>;
            using delta = plugin_filter<enums::filter::delta>;
            using xordelta = plugin_filter<enums::filter::xordelta>;
            using shuffle = plugin_filter<enums::filter::shuffle>;
            using fmap = plugin_filter<enums::filter::fmap>;
            using zigzag = plugin_filter<enums::filter::zigzag>;
            using signmag = plugin_filter<enums::filter::signmag>;
            using bitshuffle = plugin_filter<enums::filter::bitshuffle>;
            using med = plugin_filter<enums::filter::med>;
            using hilbert = plugin_filter<enums::filter::hilbert>;
            using f2h = plugin_filter<enums::filter::f2h>;
            using med2 = plugin_filter<enums::filter::med2>;
            using q255 = plugin_filter<enums::filter::q255>;
            using q65535 = plugin_filter<enums::filter::q65535>;


            /// \brief The planepack plugin: sparse bit planes, the length-changing last stage of a pipeline.
            ///
            /// One class byte per group of 8 elements (the bit length of the group's OR), then plane k holds one byte
            /// per group whose class is above k. The compressors run it around the nvcomp call (pack_forward /
            /// unpack_backward in filter.h), not the filter pipeline. Typesize 1/2/4/8.
            class planepack final : public detail::plugin_library
            {
            public:
                static constexpr enums::filter filter_type() noexcept
                {
                    return enums::filter::planepack;
                }

                static planepack& instance()
                {
                    static planepack inst;
                    return inst;
                }

                /// \brief Pack every segment into `d_output` (same offsets) and lay out its codec blocks: writes the
                /// packed lengths and, from `first_block[s]` on, the block pointers and sizes of each segment.
                void pack(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    const size_t typesize,
                    size_t* packed_lengths,
                    const size_t block_size,
                    const size_t* first_block,
                    void** block_ptrs,
                    size_t* block_bytes,
                    const cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    this->call(
                        m_pack,
                        "run_planepack_forward_segments",
                        d_input,
                        d_output,
                        segments.offsets,
                        segments.lengths,
                        segments.count,
                        segments.max_length,
                        typesize,
                        packed_lengths,
                        block_size,
                        first_block,
                        block_ptrs,
                        block_bytes,
                        stream);
                }

                /// \brief The inverse of pack; `segments` holds the unpacked lengths.
                void unpack(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    const size_t typesize,
                    const size_t* packed_lengths,
                    const cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    this->call(
                        m_unpack,
                        "run_planepack_backward_segments",
                        d_input,
                        d_output,
                        segments.offsets,
                        segments.lengths,
                        segments.count,
                        segments.max_length,
                        typesize,
                        packed_lengths,
                        stream);
                }

            private:
                using pack_function_t = cudaError_t (*)(
                    const uint8_t*,
                    uint8_t*,
                    const size_t*,
                    const size_t*,
                    size_t,
                    size_t,
                    size_t,
                    size_t*,
                    size_t,
                    const size_t*,
                    void**,
                    size_t*,
                    cudaStream_t);
                using unpack_function_t = cudaError_t (*)(
                    const uint8_t*,
                    uint8_t*,
                    const size_t*,
                    const size_t*,
                    size_t,
                    size_t,
                    size_t,
                    const size_t*,
                    cudaStream_t);

                planepack()
                    : plugin_library("planepack")
                {
                    if (this->available())
                    {
                        m_pack = this->symbol<pack_function_t>("run_planepack_forward_segments");
                        m_unpack = this->symbol<unpack_function_t>("run_planepack_backward_segments");
                    }
                }

                pack_function_t m_pack = nullptr;
                unpack_function_t m_unpack = nullptr;
            };
        } // namespace filter


        namespace detail
        {
            template<enums::filter F, typename Fn>
            bool call_with_plugin(Fn& fn)
            {
                if constexpr (F == enums::filter::planepack)
                {
                    // Not a length-preserving filter: the compressor runs it (pack_forward / unpack_backward).
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->critical(
                        "planepack must be the last filter and is applied by the compressor");
                    return false;
                }
                else
                {
                    return fn(filter::plugin_filter<F>::instance());
                }
            }

            /// \brief Call `fn(plugin_instance)` for the plugin implementing `filter` and return its result.
            template<typename Fn>
            [[nodiscard]] bool with_plugin(const gpu_filter& filter, Fn&& fn)
            {
                bool result = false;
                const bool known = [&]<size_t... I>(std::index_sequence<I...>)
                {
                    return (
                        (filter.type == static_cast<enums::filter>(I) &&
                         (result = call_with_plugin<static_cast<enums::filter>(I)>(fn), true)) ||
                        ...);
                }(std::make_index_sequence<enums::s_filters.size()>{});
                if (!known)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->critical(
                        std::format("Unknown filter type: {}", static_cast<int>(filter.type)));
                }
                return result;
            }

            /// \brief Call `fn(name, plugin)` for every plugin hook: the filters in registry order, then planepack.
            template<typename Fn>
            void for_each_filter_plugin(Fn&& fn)
            {
                [&]<size_t... I>(std::index_sequence<I...>)
                {
                    ((
                         [&]
                         {
                             constexpr auto type = static_cast<enums::filter>(I);
                             if constexpr (type == enums::filter::planepack)
                             {
                                 fn(enums::to_string(type), filter::planepack::instance());
                             }
                             else
                             {
                                 fn(enums::to_string(type), filter::plugin_filter<type>::instance());
                             }
                         }()),
                     ...);
                }(std::make_index_sequence<enums::s_filters.size()>{});
            }
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
