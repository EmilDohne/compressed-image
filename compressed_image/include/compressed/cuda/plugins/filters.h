/*
The filters of the gpu pipelines and the hooks of the plugins that implement them.

This header file includes the following:

enums::filter, enums::s_filters
    Every filter with its name and the plugin it is part of.

gpu_filter
    One stage of a filter pipeline.

filter::<name>
    The hook of each filter.
*/

#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime.h>
#include <format>
#include <string_view>
#include <utility>

#include "compressed/cuda/hooks/proc_util.h"
#include "compressed/cuda/plugins/abi.h"
#include "compressed/cuda/plugins/plugin.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/logger.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace enums
        {
            /// \brief Every gpu filter, in the order of `s_filters`.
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

            /// \brief A filter and where to find it.
            struct filter_info
            {
                filter type;
                /// The name of the filter, which its functions are named after (`run_<name>_forward`).
                std::string_view name;
                /// The plugin exporting the filter (`compressed_<library>_plugin`).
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
                // Bit planes over the chunk (plane k = bit k of every element). The tail past full 32-element groups
                // is copied.
                filter_info{filter::bitshuffle, "bitshuffle", "bitshuffle"},
                // Residuals against the 2D median edge detector (MED / LOCO-I) over 128-column strips, row_stride as
                // the width. Passes the data through when row_stride is 0.
                filter_info{filter::med, "med", "med"},
                // Reorder along Cerveny's generalized Hilbert curve exploiting spatial relationship.
                filter_info{filter::hilbert, "hilbert", "hilbert"},
                // Sparse bit planes: changes the length, so the compressors run it around the nvcomp call
                // (pack_forward / unpack_backward in filter.h). Always the last filter.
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

        /// \brief One stage of a gpu filter pipeline.
        struct gpu_filter
        {
            cuda::enums::filter type;

            friend bool operator==(const gpu_filter&, const gpu_filter&) = default;
        };


        // ##########################################################################
        // The filter plugins
        // ##########################################################################

        namespace filter
        {
            /// \brief The hook of the filter `F`.
            ///
            /// The functions process all segments of a batch in one launch. The input and output may not overlap.
            template<cuda::enums::filter F>
            class plugin_filter final : public cuda::detail::plugin_library
            {
            public:
                static constexpr cuda::enums::filter filter_type() noexcept
                {
                    return F;
                }

                static plugin_filter& instance()
                {
                    static plugin_filter hook;
                    return hook;
                }

                void forward(const abi::filter_batch& batch) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_library::call(m_forward, batch);
                }

                void backward(const abi::filter_batch& batch) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_library::call(m_backward, batch);
                }

            private:
                plugin_filter()
                    : plugin_library(cuda::enums::s_filters[static_cast<size_t>(F)].library)
                {
                }

                using function = proc::dynamic_function<cudaError_t(const abi::filter_batch&)>;

                function m_forward{this->library(), std::format("run_{}_forward", cuda::enums::to_string(F))};
                function m_backward{this->library(), std::format("run_{}_backward", cuda::enums::to_string(F))};
            };


            // ##########################################################################
            // Plugin classes/aliases
            // ##########################################################################

            using bytedelta = plugin_filter<cuda::enums::filter::bytedelta>;
            using delta = plugin_filter<cuda::enums::filter::delta>;
            using xordelta = plugin_filter<cuda::enums::filter::xordelta>;
            using shuffle = plugin_filter<cuda::enums::filter::shuffle>;
            using fmap = plugin_filter<cuda::enums::filter::fmap>;
            using zigzag = plugin_filter<cuda::enums::filter::zigzag>;
            using signmag = plugin_filter<cuda::enums::filter::signmag>;
            using bitshuffle = plugin_filter<cuda::enums::filter::bitshuffle>;
            using med = plugin_filter<cuda::enums::filter::med>;
            using hilbert = plugin_filter<cuda::enums::filter::hilbert>;
            using f2h = plugin_filter<cuda::enums::filter::f2h>;
            using med2 = plugin_filter<cuda::enums::filter::med2>;
            using q255 = plugin_filter<cuda::enums::filter::q255>;
            using q65535 = plugin_filter<cuda::enums::filter::q65535>;


            /// \brief The hook of the function of the `med` plugin that chooses the predictor of every segment.
            class med_select final : public cuda::detail::plugin_library
            {
            public:
                static med_select& instance()
                {
                    static med_select hook;
                    return hook;
                }

                /// \brief Choose between `med`, `med2` and no prediction for every segment and predict it.
                ///
                /// Segments that are not predicted are left out of the output.
                void forward(const abi::filter_batch& batch, const abi::predictor_choice& choice) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_library::call(m_forward, batch, choice);
                }

            private:
                med_select()
                    : plugin_library(cuda::enums::s_filters[static_cast<size_t>(cuda::enums::filter::med)].library)
                {
                }

                proc::dynamic_function<cudaError_t(const abi::filter_batch&, const abi::predictor_choice&)> m_forward{
                    this->library(),
                    "run_med_select_forward"};
            };


            /// \brief The hook of the `planepack` plugin, the last stage of a pipeline.
            ///
            /// planepack changes the length of the data. It is therefore not run by the filter pipeline but around the
            /// nvcomp call (see pack_forward and unpack_backward in pipeline/filter.h).
            class planepack final : public cuda::detail::plugin_library
            {
            public:
                static constexpr cuda::enums::filter filter_type() noexcept
                {
                    return cuda::enums::filter::planepack;
                }

                static planepack& instance()
                {
                    static planepack hook;
                    return hook;
                }

                /// \brief Pack every segment and lay out the blocks for the codec over the packed data.
                ///
                /// A segment that does not get shorter is copied unchanged.
                void pack(const abi::filter_batch& batch, const abi::packed_blocks& blocks) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_library::call(m_pack, batch, blocks);
                }

                /// \brief Restore every segment.
                ///
                /// \param batch          The batch, whose segments hold the unpacked lengths.
                /// \param packed_lengths The length of each packed segment in bytes, in device memory.
                void unpack(const abi::filter_batch& batch, const size_t* packed_lengths) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_library::call(m_unpack, batch, packed_lengths);
                }

            private:
                planepack()
                    : plugin_library("planepack")
                {
                }

                proc::dynamic_function<cudaError_t(const abi::filter_batch&, const abi::packed_blocks&)> m_pack{
                    this->library(),
                    "run_planepack_forward"};
                proc::dynamic_function<cudaError_t(const abi::filter_batch&, const size_t*)> m_unpack{
                    this->library(),
                    "run_planepack_backward"};
            };
        } // namespace filter


        namespace detail
        {
            template<cuda::enums::filter F, typename Fn>
            [[nodiscard]] bool call_with_plugin(Fn& fn)
            {
                if constexpr (F == cuda::enums::filter::planepack)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->critical(
                        "The planepack filter must be the last one of a pipeline and is applied by the compressor.");
                    return false;
                }
                else
                {
                    return fn(cuda::filter::plugin_filter<F>::instance());
                }
            }

            /// \brief Call `fn` with the hook of `filter` and return its result, false for an unknown filter.
            template<typename Fn>
            [[nodiscard]] bool with_plugin(const gpu_filter& filter, Fn&& fn)
            {
                bool result = false;
                const bool known = [&]<size_t... I>(std::index_sequence<I...>)
                {
                    return (
                        (filter.type == static_cast<cuda::enums::filter>(I) &&
                         (result = call_with_plugin<static_cast<cuda::enums::filter>(I)>(fn), true)) ||
                        ...);
                }(std::make_index_sequence<cuda::enums::s_filters.size()>{});
                if (!known)
                {
                    NAMESPACE_COMPRESSED_IMAGE::get_logger()->critical(
                        std::format("Unknown filter type: {}", static_cast<int>(filter.type)));
                }
                return result;
            }

            /// \brief Call `fn(name, hook)` for every filter.
            template<typename Fn>
            void for_each_filter_plugin(Fn&& fn)
            {
                [&]<size_t... I>(std::index_sequence<I...>)
                {
                    ((
                         [&]
                         {
                             constexpr auto type = static_cast<cuda::enums::filter>(I);
                             if constexpr (type == cuda::enums::filter::planepack)
                             {
                                 fn(cuda::enums::to_string(type), cuda::filter::planepack::instance());
                             }
                             else
                             {
                                 fn(cuda::enums::to_string(type), cuda::filter::plugin_filter<type>::instance());
                             }
                         }()),
                     ...);
                }(std::make_index_sequence<cuda::enums::s_filters.size()>{});
            }
        } // namespace detail
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
