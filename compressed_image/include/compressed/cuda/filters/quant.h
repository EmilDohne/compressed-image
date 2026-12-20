#pragma once

#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <cuda_runtime.h>

#include "compressed/logger.h"
#include "compressed/macros.h"
#include "compressed/detail/scoped_timer.h"
#include "compressed/cuda/proc_util.h"
#include "compressed/cuda/cuda_hook.h"
#include "compressed/cuda/filters/util.h"
#include "compressed/cuda/filters/enums.h"


/// The quant compiled plugin (both the q255 and the q65535 filter). We assume that this plugin lives somewhere on the
/// search path and load it from there
/// Note:
///     If this is ever changed in the cmake, the plugin name must be updated here as well.
namespace
NAMESPACE_COMPRESSED_IMAGE::cuda::detail::quant
{
#if defined(_WIN32)
    constexpr static std::string_view s_plugin_name = "compressed_quant_plugin.dll";
#elif defined(__linux__)
    constexpr static std::string_view s_plugin_name = "libcompressed_quant_plugin.so";
#else
    constexpr static std::string_view s_plugin_name;
#endif
}


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace filter
        {
            /// \brief The q255 / q65535 filter plugins for CUDA compression (one shared library, see plugins/quant).
            ///
            /// Integer images read as float32 or half (OpenImageIO: v * float(1 / N), N = 255 or 65535) hold levels
            /// that are unevenly spaced as bits. q<N> maps every level k * float(1 / N) (half: rounded to half;
            /// k = 1 .. N, for half q65535 k <= 255) to the integer k and those small codes back: an involution over all
            /// bit patterns, so it is lossless whatever the data and forward == backward. Replaces `fmap` at the head of
            /// the float pipeline for such chunks. typesize 2 or 4.
            template <enums::filter Filter>
            struct quant_filter
            {
                constexpr static cuda::enums::filter filter_type()
                {
                    return Filter;
                }

                static quant_filter& instance()
                {
                    static quant_filter inst;
                    return inst;
                }

                bool available() const noexcept
                {
                    return handle_ != nullptr;
                }

                /// \brief The plugin file name this hook looks for on the search path.
                static constexpr std::string_view plugin_name() noexcept
                {
                    return detail::quant::s_plugin_name;
                }

                /// \brief The full path the plugin was resolved from, or nullopt if it is not loaded.
                std::optional<std::string> library_path() const
                {
                    return proc::module_path(handle_);
                }

                void forward(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    size_t length,
                    size_t typesize,
                    size_t row_stride = 0,
                    cudaStream_t stream = cudaStreamPerThread) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(forward_fn_, "forward", d_input, d_output, length, typesize, row_stride, stream);
                }

                void backward(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    size_t length,
                    size_t typesize,
                    size_t row_stride = 0,
                    cudaStream_t stream = cudaStreamPerThread) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(backward_fn_, "backward", d_input, d_output, length, typesize, row_stride, stream);
                }

                /// \brief Run the filter over every segment of a batch buffer in one launch (see
                /// detail::segmented_filter_function_t). Both directions run the same involution.
                bool forward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    size_t typesize,
                    size_t row_stride,
                    cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(forward_segments_fn_, "forward_segments", d_input, d_output, segments.offsets,
                                segments.lengths, segments.count, segments.max_length, segments.span, typesize,
                                row_stride, stream);
                    return true;
                }

                /// \brief The backward filter over every segment of a batch buffer, see forward_segments.
                bool backward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    size_t typesize,
                    size_t row_stride,
                    cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(backward_segments_fn_, "backward_segments", d_input, d_output, segments.offsets,
                                segments.lengths, segments.count, segments.max_length, segments.span, typesize,
                                row_stride, stream);
                    return true;
                }

                /// Singleton, so no copy, move, etc.
                quant_filter(const quant_filter&) = delete;
                quant_filter& operator=(const quant_filter&) = delete;
                quant_filter(quant_filter&&) = delete;
                quant_filter& operator=(quant_filter&&) = delete;

            private:
                quant_filter()
                {
                    handle_ = proc::load_library(std::string(detail::quant::s_plugin_name));
                    if (!handle_)
                    {
                        return;
                    }
                    // The plugin was written with the segmented entry points, so all four are required.
                    const auto symbol = [&](const std::string_view suffix)
                    {
                        return std::format("run_{}_{}", enums::to_string(Filter), suffix);
                    };
                    forward_fn_ = proc::get_symbol<detail::filter_function_t>(
                        handle_, symbol("forward"), std::string(detail::quant::s_plugin_name));
                    backward_fn_ = proc::get_symbol<detail::filter_function_t>(
                        handle_, symbol("backward"), std::string(detail::quant::s_plugin_name));
                    forward_segments_fn_ = proc::get_symbol<detail::segmented_filter_function_t>(
                        handle_, symbol("forward_segments"), std::string(detail::quant::s_plugin_name));
                    backward_segments_fn_ = proc::get_symbol<detail::segmented_filter_function_t>(
                        handle_, symbol("backward_segments"), std::string(detail::quant::s_plugin_name));
                }

                template <typename Func, typename... Args>
                static void plugin_call(Func func, std::string_view direction, Args&&... args)
                {
                    if (!func)
                    {
                        throw std::runtime_error(std::format(
                            "Filter plugin function 'run_{}_{}' is unavailable (plugin '{}' not loaded).",
                            enums::to_string(Filter), direction, detail::quant::s_plugin_name));
                    }
                    if (const cudaError_t err = func(std::forward<Args>(args)...); err != cudaSuccess)
                    {
                        throw std::runtime_error(std::format("run_{}_{} failed: {}", enums::to_string(Filter), direction,
                                                             cuda_api::instance().get_error_string(err)));
                    }
                }

                proc::library_handle handle_ = nullptr;

                detail::filter_function_t forward_fn_ = nullptr;
                detail::filter_function_t backward_fn_ = nullptr;
                detail::segmented_filter_function_t forward_segments_fn_ = nullptr;
                detail::segmented_filter_function_t backward_segments_fn_ = nullptr;
            };

            using q255 = quant_filter<enums::filter::q255>;
            using q65535 = quant_filter<enums::filter::q65535>;
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
