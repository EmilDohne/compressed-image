#pragma once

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


/// The hilbert compiled plugin. We assume that this plugin lives somewhere on the search path and load it from there
/// Note:
///     If this is ever changed in the cmake, the plugin name must be updated here as well.
namespace
NAMESPACE_COMPRESSED_IMAGE::cuda::detail::hilbert
{
#if defined(_WIN32)
    constexpr static std::string_view s_plugin_name = "compressed_hilbert_plugin.dll";
#elif defined(__linux__)
    constexpr static std::string_view s_plugin_name = "libcompressed_hilbert_plugin.so";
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
            /// \brief hilbert filter plugin for CUDA compression.
            ///
            /// This filter is dynamically loaded and hooked as a plugin. It can only be loaded if the plugin
            /// `s_plugin_name` is found on the search path.
            ///
            /// It reorders the chunk so 2D neighbours stay adjacent: 64 x 64 tiles walked left to right per band of 64
            /// rows, a Hilbert curve inside each tile, the remainder in raster order. A pure permutation, using
            /// row_stride as the scanline width; passes the data through when row_stride is 0. Runs before bitshuffle.
            struct hilbert
            {
                constexpr static cuda::enums::filter filter_type()
                {
                    return cuda::enums::filter::hilbert;
                }

                static hilbert& instance()
                {
                    static hilbert inst;
                    return inst;
                }

                bool available() const noexcept
                {
                    return handle_ != nullptr;
                }

                /// \brief The plugin file name this hook looks for on the search path.
                static constexpr std::string_view plugin_name() noexcept
                {
                    return detail::hilbert::s_plugin_name;
                }

                /// \brief The full path the plugin was resolved from, or nullopt if it is not loaded.
                ///
                /// A plugin failing to load is not an error - the pipeline silently skips that filter -
                /// so this and `available()` are the only way to tell a skipped filter from an applied
                /// one, which otherwise shows up only as a worse compression ratio.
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
                    cudaStream_t stream = cudaStreamPerThread) const;

                void backward(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    size_t length,
                    size_t typesize,
                    size_t row_stride = 0,
                    cudaStream_t stream = cudaStreamPerThread) const;

                /// \brief Run the filter over every segment of a batch buffer in one launch.
                ///
                /// Segment s is segments.lengths[s] bytes at byte segments.offsets[s] of both buffers and is filtered
                /// exactly like a buffer of its own (see detail::segmented_filter_function_t).
                ///
                /// \return false if the plugin predates the segmented entry points; filter segment by segment then.
                bool forward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    size_t typesize,
                    size_t row_stride,
                    cudaStream_t stream) const;

                /// \brief The backward filter over every segment of a batch buffer, see forward_segments.
                bool backward_segments(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    size_t typesize,
                    size_t row_stride,
                    cudaStream_t stream) const;

                /// Side length of the Hilbert tiles; must match s_tile in plugins/hilbert/hilbert_kernels.cu. A chunk
                /// with fewer rows or columns holds no tile and is copied unchanged (see channel::log_skipped_hilbert).
                static constexpr size_t s_tile = 64;

                /// Singleton, so no copy, move, etc.
                hilbert(const hilbert&) = delete;
                hilbert& operator=(const hilbert&) = delete;
                hilbert(hilbert&&) = delete;
                hilbert& operator=(hilbert&&) = delete;

            private:
                hilbert();

                template <typename Func, typename... Args>
                static void plugin_call(Func func, std::string_view func_name, Args&&... args);

                proc::library_handle handle_ = nullptr;

                detail::filter_function_t forward_fn_ = nullptr;
                detail::filter_function_t backward_fn_ = nullptr;
                detail::segmented_filter_function_t forward_segments_fn_ = nullptr;
                detail::segmented_filter_function_t backward_segments_fn_ = nullptr;
            };

            // ##########################################################################
            // Implementation
            // ##########################################################################

            inline void hilbert::forward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(forward_fn_, "run_hilbert_forward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline void hilbert::backward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(backward_fn_, "run_hilbert_backward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline bool hilbert::forward_segments(
                const uint8_t* d_input,
                uint8_t* d_output,
                const detail::device_segments& segments,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (!forward_segments_fn_)
                {
                    return false;
                }
                plugin_call(forward_segments_fn_, "run_hilbert_forward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            inline bool hilbert::backward_segments(
                const uint8_t* d_input,
                uint8_t* d_output,
                const detail::device_segments& segments,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (!backward_segments_fn_)
                {
                    return false;
                }
                plugin_call(backward_segments_fn_, "run_hilbert_backward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            template <typename Func, typename... Args>
            void hilbert::plugin_call(Func func, std::string_view func_name, Args&&... args)
            {
                if (!func)
                {
                    throw std::runtime_error(
                        std::format(
                            "Filter plugin function '{}' is unavailable (plugin '{}' not loaded).",
                            func_name,
                            detail::hilbert::s_plugin_name
                        )
                    );
                }

                if (const cudaError_t err = func(std::forward<Args>(args)...); err != cudaSuccess)
                {
                    throw std::runtime_error(
                        std::format("{} failed: {}", func_name, cuda_api::instance().get_error_string(err))
                    );
                }
            }

            inline hilbert::hilbert()
            {
                handle_ = proc::load_library(std::string(detail::hilbert::s_plugin_name));
                if (!handle_)
                {
                    return;
                }

                this->forward_fn_ = proc::get_symbol<decltype(this->forward_fn_)>(
                    handle_,
                    "run_hilbert_forward",
                    std::string(detail::hilbert::s_plugin_name)
                );
                this->backward_fn_ = proc::get_symbol<decltype(this->backward_fn_)>(
                    handle_,
                    "run_hilbert_backward",
                    std::string(detail::hilbert::s_plugin_name)
                );
                // Optional: a plugin that predates them is filtered chunk by chunk.
                this->forward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_hilbert_forward_segments", detail::hilbert::s_plugin_name);
                this->backward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_hilbert_backward_segments", detail::hilbert::s_plugin_name);
            }
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
