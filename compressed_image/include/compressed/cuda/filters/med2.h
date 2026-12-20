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


/// med2 lives in the med plugin (same kernels, stride 2). We assume that this plugin lives somewhere on the search path and load it from there
/// Note:
///     If this is ever changed in the cmake, the plugin name must be updated here as well.
namespace
NAMESPACE_COMPRESSED_IMAGE::cuda::detail::med2
{
#if defined(_WIN32)
    constexpr static std::string_view s_plugin_name = "compressed_med_plugin.dll";
#elif defined(__linux__)
    constexpr static std::string_view s_plugin_name = "libcompressed_med_plugin.so";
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
            /// \brief med2 filter plugin for CUDA compression (exported by the med plugin).
            ///
            /// The med predictor over the four phases of a 2x2 pattern (camera Bayer mosaics): W = x-2, N = y-2,
            /// NW = (y-2, x-2), so every phase is predicted from its own colour. Chosen per chunk in place of med by
            /// the predictor choice (see med::select); decodes in parallel like med. Passes the data through when
            /// row_stride is 0.
            struct med2
            {
                constexpr static cuda::enums::filter filter_type()
                {
                    return cuda::enums::filter::med2;
                }

                static med2& instance()
                {
                    static med2 inst;
                    return inst;
                }

                bool available() const noexcept
                {
                    return handle_ != nullptr;
                }

                /// \brief The plugin file name this hook looks for on the search path.
                static constexpr std::string_view plugin_name() noexcept
                {
                    return detail::med2::s_plugin_name;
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

                /// Singleton, so no copy, move, etc.
                med2(const med2&) = delete;
                med2& operator=(const med2&) = delete;
                med2(med2&&) = delete;
                med2& operator=(med2&&) = delete;

            private:
                med2();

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

            inline void med2::forward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(forward_fn_, "run_med2_forward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline void med2::backward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(backward_fn_, "run_med2_backward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline bool med2::forward_segments(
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
                plugin_call(forward_segments_fn_, "run_med2_forward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            inline bool med2::backward_segments(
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
                plugin_call(backward_segments_fn_, "run_med2_backward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            template <typename Func, typename... Args>
            void med2::plugin_call(Func func, std::string_view func_name, Args&&... args)
            {
                if (!func)
                {
                    throw std::runtime_error(
                        std::format(
                            "Filter plugin function '{}' is unavailable (plugin '{}' not loaded).",
                            func_name,
                            detail::med2::s_plugin_name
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

            inline med2::med2()
            {
                handle_ = proc::load_library(std::string(detail::med2::s_plugin_name));
                if (!handle_)
                {
                    return;
                }

                this->forward_fn_ = proc::get_symbol<decltype(this->forward_fn_)>(
                    handle_,
                    "run_med2_forward",
                    std::string(detail::med2::s_plugin_name)
                );
                this->backward_fn_ = proc::get_symbol<decltype(this->backward_fn_)>(
                    handle_,
                    "run_med2_backward",
                    std::string(detail::med2::s_plugin_name)
                );
                // Optional: a plugin that predates them is filtered chunk by chunk.
                this->forward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_med2_forward_segments", detail::med2::s_plugin_name);
                this->backward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_med2_backward_segments", detail::med2::s_plugin_name);
            }
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
