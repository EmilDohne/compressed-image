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


/// The med compiled plugin. We assume that this plugin lives somewhere on the search path and load it from there
/// Note:
///     If this is ever changed in the cmake, the plugin name must be updated here as well.
namespace
NAMESPACE_COMPRESSED_IMAGE::cuda::detail::med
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
            /// \brief med filter plugin for CUDA compression.
            ///
            /// This filter is dynamically loaded and hooked as a plugin. It can only be loaded if the plugin
            /// `s_plugin_name` is found on the search path.
            ///
            /// It replaces each value by its residual against the 2D median edge detector (MED / LOCO-I, JPEG-LS) over
            /// the left, upper and upper-left neighbours, using row_stride as the scanline width. The first column of
            /// every 128-column strip predicts from above so the backward pass decodes strips in parallel. Runs after
            /// med (floats), before zigzag / signmag. Passes the data through when row_stride is 0.
            struct med
            {
                constexpr static cuda::enums::filter filter_type()
                {
                    return cuda::enums::filter::med;
                }

                static med& instance()
                {
                    static med inst;
                    return inst;
                }

                bool available() const noexcept
                {
                    return handle_ != nullptr;
                }

                /// \brief The plugin file name this hook looks for on the search path.
                static constexpr std::string_view plugin_name() noexcept
                {
                    return detail::med::s_plugin_name;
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
                /// \brief Whether `select_forward` can run (the plugin exports the predictor choice).
                bool can_select() const noexcept
                {
                    return select_fn_ != nullptr;
                }

                /// \brief Choose the predictor of every segment on the device and run it forward into `d_output`:
                /// `modes` gets one entry per segment (0 med, 1 none, 2 med2), `fold_lengths` each segment's length,
                /// 0 for no prediction (those segments are not written). `sums` is scratch of 3 * count. Asynchronous
                /// on `stream`.
                void select_forward(
                    const uint8_t* d_input,
                    uint8_t* d_output,
                    const detail::device_segments& segments,
                    size_t typesize,
                    size_t row_stride,
                    unsigned long long* sums,
                    int8_t* modes,
                    size_t* fold_lengths,
                    cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(select_fn_, "run_med_select_forward_segments", d_input, d_output, segments.offsets,
                                segments.lengths, segments.count, segments.max_length, typesize, row_stride, sums,
                                modes, fold_lengths, stream);
                }

                med(const med&) = delete;
                med& operator=(const med&) = delete;
                med(med&&) = delete;
                med& operator=(med&&) = delete;

            private:
                med();

                template <typename Func, typename... Args>
                static void plugin_call(Func func, std::string_view func_name, Args&&... args);

                proc::library_handle handle_ = nullptr;

                detail::filter_function_t forward_fn_ = nullptr;
                detail::filter_function_t backward_fn_ = nullptr;
                detail::segmented_filter_function_t forward_segments_fn_ = nullptr;
                detail::segmented_filter_function_t backward_segments_fn_ = nullptr;
                using select_function_t = cudaError_t(*)(const uint8_t*, uint8_t*, const size_t*, const size_t*, size_t,
                                                         size_t, size_t, size_t, unsigned long long*, int8_t*,
                                                         size_t*, cudaStream_t);
                select_function_t select_fn_ = nullptr;
            };

            // ##########################################################################
            // Implementation
            // ##########################################################################

            inline void med::forward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(forward_fn_, "run_med_forward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline void med::backward(
                const uint8_t* d_input,
                uint8_t* d_output,
                size_t length,
                size_t typesize,
                size_t row_stride,
                cudaStream_t stream) const
            {
                _COMPRESSED_PROFILE_FUNCTION();
                plugin_call(backward_fn_, "run_med_backward", d_input, d_output, length, typesize, row_stride, stream);
            }

            inline bool med::forward_segments(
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
                plugin_call(forward_segments_fn_, "run_med_forward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            inline bool med::backward_segments(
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
                plugin_call(backward_segments_fn_, "run_med_backward_segments", d_input, d_output, segments.offsets,
                            segments.lengths, segments.count, segments.max_length, segments.span, typesize, row_stride,
                            stream);
                return true;
            }

            template <typename Func, typename... Args>
            void med::plugin_call(Func func, std::string_view func_name, Args&&... args)
            {
                if (!func)
                {
                    throw std::runtime_error(
                        std::format(
                            "Filter plugin function '{}' is unavailable (plugin '{}' not loaded).",
                            func_name,
                            detail::med::s_plugin_name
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

            inline med::med()
            {
                handle_ = proc::load_library(std::string(detail::med::s_plugin_name));
                if (!handle_)
                {
                    return;
                }

                this->forward_fn_ = proc::get_symbol<decltype(this->forward_fn_)>(
                    handle_,
                    "run_med_forward",
                    std::string(detail::med::s_plugin_name)
                );
                this->backward_fn_ = proc::get_symbol<decltype(this->backward_fn_)>(
                    handle_,
                    "run_med_backward",
                    std::string(detail::med::s_plugin_name)
                );
                // Optional: a plugin that predates them is filtered chunk by chunk.
                this->forward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_med_forward_segments", detail::med::s_plugin_name);
                this->backward_segments_fn_ = detail::optional_symbol<detail::segmented_filter_function_t>(
                    handle_, "run_med_backward_segments", detail::med::s_plugin_name);
                this->select_fn_ = detail::optional_symbol<select_function_t>(
                    handle_, "run_med_select_forward_segments", detail::med::s_plugin_name);
            }
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
