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

                /// Singleton, so no copy, move, etc.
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
            }
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
