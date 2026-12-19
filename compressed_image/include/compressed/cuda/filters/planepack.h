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


/// The planepack compiled plugin. We assume that this plugin lives somewhere on the search path and load it from there
/// Note:
///     If this is ever changed in the cmake, the plugin name must be updated here as well.
namespace
NAMESPACE_COMPRESSED_IMAGE::cuda::detail::planepack
{
#if defined(_WIN32)
    constexpr static std::string_view s_plugin_name = "compressed_planepack_plugin.dll";
#elif defined(__linux__)
    constexpr static std::string_view s_plugin_name = "libcompressed_planepack_plugin.so";
#else
    constexpr static std::string_view s_plugin_name;
#endif

    /// `run_planepack_forward_segments`: packs every segment, writing its packed length to `packed_lengths` and, if
    /// `block_ptrs` is not null, the codec blocks of its packed stream (see `planepack::pack`).
    using pack_function_t = cudaError_t(*)(
        const uint8_t* /* device_input_ptr */,
        uint8_t* /* device_output_ptr */,
        const size_t* /* device offsets (bytes, ascending, 256-byte aligned) */,
        const size_t* /* device unpacked lengths (bytes) */,
        size_t /* count */,
        size_t /* max_length: the longest unpacked segment (bytes) */,
        size_t /* type_size */,
        size_t* /* device packed lengths (bytes), written */,
        size_t /* block_size */,
        const size_t* /* device first block index per segment */,
        void** /* device block pointers (into device_output_ptr), written */,
        size_t* /* device block bytes, written */,
        cudaStream_t /* stream */
    );

    /// `run_planepack_backward_segments`: the inverse, reading the packed lengths.
    using unpack_function_t = cudaError_t(*)(
        const uint8_t* /* device_input_ptr */,
        uint8_t* /* device_output_ptr */,
        const size_t* /* device offsets (bytes, ascending, 256-byte aligned) */,
        const size_t* /* device unpacked lengths (bytes) */,
        size_t /* count */,
        size_t /* max_length: the longest unpacked segment (bytes) */,
        size_t /* type_size */,
        const size_t* /* device packed lengths (bytes) */,
        cudaStream_t /* stream */
    );
}


namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        namespace filter
        {
            /// \brief planepack plugin: sparse bit planes, the codec-side last stage of a pipeline.
            ///
            /// A bitshuffle that drops the planes a group of 8 elements does not use: one class byte per group (the bit
            /// length of the group's OR), then plane k holds one byte per group whose class is above k. Unlike every
            /// other filter it changes the length of the data, so it is not run by the filter pipeline but by the
            /// compressor around the nvcomp call (see `pack_forward` / `unpack_backward` in filter.h); it must be the
            /// last filter of a pipeline. Typesize 1/2/4/8.
            struct planepack
            {
                constexpr static cuda::enums::filter filter_type()
                {
                    return cuda::enums::filter::planepack;
                }

                static planepack& instance()
                {
                    static planepack inst;
                    return inst;
                }

                bool available() const noexcept
                {
                    return handle_ != nullptr && pack_fn_ != nullptr && unpack_fn_ != nullptr;
                }

                /// \brief The plugin file name this hook looks for on the search path.
                static constexpr std::string_view plugin_name() noexcept
                {
                    return detail::planepack::s_plugin_name;
                }

                /// \brief The full path the plugin was resolved from, or nullopt if it is not loaded.
                std::optional<std::string> library_path() const
                {
                    return proc::module_path(handle_);
                }

                /// \brief Pack every segment of a batch buffer; `packed_lengths` (device, one per segment) receives the
                /// packed lengths. A segment that would not shrink is copied and reports its own length.
                ///
                /// Also lays out the codec blocks on the device: segment s keeps its ceil(length / block_size) blocks,
                /// entries `first_block[s]...` of `block_ptrs` / `block_bytes` (device), which cut its packed stream
                /// into equal parts (multiples of 8 bytes, the last ones shorter or empty); a stored segment keeps the
                /// plain block_size layout.
                void pack(const uint8_t* d_input,
                          uint8_t* d_output,
                          const detail::device_segments& segments,
                          size_t typesize,
                          size_t* packed_lengths,
                          size_t block_size,
                          const size_t* first_block,
                          void** block_ptrs,
                          size_t* block_bytes,
                          cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(pack_fn_, "run_planepack_forward_segments", d_input, d_output, segments.offsets,
                                segments.lengths, segments.count, segments.max_length, typesize, packed_lengths,
                                block_size, first_block, block_ptrs, block_bytes, stream);
                }

                /// \brief The inverse of pack: `segments` holds the unpacked lengths, `packed_lengths` (device) the
                /// packed ones.
                void unpack(const uint8_t* d_input,
                            uint8_t* d_output,
                            const detail::device_segments& segments,
                            size_t typesize,
                            const size_t* packed_lengths,
                            cudaStream_t stream) const
                {
                    _COMPRESSED_PROFILE_FUNCTION();
                    plugin_call(unpack_fn_, "run_planepack_backward_segments", d_input, d_output, segments.offsets,
                                segments.lengths, segments.count, segments.max_length, typesize, packed_lengths, stream);
                }

                /// Singleton, so no copy, move, etc.
                planepack(const planepack&) = delete;
                planepack& operator=(const planepack&) = delete;
                planepack(planepack&&) = delete;
                planepack& operator=(planepack&&) = delete;

            private:
                planepack()
                {
                    handle_ = proc::load_library(std::string(detail::planepack::s_plugin_name));
                    if (!handle_)
                    {
                        return;
                    }
                    pack_fn_ = detail::optional_symbol<detail::planepack::pack_function_t>(
                        handle_, "run_planepack_forward_segments", detail::planepack::s_plugin_name);
                    unpack_fn_ = detail::optional_symbol<detail::planepack::unpack_function_t>(
                        handle_, "run_planepack_backward_segments", detail::planepack::s_plugin_name);
                }

                template <typename Func, typename... Args>
                static void plugin_call(Func func, std::string_view func_name, Args&&... args)
                {
                    if (!func)
                    {
                        throw std::runtime_error(
                            std::format(
                                "Filter plugin function '{}' is unavailable (plugin '{}' not loaded).",
                                func_name,
                                detail::planepack::s_plugin_name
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

                proc::library_handle handle_ = nullptr;
                detail::planepack::pack_function_t pack_fn_ = nullptr;
                detail::planepack::unpack_function_t unpack_fn_ = nullptr;
            };
        }
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
