#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

#include "compressed/macros.h"
#include "compressed/cuda/exceptions.h"
#include "compressed/cuda/proc_util.h"

namespace
NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda::detail
    {
        /// \brief default function signature for all filter implementations.
        ///
        /// This is the default invocation signature for both forward/backward filter implementations,
        /// operating directly on device memory.
        using filter_function_t = cudaError_t(*)(
            const uint8_t* /* device_input_ptr */,
            uint8_t* /* device_output_ptr */,
            size_t /* length (bytes) */,
            size_t /* type_size */,
            size_t /* row_stride (elements); 0 = treat the whole chunk as one row (no 2D reset) */,
            cudaStream_t /* stream */
        );

        /// \brief Signature of the segmented entry points (`run_<name>_{forward,backward}_segments`).
        ///
        /// One launch filters every segment (chunk) of a batch buffer: segment s is lengths[s] bytes at byte
        /// offsets[s] of both buffers and is filtered exactly like a buffer of its own, so the bytes equal those of
        /// one per-chunk call per segment. See plugins/common/segments.cuh.
        using segmented_filter_function_t = cudaError_t(*)(
            const uint8_t* /* device_input_ptr */,
            uint8_t* /* device_output_ptr */,
            const size_t* /* device offsets (bytes, ascending) */,
            const size_t* /* device lengths (bytes) */,
            size_t /* count */,
            size_t /* max_length: the longest segment (bytes) */,
            size_t /* span: where the last segment ends (bytes) */,
            size_t /* type_size */,
            size_t /* row_stride (elements), shared by every segment */,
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

        /// \brief `symbol` from a loaded plugin, or nullptr when the plugin predates it.
        template <typename Fn>
        Fn optional_symbol(proc::library_handle& handle, const std::string_view symbol, const std::string_view plugin)
        {
            try
            {
                return proc::get_symbol<Fn>(handle, std::string(symbol), std::string(plugin));
            }
            catch (const symbol_not_found&)
            {
                return nullptr;
            }
        }
    }
}
