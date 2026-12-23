/*
The contexts for compressing and decompressing with the cpu and gpu codecs.
*/

#pragma once

#include <variant>

#include "blosc2/wrapper.h"
#include "cuda/compressors/chunk.h"

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    /// \brief The blosc2 contexts for the cpu codecs.
    struct cpu_compression_context
    {
        blosc2::context_ptr compression_ctx = nullptr;
        blosc2::context_ptr decompression_ctx = nullptr;

        size_t nthreads{};
    };

    /// \brief The nvcomp context for the gpu codecs, which is used for both compression and decompression.
    struct gpu_compression_context
    {
        cuda::nvcomp_context ctx{};
    };

    using compression_context_var = std::variant<cpu_compression_context, gpu_compression_context>;
} // namespace NAMESPACE_COMPRESSED_IMAGE
