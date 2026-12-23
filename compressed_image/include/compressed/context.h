#pragma once

#include <variant>

#include "blosc2/wrapper.h"
#include "cuda/compressors/chunk.h"

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    struct cpu_compression_context
    {
        blosc2::context_ptr compression_ctx = nullptr;
        blosc2::context_ptr decompression_ctx = nullptr;

        size_t nthreads{};
    };

    struct gpu_compression_context
    {
        cuda::nvcomp_context ctx{};
    };

    using compression_context_var = std::variant<cpu_compression_context, gpu_compression_context>;
} // namespace NAMESPACE_COMPRESSED_IMAGE
