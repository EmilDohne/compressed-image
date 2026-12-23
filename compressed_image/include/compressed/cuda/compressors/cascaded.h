/*
The gpu compressor for the cascaded codec.
*/

#pragma once

#include <cstddef>
#include <vector>

#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/compressors/detail/util.h"
#include "compressed/cuda/compressors/nvcomp_compressor.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/cuda/plugins/filters.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        template<typename T>
        struct cascaded_compressor final : public cuda::detail::nvcomp_compressor<T, nvcomp_cascaded>
        {
            cascaded_compressor()
                : cuda::detail::nvcomp_compressor<T, nvcomp_cascaded>(nvcomp_api::instance().cascaded())
            {
            }

            /// \brief No filters, as the cascaded scheme already applies its own delta and bit packing.
            [[nodiscard]] std::vector<gpu_filter> get_default_filters() const override
            {
                return {};
            }

            [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
            {
                return NAMESPACE_COMPRESSED_IMAGE::enums::codec::cascaded_gpu;
            }

            [[nodiscard]] compression_options default_compression_opts() const noexcept override
            {
                auto options = nvcompBatchedCascadedCompressDefaultOpts;
                options.type = cuda::detail::to_nvcomp_type<T>();
                return options;
            }

            [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
            {
                return nvcompBatchedCascadedDecompressDefaultOpts;
            }

            [[nodiscard]] size_t max_block_size() const noexcept override
            {
                return nvcompCascadedCompressionMaxAllowedChunkSize;
            }
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
