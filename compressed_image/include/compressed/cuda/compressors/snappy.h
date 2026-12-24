/*
The gpu compressor for the snappy codec.
*/

#pragma once

#include <cstddef>

#include "compressed/cuda/compressors/chunk.h"
#include "compressed/cuda/compressors/nvcomp_compressor.h"
#include "compressed/cuda/hooks/nvcomp_hook.h"
#include "compressed/enums.h"
#include "compressed/macros.h"


namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace cuda
    {
        template<typename T>
        struct snappy_compressor final : public cuda::detail::nvcomp_compressor<T, nvcomp_snappy>
        {
            snappy_compressor()
                : cuda::detail::nvcomp_compressor<T, nvcomp_snappy>(nvcomp_api::instance().snappy())
            {
            }

            [[nodiscard]] NAMESPACE_COMPRESSED_IMAGE::enums::codec codec() const noexcept override
            {
                return NAMESPACE_COMPRESSED_IMAGE::enums::codec::snappy_gpu;
            }

            [[nodiscard]] compression_options default_compression_opts() const noexcept override
            {
                return nvcompBatchedSnappyCompressDefaultOpts;
            }

            [[nodiscard]] decompression_options default_decompression_opts() const noexcept override
            {
                return nvcompBatchedSnappyDecompressDefaultOpts;
            }

            [[nodiscard]] size_t max_block_size() const noexcept override
            {
                return nvcompSnappyCompressionMaxAllowedChunkSize;
            }

            /// \brief snappy needs next to no scratch memory. Batches above 64 MB are barely faster.
            [[nodiscard]] size_t batch_bytes(size_t /*block_size*/) const noexcept override
            {
                return size_t{64} << 20;
            }
        };
    } // namespace cuda
} // namespace NAMESPACE_COMPRESSED_IMAGE
